"""Prepare, execute, and summarize the 4-arm Qwen3-8B Long-CoT NVFP4 benchmark on 2x B200 GPUs.

Default topology: 1 Learner B200 + 1 Rollout B200 (`worker_placement="separate"`, `rollout_workers=1`)
with Megatron full activation recomputation (`recompute_granularity="full"`), memory-safe chunked vocab
cross-entropy (`loss_chunk_tokens=512`), and Long-CoT strided calibration (`position_sampling="strided"`,
`max_rows_per_group=128`).

Arms (identical seed, prompt stream, and held-out greedy evaluation on MATH-500 / AIME 2024):
  1. bf16               : Pure BF16 reference ceiling
  2. direct_nvfp4       : Native NVFP4 (e2m1-e4m3-block16) across full 36-layer MLPs (72 linears, 78.3% FLOPs)
  3. nvfp4_hadamard     : Native NVFP4 + fixed block Hadamard rotation (default block_size=128)
  4. nvfp4_selective_sq : Native NVFP4 + drift-triggered Policy-KL selective SmoothQuant calibration
"""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import threading
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
SCOPED_LAYERS = [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 34]
INITIAL_SQ_LAYERS = [6, 12, 18, 24, 30]
DEFAULT_BF16_FC1_LAYERS = [1, 2, 3, 4, 5, 6, 7, 35]
ARMS = ("bf16", "direct_nvfp4", "nvfp4_hadamard", "nvfp4_selective_sq")
OPTIONAL_ARMS = ("nvfp4_bf16_shield", "nvfp4_bf16_shield_sq")
ALL_ARMS = (*ARMS, *OPTIONAL_ARMS)
REPO = Path(__file__).resolve().parents[2]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def source_revision():
    if (REPO / ".git").exists():
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if (REPO / ".source-revision").exists():
        return (REPO / ".source-revision").read_text().strip()
    return os.environ.get("QORERL_SOURCE_REVISION", "unknown")


def _suite_arms(suite: Path) -> tuple[str, ...]:
    manifest_path = Path(suite) / "suite_manifest.json"
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        arms = data.get("arms")
        if isinstance(arms, list) and arms:
            return tuple(arms)
    return ARMS


def arm_dir(suite: Path, arm: str, arms: tuple[str, ...] | list[str] | None = None) -> Path:
    ordered = tuple(arms) if arms is not None else _suite_arms(suite)
    return suite / f"{ordered.index(arm) + 1:02d}-{arm.replace('_', '-')}"


def parse_arms(raw: str | None) -> list[str]:
    if raw is None or not str(raw).strip():
        return list(ARMS)
    items = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not items or len(set(items)) != len(items):
        raise ValueError("--arms must contain distinct nonempty arm names")
    unknown = [arm for arm in items if arm not in ALL_ARMS]
    if unknown:
        raise ValueError(f"Unsupported --arms {unknown!r}; choose from {list(ALL_ARMS)}")
    return items


def parse_layer_list(raw: str | None) -> list[int] | None:
    if raw is None or not str(raw).strip():
        return None
    values = [int(part.strip()) for part in str(raw).split(",") if part.strip()]
    if not values or any(v < 0 for v in values) or len(set(values)) != len(values):
        raise ValueError("--bf16-fc1-layers must contain distinct nonnegative layer indices")
    return sorted(values)


def parse_alphas(raw: str) -> list[float]:
    values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError("alpha-candidates must contain at least one number")
    return values


def prepare(args):
    from qorerl.training.config import TrainConfig

    env_root = Path(args.env_root).resolve()
    suite = Path(args.suite).resolve()
    data_dir = Path(args.data_dir).resolve()
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    if args.eval_split not in manifest["splits"]:
        raise ValueError(
            f"Requested --eval-split {args.eval_split!r} not in {list(manifest['splits'])}"
        )
    train_info = manifest["splits"]["train"]
    test_info = manifest["splits"][args.eval_split]
    train_path = str((data_dir / train_info["data_path"]).resolve())
    test_path = str((data_dir / test_info["data_path"]).resolve())
    alpha_candidates = parse_alphas(args.alpha_candidates)
    recompute = None if args.recompute_granularity == "none" else args.recompute_granularity

    task_options = {"data_path": train_path, "sha256": train_info["sha256"]}
    eval_options = {
        "data_path": test_path,
        "sha256": test_info["sha256"],
        "max_new_tokens": args.max_new_tokens,
    }
    if args.task_id == "math":
        task_options["enable_thinking"] = bool(args.enable_thinking)
        eval_options["enable_thinking"] = bool(args.enable_thinking)

    clip_high = args.clip_epsilon_high if args.clip_epsilon_high > 0 else None
    raw_offload = getattr(args, "collocate_offload", None)
    collocate_offload = (args.worker_placement == "collocate") if raw_offload is None else bool(raw_offload)
    gpu_mem_util = args.gpu_memory_utilization
    if gpu_mem_util is None:
        gpu_mem_util = 0.75 if collocate_offload else (0.20 if args.worker_placement == "collocate" else 0.80)
    shared = dict(
        learner_backend="megatron",
        rollout_backend="vllm",
        model=MODEL,
        model_revision=REVISION,
        task_id=args.task_id,
        task_options=task_options,
        seed=args.seed,
        steps=args.steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        micro_batch_size=1,
        update_epochs=1,
        learning_rate=args.learning_rate,
        clip_epsilon=args.clip_epsilon,
        clip_epsilon_high=clip_high,
        loss_reduction=args.loss_reduction,
        overlong_buffer_tokens=args.overlong_buffer_tokens,
        overlong_penalty=args.overlong_penalty,
        max_new_tokens=args.max_new_tokens,
        max_model_len=args.max_model_len,
        recompute_granularity=recompute,
        loss_chunk_tokens=args.loss_chunk_tokens,
        rollout_workers=args.rollout_workers,
        worker_placement=args.worker_placement,
        collocate_offload=collocate_offload,
        gpu_memory_utilization=gpu_mem_util,
        checkpoint_every=args.steps,
        keep_checkpoints=1,
        save_learner_weights=args.keep_pt_blobs,
        eval_every=args.eval_every,
        eval_options=eval_options,
        rpc_timeout=args.rpc_timeout,
    )
    base_path = (
        "/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    )
    hf_home = str(Path(args.hf_home).resolve()) if args.hf_home else ""
    common_worker_env = {
        "PYTHONPATH": str(REPO),
        "OMP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    if hf_home:
        common_worker_env.update(
            {
                "HF_HOME": hf_home,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        )
    shared["learner_runtime_env"] = {
        "py_executable": shlex.quote(str(env_root / "learner/bin/python")),
        "env_vars": {
            **common_worker_env,
            "PATH": f"{env_root / 'learner/bin'}:{base_path}",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        },
    }
    rollout_env_vars = {
        **common_worker_env,
        "PATH": f"{env_root / 'rollout/bin'}:{base_path}",
        "VLLM_BATCH_INVARIANT": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    }
    if not collocate_offload:
        rollout_env_vars["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    shared["rollout_runtime_env"] = {
        "py_executable": shlex.quote(str(env_root / "rollout/bin/python")),
        "env_vars": rollout_env_vars,
    }

    full_mlp = args.scope == "mlp_full_36"
    target_layers = None if full_mlp else list(SCOPED_LAYERS)
    initial_sq_layers = None if full_mlp else list(INITIAL_SQ_LAYERS)
    max_rows_per_group = args.max_rows_per_group if args.max_rows_per_group > 0 else None
    max_seq_len = args.max_seq_len if args.max_seq_len > 0 else None
    raw_act_q = getattr(args, "activation_quantile", 0.95)
    activation_quantile = float(raw_act_q) if raw_act_q is not None and 0.0 < float(raw_act_q) < 1.0 else None
    raw_sparse_r = getattr(args, "sparse_channel_ratio", 4.0)
    sparse_channel_ratio = (
        float(raw_sparse_r) if raw_sparse_r is not None and float(raw_sparse_r) >= 1.0 else None
    )
    raw_min_occ = getattr(args, "min_channel_occupancy", 0.5)
    if raw_min_occ is None or float(raw_min_occ) == 0.0:
        min_channel_occupancy = None
    elif 0.0 < float(raw_min_occ) <= 1.0:
        min_channel_occupancy = float(raw_min_occ)
    else:
        raise ValueError(f"--min-channel-occupancy must be 0 (disabled) or in (0, 1], got {raw_min_occ!r}")
    quant_block_size = int(getattr(args, "quant_block_size", 16))
    raw_fc1_fit = getattr(args, "allow_fc1_fitted", None)
    include_fc1_fitted = bool(full_mlp if raw_fc1_fit is None else raw_fc1_fit)
    raw_max_singletons = getattr(args, "max_singleton_layers", None)
    max_singleton_layers = (
        (12 if full_mlp else 5) if raw_max_singletons is None else int(raw_max_singletons)
    )
    raw_refine_top = getattr(args, "two_stage_refine_top_layers", None)
    two_stage_refine_top_layers = (
        (4 if full_mlp else 2) if raw_refine_top is None else int(raw_refine_top)
    )
    factor_mode = getattr(args, "factor_mode", "both")
    raw_cand_projs = getattr(args, "candidate_projections", "")
    candidate_projections = (
        [p.strip() for p in raw_cand_projs.split(",") if p.strip()]
        if raw_cand_projs and raw_cand_projs.strip()
        else None
    )
    selected_arms = parse_arms(getattr(args, "arms", ""))
    explicit_bf16_fc1 = parse_layer_list(getattr(args, "bf16_fc1_layers", ""))
    uses_shield_arm = any(
        arm in ("nvfp4_bf16_shield", "nvfp4_bf16_shield_sq") for arm in selected_arms
    )
    if (uses_shield_arm or explicit_bf16_fc1 is not None) and not full_mlp:
        raise ValueError("Recipe #2 BF16 fc1 shielding requires --scope mlp_full_36")
    bf16_fc1_layers = (
        explicit_bf16_fc1
        if explicit_bf16_fc1 is not None
        else (list(DEFAULT_BF16_FC1_LAYERS) if uses_shield_arm else None)
    )
    disable_sr = bool(getattr(args, "disable_stochastic_rounding", False))
    sr_opts = {"stochastic_rounding": False} if disable_sr else {}

    def _make_sq_cal_cfg(*, default_fc1_only: bool = False) -> dict:
        cand_projs = (
            ["gate_up_proj"]
            if (default_fc1_only and candidate_projections is None)
            else candidate_projections
        )
        all_fitted = False if (default_fc1_only and candidate_projections is None) else args.allow_all_fitted
        fc1_fitted = True if (default_fc1_only and candidate_projections is None) else include_fc1_fitted
        return {
            "refresh_every_optimizer_steps": args.calibration_every,
            "first_refresh_optimizer_steps": args.first_calibration_step or None,
            "discover_outliers": True,
            "outlier_threshold": float(getattr(args, "outlier_threshold", 4.0)),
            "approval": "auto",
            "evaluation_scope": "model_logits",
            "logits_metric": "kl",
            "sampling_strategy": "balanced",
            "position_sampling": args.position_sampling,
            "candidate_strategy": "selective",
            "factor_mode": factor_mode,
            "alpha": alpha_candidates[-1],
            "alpha_candidates": alpha_candidates,
            "include_all_fitted": all_fitted,
            "include_fc1_fitted": fc1_fitted,
            "candidate_projections": cand_projs,
            "min_select_group_improve_fraction": args.min_select_group_improve_fraction,
            "min_factor_log2_drift": args.min_factor_log2_drift,
            "two_stage_refine_top_layers": (
                two_stage_refine_top_layers if two_stage_refine_top_layers > 0 else None
            ),
            "drift_trigger_kl_ratio": (
                args.drift_trigger_kl_ratio
                if args.drift_trigger_kl_ratio > 0 and args.frozen_probe_rows > 0
                else None
            ),
            "drift_trigger_metric_ratio": (
                args.drift_trigger_metric_ratio if args.drift_trigger_metric_ratio > 0 else None
            ),
            "activation_quantile": activation_quantile,
            "sparse_channel_ratio": sparse_channel_ratio,
            "min_channel_occupancy": min_channel_occupancy,
            "quant_block_size": quant_block_size,
            "compare_local": args.compare_local,
            "max_singleton_layers": max_singleton_layers,
            "evaluate_all_heldout": False,
            "cache_prefix_activations": True,
            "frozen_probe_max_rows": args.frozen_probe_rows,
            "max_rows": args.max_rows,
            "max_rows_per_group": max_rows_per_group,
            "max_seq_len": max_seq_len,
            "min_relative_improvement": 0.01,
        }

    configs = {}
    for arm in selected_arms:
        cfg = dict(shared)
        if arm == "bf16":
            cfg["recipe_id"] = "bf16-baseline-v1"
        elif arm == "direct_nvfp4":
            cfg["recipe_id"] = "mlp-v1" if full_mlp else "mlp-down-v1"
            opts = {"precision": "nvfp4", **sr_opts}
            if target_layers is not None:
                opts["layers"] = target_layers
            cfg["recipe_options"] = opts
        elif arm == "nvfp4_hadamard":
            cfg["recipe_id"] = "hadamard-mlp-v1" if full_mlp else "hadamard-mlp-down-v1"
            opts = {
                "precision": "nvfp4",
                "block_size": args.hadamard_block_size,
                "seed": args.seed,
                **sr_opts,
            }
            if target_layers is not None:
                opts["layers"] = target_layers
            cfg["recipe_options"] = opts
        elif arm == "nvfp4_selective_sq":
            cfg["recipe_id"] = "smoothquant-mlp-v1" if full_mlp else "smoothquant-mlp-down-v1"
            opts = {
                "precision": "nvfp4",
                "allow_layer_expansion": True,
                **sr_opts,
            }
            if target_layers is not None:
                opts["layers"] = target_layers
            if initial_sq_layers is not None:
                opts["smoothquant_layers"] = initial_sq_layers
            cfg["recipe_options"] = opts
            cfg["recipe_calibration"] = _make_sq_cal_cfg(default_fc1_only=False)
        elif arm == "nvfp4_bf16_shield":
            cfg["recipe_id"] = "mlp-v1"
            cfg["recipe_options"] = {
                "precision": "nvfp4",
                "bf16_fc1_layers": list(bf16_fc1_layers),
                **sr_opts,
            }
        elif arm == "nvfp4_bf16_shield_sq":
            cfg["recipe_id"] = "smoothquant-mlp-v1"
            cfg["recipe_options"] = {
                "precision": "nvfp4",
                "allow_layer_expansion": True,
                "bf16_fc1_layers": list(bf16_fc1_layers),
                **sr_opts,
            }
            cfg["recipe_calibration"] = _make_sq_cal_cfg(default_fc1_only=True)
        configs[arm] = TrainConfig(**cfg).to_dict()

    suite.mkdir(parents=True, exist_ok=False)
    for arm, cfg in configs.items():
        write_json(suite / f"{arm}.json", cfg)
    write_json(
        suite / "suite_manifest.json",
        {
            "schema": 1,
            "precision": "nvfp4",
            "scope": args.scope,
            "model": MODEL,
            "model_revision": REVISION,
            "task_id": args.task_id,
            "enable_thinking": bool(args.enable_thinking) if args.task_id == "math" else False,
            "eval_split": args.eval_split,
            "worker_placement": args.worker_placement,
            "collocate_offload": collocate_offload,
            "rollout_workers": args.rollout_workers,
            "gpu_memory_utilization": gpu_mem_util,
            "recompute_granularity": recompute,
            "loss_chunk_tokens": args.loss_chunk_tokens,
            "loss_reduction": args.loss_reduction,
            "clip_epsilon": args.clip_epsilon,
            "clip_epsilon_high": clip_high,
            "overlong_buffer_tokens": args.overlong_buffer_tokens,
            "overlong_penalty": args.overlong_penalty,
            "arms": list(selected_arms),
            **({"bf16_fc1_layers": list(bf16_fc1_layers)} if bf16_fc1_layers is not None else {}),
            **({"stochastic_rounding": False} if disable_sr else {}),
            "scoped_layers": target_layers,
            "initial_smoothquant_layers": initial_sq_layers,
            "hadamard_block_size": args.hadamard_block_size,
            "alpha_candidates": alpha_candidates,
            "factor_mode": factor_mode,
            "candidate_projections": candidate_projections,
            "include_all_fitted": args.allow_all_fitted,
            "include_fc1_fitted": include_fc1_fitted,
            "outlier_threshold": float(getattr(args, "outlier_threshold", 4.0)),
            "activation_quantile": activation_quantile,
            "sparse_channel_ratio": sparse_channel_ratio,
            "min_channel_occupancy": min_channel_occupancy,
            "quant_block_size": quant_block_size,
            "min_select_group_improve_fraction": args.min_select_group_improve_fraction,
            "min_factor_log2_drift": args.min_factor_log2_drift,
            "two_stage_refine_top_layers": (
                two_stage_refine_top_layers if two_stage_refine_top_layers > 0 else None
            ),
            "drift_trigger_kl_ratio": (
                args.drift_trigger_kl_ratio
                if args.drift_trigger_kl_ratio > 0 and args.frozen_probe_rows > 0
                else None
            ),
            "drift_trigger_metric_ratio": (
                args.drift_trigger_metric_ratio if args.drift_trigger_metric_ratio > 0 else None
            ),
            "compare_local": args.compare_local,
            "first_calibration_step": args.first_calibration_step or None,
            "frozen_probe_rows": args.frozen_probe_rows,
            "steps": args.steps,
            "prompts_per_step": args.prompts_per_step,
            "group_size": args.group_size,
            "max_new_tokens": args.max_new_tokens,
            "max_model_len": args.max_model_len,
            "eval_every": args.eval_every,
            "calibration_every": args.calibration_every,
            "position_sampling": args.position_sampling,
            "max_rows": args.max_rows,
            "max_rows_per_group": max_rows_per_group,
            "max_seq_len": max_seq_len,
            "max_singleton_layers": max_singleton_layers,
            "env_root": str(env_root),
            "hf_home": hf_home or None,
            "data_manifest": manifest,
            "source_revision": source_revision(),
            "config_sha256": {
                arm: hashlib.sha256((suite / f"{arm}.json").read_bytes()).hexdigest()
                for arm in selected_arms
            },
        },
    )
    print(f"Prepared {len(selected_arms)}-arm Qwen3-8B Long-CoT NVFP4 suite at {suite}")


def _run_cmd(argv, log_path, env):
    print("RUN:", shlex.join(map(str, argv)), flush=True)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as out:
        proc = subprocess.run(list(map(str, argv)), stdout=out, stderr=subprocess.STDOUT, env=env)
    write_json(
        Path(str(log_path) + ".command.json"),
        {
            "argv": list(map(str, argv)),
            "started_unix": t0,
            "seconds": time.time() - t0,
            "returncode": proc.returncode,
        },
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): see {log_path}")


class _MemorySampler:
    def __init__(self, out_path: Path, interval: float = 2.0):
        self.out_path = out_path
        self.interval = interval
        self.stop_event = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        query = "--query-gpu=index,memory.used,memory.total,utilization.gpu"
        while not self.stop_event.is_set():
            try:
                raw = subprocess.check_output(
                    ["nvidia-smi", query, "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                ).strip()
                ts = round(time.time(), 2)
                gpus = []
                for line in raw.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 4:
                        gpus.append(
                            {
                                "gpu": int(parts[0]),
                                "used_mib": int(parts[1]),
                                "total_mib": int(parts[2]),
                                "gpu_util_pct": int(parts[3]),
                            }
                        )
                if gpus:
                    self.samples.append({"ts": ts, "gpus": gpus})
            except Exception:
                pass
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        self.thread.join(timeout=5)
        per_gpu_peak = {}
        for snap in self.samples:
            for g in snap["gpus"]:
                key = str(g["gpu"])
                per_gpu_peak[key] = max(per_gpu_peak.get(key, 0), g["used_mib"])
        peak = max(per_gpu_peak.values(), default=0)
        write_json(
            self.out_path,
            {
                "interval_seconds": self.interval,
                "sample_count": len(self.samples),
                "peak_used_mib": peak,
                "per_gpu_peak_mib": per_gpu_peak,
                "samples": self.samples,
            },
        )


def _resolve_visible_devices(manifest: dict) -> list[str]:
    required = 1 if manifest["worker_placement"] == "collocate" else int(manifest["rollout_workers"]) + 1
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        devices = [d.strip() for d in raw.split(",") if d.strip()]
        if len(devices) < required:
            raise RuntimeError(
                f"Suite requires {required} visible GPUs for "
                f"worker_placement={manifest['worker_placement']!r}, "
                f"but CUDA_VISIBLE_DEVICES={raw!r} exposes only {len(devices)}"
            )
        return devices
    return [str(i) for i in range(required)]


def run_arms(args):
    suite = Path(args.suite).resolve()
    manifest = json.loads((suite / "suite_manifest.json").read_text(encoding="utf-8"))
    env_root = Path(manifest["env_root"])
    learner_py = env_root / "learner/bin/python"
    rollout_py = env_root / "rollout/bin/python"
    visible_devices = _resolve_visible_devices(manifest)
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": str(REPO),
        "CUDA_VISIBLE_DEVICES": ",".join(visible_devices),
        "OMP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    }
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    if manifest.get("hf_home"):
        env.update(
            {
                "HF_HOME": manifest["hf_home"],
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        )

    suite_arms = tuple(manifest.get("arms", ARMS))
    preflight_dir = suite / "preflight"
    if not preflight_dir.exists():
        preflight_dir.mkdir(parents=True)
        preflight_env = {**env, "CUDA_VISIBLE_DEVICES": visible_devices[0]}
        preflight_arm = next(
            (
                a
                for a in (
                    "nvfp4_selective_sq",
                    "nvfp4_bf16_shield_sq",
                    "nvfp4_bf16_shield",
                    "direct_nvfp4",
                    "nvfp4_hadamard",
                )
                if a in suite_arms
            ),
            suite_arms[0],
        )
        preflight_cfg = suite / f"{preflight_arm}.json"
        for role, py_bin in (("learner", learner_py), ("rollout", rollout_py)):
            _run_cmd(
                [
                    py_bin,
                    "-m",
                    "qorerl.cli",
                    "gpu-preflight",
                    "--config",
                    preflight_cfg,
                    "--role",
                    role,
                    "--out",
                    preflight_dir / role,
                ],
                preflight_dir / f"{role}.log",
                preflight_env,
            )

    targets = list(suite_arms) if args.arm == "all" else [args.arm]
    for arm in targets:
        target = arm_dir(suite, arm, suite_arms)
        run_out = target / "run"
        if (run_out / "summary.json").exists():
            print(f"Skipping completed arm {arm} at {run_out}", flush=True)
            continue
        target.mkdir(parents=True, exist_ok=True)
        cfg_path = suite / f"{arm}.json"
        with _MemorySampler(target / "device-memory.json"):
            _run_cmd(
                [learner_py, "-m", "qorerl.cli", "train", "--config", cfg_path, "--out", run_out],
                target / "train.log",
                env,
            )
        audit_cmd = [
            learner_py,
            "-m",
            "qorerl.cli",
            "validate-run",
            "--run",
            run_out,
            "--out",
            target / "audit",
        ]
        if args.max_logprob_gap > 0:
            audit_cmd.extend(["--max-logprob-gap", str(args.max_logprob_gap)])
        subprocess.run(list(map(str, audit_cmd)), env=env, check=False)
        if arm in ("nvfp4_selective_sq", "nvfp4_bf16_shield_sq"):
            _run_cmd(
                [
                    learner_py,
                    "-m",
                    "qorerl.cli",
                    "report",
                    "--run",
                    run_out,
                    "--view",
                    "calibration",
                    "--out",
                    target / "report.html",
                ],
                target / "report.log",
                env,
            )
        if not args.keep_pt_blobs:
            for pt_file in (run_out / "checkpoints").glob("step-*/learner.pt"):
                pt_file.unlink(missing_ok=True)
        summarize(suite)


def _read_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(suite: Path):
    suite = Path(suite).resolve()
    suite_arms = _suite_arms(suite)
    rows = {}
    frozen_trajectories = {}
    for arm in suite_arms:
        target = arm_dir(suite, arm, suite_arms)
        run_out = target / "run"
        if not (run_out / "metrics.jsonl").is_file():
            continue
        metrics = _read_jsonl(run_out / "metrics.jsonl")
        evals = _read_jsonl(run_out / "eval.jsonl")
        cal = _read_jsonl(run_out / "calibration.jsonl")
        mem_file = target / "device-memory.json"
        mem = json.loads(mem_file.read_text(encoding="utf-8")) if mem_file.is_file() else {}
        cal_evals = [c for c in cal if c.get("event") == "evaluated"]
        cal_applied = [c for c in cal if c.get("event") == "applied"]
        n = len(metrics)
        tail = metrics[-20:] if n >= 20 else metrics
        head = metrics[:20] if n >= 20 else metrics
        max_pre_gap = max((m["pre_update_abs_log_ratio_max"] for m in metrics), default=None)
        cal_times = [c["evaluation_seconds"] for c in cal_evals if c.get("evaluation_seconds") is not None]
        think_closed_vals = [
            m["thinking_closed_fraction"] for m in metrics if "thinking_closed_fraction" in m
        ]
        valid_ans_vals = [
            m["final_answer_valid_fraction"] for m in metrics if "final_answer_valid_fraction" in m
        ]
        frozen_rows = []
        for c in cal_evals:
            fp = (c.get("comparison") or {}).get("frozen_probe")
            if fp is not None:
                frozen_rows.append(
                    {
                        "step": c.get("step"),
                        "optimizer_steps": c.get("optimizer_steps"),
                        "decision": (c.get("comparison") or {}).get("status"),
                        "selected_candidate": (c.get("comparison") or {}).get("selected_candidate"),
                        **fp,
                    }
                )
        if frozen_rows:
            frozen_trajectories[arm] = frozen_rows
        def _acc_val(m):
            return m.get("task_reward_mean", m["reward_mean"])

        overlong_vals = [
            m["overlong_penalty_mean"] for m in metrics if "overlong_penalty_mean" in m
        ]
        rows[arm] = {
            "steps_completed": n,
            "optimizer_updates": metrics[-1]["optimizer_steps"] if metrics else 0,
            "eval_curve": {str(e["step"]): round(e["accuracy"], 4) for e in evals},
            "eval_step0_acc": evals[0]["accuracy"] if evals else None,
            "eval_final_acc": evals[-1]["accuracy"] if evals else None,
            "eval_best_acc": max((e["accuracy"] for e in evals), default=None),
            "train_reward_first20": sum(_acc_val(m) for m in head) / len(head) if head else None,
            "train_reward_last20": sum(_acc_val(m) for m in tail) / len(tail) if tail else None,
            "train_reward_overall": sum(_acc_val(m) for m in metrics) / n if n else None,
            "overlong_penalty_mean": (
                sum(overlong_vals) / len(overlong_vals) if overlong_vals else None
            ),
            "thinking_closed_fraction_mean": (
                sum(think_closed_vals) / len(think_closed_vals) if think_closed_vals else None
            ),
            "final_answer_valid_fraction_mean": (
                sum(valid_ans_vals) / len(valid_ans_vals) if valid_ans_vals else None
            ),
            "loss_mean": sum(m["loss"] for m in metrics) / n if n else None,
            "abs_log_ratio_mean": sum(m["abs_log_ratio_mean"] for m in metrics) / n if n else None,
            "pre_update_abs_log_ratio_max": max_pre_gap,
            "clip_fraction_mean": sum(m["clip_fraction"] for m in metrics) / n if n else None,
            "mean_rollout_s": sum(m["rollout_seconds"] for m in metrics) / n if n else None,
            "mean_train_s": sum(m["train_seconds"] for m in metrics) / n if n else None,
            "mean_sync_s": sum(m["sync_seconds"] for m in metrics) / n if n else None,
            "calibration_windows": len(cal_evals),
            "calibration_applied": len(cal_applied),
            "mean_calibration_s": sum(cal_times) / len(cal_times) if cal_times else None,
            "peak_gpu_mib": mem.get("peak_used_mib"),
            "per_gpu_peak_mib": mem.get("per_gpu_peak_mib"),
            **({"frozen_probe_trajectory": frozen_rows} if frozen_rows else {}),
        }

    write_json(suite / "comparison-summary.json", rows)
    cols = (
        "| Arm | Eval Step 0 | Eval Final | Eval Best "
        "| Train Reward (First 20 → Last 20) | `</think>` Closed % | Mean `|Δlog p|` "
        "| Calib Applied / Windows (Mean s) | Rollout / Train / Sync s | Peak MiB (Per GPU) |"
    )
    md = [
        "# Qwen3-8B Long-CoT NVFP4 Comparison Summary",
        "",
        cols,
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arm, r in rows.items():
        s0 = f"{r['eval_step0_acc']*100:.1f}%" if r["eval_step0_acc"] is not None else "—"
        sf = f"{r['eval_final_acc']*100:.1f}%" if r["eval_final_acc"] is not None else "—"
        sb = f"{r['eval_best_acc']*100:.1f}%" if r["eval_best_acc"] is not None else "—"
        tr = (
            f"{r['train_reward_first20']*100:.1f}% → {r['train_reward_last20']*100:.1f}%"
            if r["train_reward_first20"] is not None
            else "—"
        )
        tc = (
            f"{r['thinking_closed_fraction_mean']*100:.1f}%"
            if r["thinking_closed_fraction_mean"] is not None
            else "—"
        )
        dl = f"{r['abs_log_ratio_mean']:.5f}" if r["abs_log_ratio_mean"] is not None else "—"
        cal_s = (
            f"{r['calibration_applied']}/{r['calibration_windows']} ({r['mean_calibration_s']:.2f}s)"
            if r["calibration_windows"]
            else "0/0"
        )
        rts = (
            f"{r['mean_rollout_s']:.1f} / {r['mean_train_s']:.1f} / {r['mean_sync_s']:.2f}s"
            if r["mean_rollout_s"] is not None
            else "—"
        )
        per_gpu = r.get("per_gpu_peak_mib") or {}
        if per_gpu:
            pk = " / ".join(f"G{gid}:{mib}" for gid, mib in sorted(per_gpu.items()))
        elif r["peak_gpu_mib"]:
            pk = str(r["peak_gpu_mib"])
        else:
            pk = "—"
        md.append(f"| `{arm}` | {s0} | **{sf}** | {sb} | {tr} | {tc} | {dl} | {cal_s} | {rts} | {pk} |")

    for arm, frows in frozen_trajectories.items():
        header = (
            f"## Frozen-Input KL Probe Trajectory (`{arm}` · "
            f"digest `{frows[0]['digest']}` · {frows[0]['rows']} rows)"
        )
        fp_cols = (
            "| Step (`opt`) | Decision (`Selected`) | Frozen Uncalibrated (`S=1`) KL "
            "| Frozen Current KL | Frozen Candidate KL |"
        )
        md.extend(["", header, "", fp_cols, "| --- | --- | --- | --- | --- |"])
        for fp in frows:
            ukl = f"{fp['uncalibrated_kl']:.6f}" if fp.get("uncalibrated_kl") is not None else "—"
            ckl = f"{fp['current_kl']:.6f}" if fp.get("current_kl") is not None else "—"
            nkl = f"{fp['candidate_kl']:.6f}" if fp.get("candidate_kl") is not None else "—"
            sel = fp.get("selected_candidate") or "—"
            md.append(
                f"| Step {fp['step']} (`{fp['optimizer_steps']}`) | `{fp['decision']}` (`{sel}`) "
                f"| `{ukl}` | `{ckl}` | `{nkl}` |"
            )

    (suite / "comparison-summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare")
    prep.add_argument("--suite", required=True)
    prep.add_argument("--env-root", default="/opt/qorerl/envs")
    prep.add_argument("--hf-home", default="")
    prep.add_argument("--data-dir", required=True)
    prep.add_argument("--task-id", choices=("math", "gsm8k"), default="math")
    prep.add_argument("--eval-split", default="test")
    prep.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    prep.add_argument("--worker-placement", choices=("separate", "collocate"), default="collocate")
    prep.add_argument(
        "--collocate-offload",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    prep.add_argument("--rollout-workers", type=int, default=1)
    prep.add_argument("--gpu-memory-utilization", type=float, default=None)
    prep.add_argument(
        "--recompute-granularity",
        choices=("none", "selective", "full"),
        default="full",
    )
    prep.add_argument("--loss-chunk-tokens", type=int, default=512)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--steps", type=int, default=60)
    prep.add_argument("--prompts-per-step", type=int, default=8)
    prep.add_argument("--group-size", type=int, default=8)
    prep.add_argument("--max-new-tokens", type=int, default=6144)
    prep.add_argument("--max-model-len", type=int, default=7168)
    prep.add_argument("--learning-rate", type=float, default=1e-6)
    prep.add_argument(
        "--loss-reduction",
        choices=("token_mean", "sequence_mean"),
        default="token_mean",
    )
    prep.add_argument("--clip-epsilon", type=float, default=0.2)
    prep.add_argument("--clip-epsilon-high", type=float, default=0.28)
    prep.add_argument("--overlong-buffer-tokens", type=int, default=1024)
    prep.add_argument("--overlong-penalty", type=float, default=0.5)
    prep.add_argument("--rpc-timeout", type=float, default=3600.0)
    prep.add_argument("--keep-pt-blobs", action="store_true")
    prep.add_argument("--eval-every", type=int, default=20)
    prep.add_argument("--calibration-every", type=int, default=10)
    prep.add_argument("--first-calibration-step", type=int, default=1)
    prep.add_argument("--scope", choices=("mlp_full_36", "mlp_down_12"), default="mlp_full_36")
    prep.add_argument(
        "--factor-mode",
        choices=("continuous", "power_of_two", "both"),
        default="both",
    )
    prep.add_argument(
        "--candidate-projections",
        default="",
        help="Optional comma-separated projections to fit (e.g. gate_up_proj)",
    )
    prep.add_argument("--alpha-candidates", default="0.25,0.5")
    prep.add_argument("--allow-all-fitted", action="store_true")
    prep.add_argument(
        "--allow-fc1-fitted",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    prep.add_argument("--activation-quantile", type=float, default=0.95)
    prep.add_argument("--outlier-threshold", type=float, default=4.0)
    prep.add_argument("--sparse-channel-ratio", type=float, default=4.0)
    prep.add_argument("--min-channel-occupancy", type=float, default=0.5)
    prep.add_argument("--quant-block-size", type=int, default=16)
    prep.add_argument("--min-select-group-improve-fraction", type=float, default=0.6)
    prep.add_argument("--min-factor-log2-drift", type=float, default=0.25)
    prep.add_argument("--two-stage-refine-top-layers", type=int, default=None)
    prep.add_argument("--drift-trigger-kl-ratio", type=float, default=1.15)
    prep.add_argument("--drift-trigger-metric-ratio", type=float, default=1.25)
    prep.add_argument("--compare-local", action="store_true")
    prep.add_argument("--frozen-probe-rows", type=int, default=64)
    prep.add_argument("--hadamard-block-size", type=int, default=128)
    prep.add_argument(
        "--position-sampling",
        choices=("strided", "contiguous"),
        default="strided",
    )
    prep.add_argument("--max-rows", type=int, default=1024)
    prep.add_argument("--max-rows-per-group", type=int, default=128)
    prep.add_argument("--max-seq-len", type=int, default=0)
    prep.add_argument("--max-singleton-layers", type=int, default=None)
    prep.add_argument(
        "--arms",
        default="",
        help=(
            "Optional comma-separated arms to prepare "
            f"(default: {','.join(ARMS)}; optional Recipe #2 arms: {','.join(OPTIONAL_ARMS)})."
        ),
    )
    prep.add_argument(
        "--bf16-fc1-layers",
        default="",
        help=(
            "Optional comma-separated fc1 layer indices shielded in BF16 for Recipe #2 "
            f"(default when Recipe #2 arms are selected: {','.join(map(str, DEFAULT_BF16_FC1_LAYERS))})."
        ),
    )
    prep.add_argument(
        "--disable-stochastic-rounding",
        action="store_true",
        help="Disable NVFP4 backward gradient stochastic rounding for ablation.",
    )

    run = sub.add_parser("run")
    run.add_argument("--suite", required=True)
    run.add_argument("--arm", choices=(*ALL_ARMS, "all"), default="all")
    run.add_argument("--max-logprob-gap", type=float, default=50.0)
    run.add_argument("--keep-pt-blobs", action="store_true")

    summ = sub.add_parser("summarize")
    summ.add_argument("--suite", required=True)

    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "run":
        run_arms(args)
    elif args.cmd == "summarize":
        print(json.dumps(summarize(Path(args.suite)), indent=2))


if __name__ == "__main__":
    main()
