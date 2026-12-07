"""Prepare, execute, and summarize the Qwen3-8B NVFP4 comparison on a single B200 GPU.

Arms (identical seed, data stream, and 200-problem held-out GSM8K greedy evaluation):
  1. direct_nvfp4       : Native NVFP4 (e2m1-e4m3-block16) on 12 MLP down_proj layers
  2. nvfp4_hadamard     : Native NVFP4 + fixed block Hadamard rotation (default block_size=128)
  3. nvfp4_selective_sq : Native NVFP4 + Policy-KL selective SmoothQuant calibration
                          (balanced + selective + both + multi-alpha + early first window + frozen probe)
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
ARMS = ("direct_nvfp4", "nvfp4_hadamard", "nvfp4_selective_sq")
REPO = Path(__file__).resolve().parents[2]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def source_revision():
    if (REPO / ".git").exists():
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if (REPO / ".source-revision").exists():
        return (REPO / ".source-revision").read_text().strip()
    return os.environ.get("QORERL_SOURCE_REVISION", "unknown")


def arm_dir(suite: Path, arm: str) -> Path:
    return suite / f"{ARMS.index(arm) + 1:02d}-{arm.replace('_', '-')}"


def parse_alphas(raw: str) -> list[float]:
    values = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if not values:
        raise ValueError("alpha-candidates must contain at least one number")
    return values


def prepare(args):
    from qorerl.training.config import TrainConfig

    env_root = Path(args.env_root).resolve()
    suite = Path(args.suite).resolve()
    gsm8k_dir = Path(args.gsm8k_dir).resolve()
    manifest = json.loads((gsm8k_dir / "manifest.json").read_text())
    train_info = manifest["splits"]["train"]
    test_info = manifest["splits"]["test"]
    train_path = str((gsm8k_dir / train_info["data_path"]).resolve())
    test_path = str((gsm8k_dir / test_info["data_path"]).resolve())
    alpha_candidates = parse_alphas(args.alpha_candidates)

    shared = dict(
        learner_backend="megatron",
        rollout_backend="vllm",
        model=MODEL,
        model_revision=REVISION,
        task_id="gsm8k",
        task_options={"data_path": train_path, "sha256": train_info["sha256"]},
        seed=args.seed,
        steps=args.steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        micro_batch_size=1,
        update_epochs=1,
        learning_rate=args.learning_rate,
        max_new_tokens=args.max_new_tokens,
        max_model_len=args.max_model_len,
        rollout_workers=1,
        worker_placement="collocate",
        gpu_memory_utilization=args.gpu_memory_utilization,
        checkpoint_every=args.steps,
        keep_checkpoints=1,
        save_learner_weights=args.keep_pt_blobs,
        eval_every=args.eval_every,
        eval_options={
            "data_path": test_path,
            "sha256": test_info["sha256"],
            "max_new_tokens": args.max_new_tokens,
        },
        rpc_timeout=2400.0,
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
    shared["rollout_runtime_env"] = {
        "py_executable": shlex.quote(str(env_root / "rollout/bin/python")),
        "env_vars": {
            **common_worker_env,
            "PATH": f"{env_root / 'rollout/bin'}:{base_path}",
            "VLLM_BATCH_INVARIANT": "1",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        },
    }

    full_mlp = args.scope == "mlp_full_36"
    target_layers = None if full_mlp else list(SCOPED_LAYERS)
    initial_sq_layers = None if full_mlp else list(INITIAL_SQ_LAYERS)
    configs = {}
    for arm in ARMS:
        cfg = dict(shared)
        if arm == "direct_nvfp4":
            cfg["recipe_id"] = "mlp-v1" if full_mlp else "mlp-down-v1"
            opts = {"precision": "nvfp4"}
            if target_layers is not None:
                opts["layers"] = target_layers
            cfg["recipe_options"] = opts
        elif arm == "nvfp4_hadamard":
            cfg["recipe_id"] = "hadamard-mlp-v1" if full_mlp else "hadamard-mlp-down-v1"
            opts = {
                "precision": "nvfp4",
                "block_size": args.hadamard_block_size,
                "seed": args.seed,
            }
            if target_layers is not None:
                opts["layers"] = target_layers
            cfg["recipe_options"] = opts
        elif arm == "nvfp4_selective_sq":
            cfg["recipe_id"] = "smoothquant-mlp-v1" if full_mlp else "smoothquant-mlp-down-v1"
            opts = {
                "precision": "nvfp4",
                "allow_layer_expansion": True,
            }
            if target_layers is not None:
                opts["layers"] = target_layers
            if initial_sq_layers is not None:
                opts["smoothquant_layers"] = initial_sq_layers
            cfg["recipe_options"] = opts
            cal_cfg = {
                "refresh_every_optimizer_steps": args.calibration_every,
                "first_refresh_optimizer_steps": args.first_calibration_step,
                "discover_outliers": True,
                "approval": "auto",
                "evaluation_scope": "model_logits",
                "logits_metric": "kl",
                "sampling_strategy": "balanced",
                "candidate_strategy": "selective",
                "factor_mode": "both",
                "alpha": alpha_candidates[-1],
                "alpha_candidates": alpha_candidates,
                "include_all_fitted": args.allow_all_fitted,
                "min_select_group_improve_fraction": args.min_select_group_improve_fraction,
                "min_factor_log2_drift": args.min_factor_log2_drift,
                "two_stage_refine_top_layers": (
                    args.two_stage_refine_top_layers if args.two_stage_refine_top_layers > 0 else None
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
                "max_singleton_layers": args.max_singleton_layers,
                "evaluate_all_heldout": False,
                "cache_prefix_activations": True,
                "frozen_probe_max_rows": args.frozen_probe_rows,
                "max_rows": args.max_rows,
                "min_relative_improvement": 0.01,
            }
            if cal_cfg["first_refresh_optimizer_steps"] == 0:
                cal_cfg["first_refresh_optimizer_steps"] = None
            cfg["recipe_calibration"] = cal_cfg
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
            "arms": list(ARMS),
            "scoped_layers": target_layers,
            "initial_smoothquant_layers": initial_sq_layers,
            "hadamard_block_size": args.hadamard_block_size,
            "alpha_candidates": alpha_candidates,
            "include_all_fitted": args.allow_all_fitted,
            "min_select_group_improve_fraction": args.min_select_group_improve_fraction,
            "min_factor_log2_drift": args.min_factor_log2_drift,
            "two_stage_refine_top_layers": (
                args.two_stage_refine_top_layers if args.two_stage_refine_top_layers > 0 else None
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
            "eval_every": args.eval_every,
            "calibration_every": args.calibration_every,
            "max_rows": args.max_rows,
            "max_singleton_layers": args.max_singleton_layers,
            "env_root": str(env_root),
            "hf_home": hf_home or None,
            "gsm8k_manifest": manifest,
            "source_revision": source_revision(),
            "config_sha256": {
                arm: hashlib.sha256((suite / f"{arm}.json").read_bytes()).hexdigest() for arm in ARMS
            },
        },
    )
    print(f"Prepared 3-arm Qwen3-8B NVFP4 suite at {suite}")


def _run_cmd(argv, log_path, env):
    print("RUN:", shlex.join(map(str, argv)), flush=True)
    t0 = time.time()
    with open(log_path, "w") as out:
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
        query = "--query-gpu=memory.used,memory.total,utilization.gpu"
        while not self.stop_event.is_set():
            try:
                raw = subprocess.check_output(
                    ["nvidia-smi", query, "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                ).strip()
                parts = [p.strip() for p in raw.splitlines()[0].split(",")]
                self.samples.append(
                    {
                        "ts": round(time.time(), 2),
                        "used_mib": int(parts[0]),
                        "total_mib": int(parts[1]),
                        "gpu_util_pct": int(parts[2]),
                    }
                )
            except Exception:
                pass
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        self.thread.join(timeout=5)
        peak = max((s["used_mib"] for s in self.samples), default=0)
        write_json(
            self.out_path,
            {
                "interval_seconds": self.interval,
                "sample_count": len(self.samples),
                "peak_used_mib": peak,
                "samples": self.samples,
            },
        )


def run_arms(args):
    suite = Path(args.suite).resolve()
    manifest = json.loads((suite / "suite_manifest.json").read_text())
    env_root = Path(manifest["env_root"])
    learner_py = env_root / "learner/bin/python"
    rollout_py = env_root / "rollout/bin/python"
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": str(REPO),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        "OMP_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    }
    if manifest.get("hf_home"):
        env.update(
            {
                "HF_HOME": manifest["hf_home"],
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
            }
        )

    preflight_dir = suite / "preflight"
    if not preflight_dir.exists():
        preflight_dir.mkdir(parents=True)
        preflight_cfg = suite / "nvfp4_selective_sq.json"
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
                env,
            )

    targets = list(ARMS) if args.arm == "all" else [args.arm]
    for arm in targets:
        target = arm_dir(suite, arm)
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
            "--max-logprob-gap",
            "0.1",
        ]
        subprocess.run(list(map(str, audit_cmd)), env=env, check=False)
        if arm == "nvfp4_selective_sq":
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
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(suite: Path):
    suite = Path(suite).resolve()
    rows = {}
    frozen_trajectories = {}
    for arm in ARMS:
        target = arm_dir(suite, arm)
        run_out = target / "run"
        if not (run_out / "metrics.jsonl").is_file():
            continue
        metrics = _read_jsonl(run_out / "metrics.jsonl")
        evals = _read_jsonl(run_out / "eval.jsonl")
        cal = _read_jsonl(run_out / "calibration.jsonl")
        mem_file = target / "device-memory.json"
        mem = json.loads(mem_file.read_text()) if mem_file.is_file() else {}
        cal_evals = [c for c in cal if c.get("event") == "evaluated"]
        cal_applied = [c for c in cal if c.get("event") == "applied"]
        n = len(metrics)
        tail = metrics[-20:] if n >= 20 else metrics
        head = metrics[:20] if n >= 20 else metrics
        max_pre_gap = max((m["pre_update_abs_log_ratio_max"] for m in metrics), default=None)
        cal_times = [c["evaluation_seconds"] for c in cal_evals if c.get("evaluation_seconds") is not None]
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
        rows[arm] = {
            "steps_completed": n,
            "optimizer_updates": metrics[-1]["optimizer_steps"] if metrics else 0,
            "eval_curve": {str(e["step"]): round(e["accuracy"], 4) for e in evals},
            "eval_step0_acc": evals[0]["accuracy"] if evals else None,
            "eval_final_acc": evals[-1]["accuracy"] if evals else None,
            "eval_best_acc": max((e["accuracy"] for e in evals), default=None),
            "train_reward_first20": sum(m["reward_mean"] for m in head) / len(head) if head else None,
            "train_reward_last20": sum(m["reward_mean"] for m in tail) / len(tail) if tail else None,
            "train_reward_overall": sum(m["reward_mean"] for m in metrics) / n if n else None,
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
            **({"frozen_probe_trajectory": frozen_rows} if frozen_rows else {}),
        }

    write_json(suite / "comparison-summary.json", rows)
    cols = (
        "| Arm | Test-200 Step 0 | Test-200 Final | Test-200 Best "
        "| Train Reward (First 20 → Last 20) | Mean `|Δlog p|` | Mean Clip % "
        "| Calib Applied / Windows (Mean s) | Mean Step Sync s | Peak MiB |"
    )
    md = [
        "# Qwen3-8B NVFP4 GSM8K Comparison Summary",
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
        dl = f"{r['abs_log_ratio_mean']:.5f}" if r["abs_log_ratio_mean"] is not None else "—"
        cf = f"{r['clip_fraction_mean']*100:.3f}%" if r["clip_fraction_mean"] is not None else "—"
        cal_s = (
            f"{r['calibration_applied']}/{r['calibration_windows']} ({r['mean_calibration_s']:.2f}s)"
            if r["calibration_windows"]
            else "0/0"
        )
        sy = f"{r['mean_sync_s']:.2f}s" if r["mean_sync_s"] is not None else "—"
        pk = f"{r['peak_gpu_mib']}" if r["peak_gpu_mib"] else "—"
        md.append(f"| `{arm}` | {s0} | **{sf}** | {sb} | {tr} | {dl} | {cf} | {cal_s} | {sy} | {pk} |")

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
            row_str = (
                f"| Step {fp['step']} (`{fp['optimizer_steps']}`) | `{fp['decision']}` (`{sel}`) "
                f"| `{ukl}` | `{ckl}` | `{nkl}` |"
            )
            md.append(row_str)

    (suite / "comparison-summary.md").write_text("\n".join(md) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare")
    prep.add_argument("--suite", required=True)
    prep.add_argument("--env-root", default="/opt/qorerl/envs")
    prep.add_argument("--hf-home", default="")
    prep.add_argument("--gsm8k-dir", required=True)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--steps", type=int, default=60)
    prep.add_argument("--prompts-per-step", type=int, default=8)
    prep.add_argument("--group-size", type=int, default=4)
    prep.add_argument("--max-new-tokens", type=int, default=256)
    prep.add_argument("--max-model-len", type=int, default=512)
    prep.add_argument("--learning-rate", type=float, default=1e-6)
    prep.add_argument("--gpu-memory-utilization", type=float, default=0.13)
    prep.add_argument("--keep-pt-blobs", action="store_true")
    prep.add_argument("--eval-every", type=int, default=20)
    prep.add_argument("--calibration-every", type=int, default=10)
    prep.add_argument("--first-calibration-step", type=int, default=1)
    prep.add_argument("--scope", choices=("mlp_full_36", "mlp_down_12"), default="mlp_full_36")
    prep.add_argument("--alpha-candidates", default="0.25,0.5")
    prep.add_argument("--allow-all-fitted", action="store_true")
    prep.add_argument("--min-select-group-improve-fraction", type=float, default=0.6)
    prep.add_argument("--min-factor-log2-drift", type=float, default=0.25)
    prep.add_argument("--two-stage-refine-top-layers", type=int, default=2)
    prep.add_argument("--drift-trigger-kl-ratio", type=float, default=1.15)
    prep.add_argument("--drift-trigger-metric-ratio", type=float, default=1.25)
    prep.add_argument("--compare-local", action="store_true")
    prep.add_argument("--frozen-probe-rows", type=int, default=64)
    prep.add_argument("--hadamard-block-size", type=int, default=128)
    prep.add_argument("--max-rows", type=int, default=1024)
    prep.add_argument("--max-singleton-layers", type=int, default=5)

    run = sub.add_parser("run")
    run.add_argument("--suite", required=True)
    run.add_argument("--arm", choices=(*ARMS, "all"), default="all")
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
