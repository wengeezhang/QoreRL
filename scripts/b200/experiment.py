"""Prepare and run a gated, single-B200 Qwen3-1.7B smoke experiment.

Run with the learner environment's Python. No cloud provisioning is performed.
"""

import argparse
import hashlib
import json
import math
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
STAGES = ("bf16", "mxfp8", "smoothquant")
REPO = Path(__file__).resolve().parents[2]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def source_revision():
    if (REPO / ".git").exists():
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    if (REPO / ".source-revision").exists():
        return (REPO / ".source-revision").read_text().strip()
    return os.environ.get("QORERL_SOURCE_REVISION", "unknown")


def prepare(args):
    from qorerl.training.config import TrainConfig

    if not math.isfinite(args.max_logprob_gap) or args.max_logprob_gap < 0:
        raise ValueError("max-logprob-gap must be finite and nonnegative")
    if args.calibration_every < 1 or args.steps <= args.calibration_every:
        raise ValueError("Use a positive calibration interval and leave batches after calibration")
    env_root, suite = Path(args.env_root).resolve(), Path(args.suite).resolve()
    configs = {}
    shared = dict(
        model=MODEL,
        model_revision=REVISION,
        seed=42,
        steps=args.steps,
        prompts_per_step=4,
        group_size=4,
        micro_batch_size=1,
        update_epochs=1,
        learning_rate=1e-6,
        max_new_tokens=64,
        max_model_len=512,
        rollout_workers=1,
        worker_placement="collocate",
        gpu_memory_utilization=0.2,
        checkpoint_every=args.steps,
        rpc_timeout=1800,
    )
    for role in ("learner", "rollout"):
        shared[f"{role}_runtime_env"] = {
            "py_executable": shlex.quote(str(env_root / role / "bin/python")),
            "env_vars": {
                "PATH": f"{env_root / role / 'bin'}:/usr/local/cuda/bin:/usr/local/nvidia/bin:"
                "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            },
        }
    for stage in STAGES:
        config = {**shared, "recipe_id": "bf16-baseline-v1"}
        if stage != "bf16":
            config.update(
                recipe_id="mlp-down-v1",
                recipe_options={
                    "precision": "mxfp8",
                    "layers": [7, 15, 20, 25],
                },
            )
        if stage == "smoothquant":
            config["recipe_id"] = "smoothquant-mlp-down-v1"
            config["recipe_options"].update(smoothquant_layers=[7, 15, 20], allow_layer_expansion=True)
            config["recipe_calibration"] = {
                "refresh_every_optimizer_steps": args.calibration_every,
                "approval": args.approval,
                "evaluation_scope": args.evaluation_scope,
                "discover_outliers": True,
                "max_rows": 128,
                "min_relative_improvement": 0.01,
            }
        configs[stage] = TrainConfig(**config).to_dict()
    suite.mkdir(parents=True, exist_ok=False)
    for stage, config in configs.items():
        write_json(suite / f"{stage}.json", config)
    write_json(
        suite / "experiment.json",
        {
            "schema": 1,
            "model": MODEL,
            "model_revision": REVISION,
            "stages": list(STAGES),
            "max_logprob_gap": args.max_logprob_gap,
            "env_root": str(env_root),
            "repository": str(REPO),
            "source_revision": source_revision(),
            "config_sha256": {
                s: hashlib.sha256((suite / f"{s}.json").read_bytes()).hexdigest() for s in STAGES
            },
            "lock_sha256": {
                r: hashlib.sha256((REPO / f"environments/b200/{r}.txt").read_bytes()).hexdigest()
                for r in ("learner", "rollout")
            },
        },
    )
    print(f"Prepared {suite}; no GPU work has started.")


def stage_directory(suite, stage):
    return suite / f"{STAGES.index(stage) + 1:02d}-{stage}"


def check_stage(suite, stage, manifest):
    if source_revision() != manifest["source_revision"]:
        raise ValueError("Source revision changed; prepare a new suite")
    for role, expected in manifest["lock_sha256"].items():
        if hashlib.sha256((REPO / f"environments/b200/{role}.txt").read_bytes()).hexdigest() != expected:
            raise ValueError("Environment lock changed; prepare a new suite")
    for name in STAGES:
        digest = hashlib.sha256((suite / f"{name}.json").read_bytes()).hexdigest()
        if digest != manifest["config_sha256"][name]:
            raise ValueError("Configuration changed; prepare a new suite to preserve comparability")
    for name in STAGES[: STAGES.index(stage)]:
        report = stage_directory(suite, name) / "audit/report.json"
        if not report.is_file() or json.loads(report.read_text()).get("result") != "passed":
            raise ValueError(f"{name} must pass acceptance before {stage}")


def command(argv, log, env):
    print(shlex.join(map(str, argv)), flush=True)
    started = time.time()
    with log.open("x") as output:
        result = subprocess.run(list(map(str, argv)), stdout=output, stderr=subprocess.STDOUT, env=env)
    write_json(
        log.with_suffix(".command.json"),
        {
            "argv": list(map(str, argv)),
            "started_unix": started,
            "seconds": time.time() - started,
            "returncode": result.returncode,
        },
    )
    if result.returncode:
        print(f"Stopped (exit {result.returncode}). Inspect {log}", file=sys.stderr)
        raise SystemExit(result.returncode)


def run_stage(suite, stage):
    manifest = json.loads((suite / "experiment.json").read_text())
    check_stage(suite, stage, manifest)
    root = Path(manifest["env_root"])
    python = root / "learner/bin/python"
    for role in ("learner", "rollout"):
        if not (root / role / "bin/python").is_file():
            raise ValueError(f"Missing {role} environment under {root}")
    directory = stage_directory(suite, stage)
    directory.mkdir(exist_ok=False)
    config = suite / f"{stage}.json"
    env = {
        **os.environ,
        "PATH": f"{root / 'learner/bin'}:{os.environ.get('PATH', '')}",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
    }
    for role in ("learner", "rollout"):
        command(
            [root / role / "bin/python", REPO / "scripts/b200/verify_environment.py", "--role", role],
            directory / f"environment-{role}.log",
            env,
        )
        command(
            [
                root / role / "bin/python",
                "-m",
                "qorerl.cli",
                "gpu-preflight",
                "--config",
                config,
                "--role",
                role,
                "--out",
                directory / f"preflight-{role}",
            ],
            directory / f"preflight-{role}.log",
            env,
        )
    with (directory / "gpu.csv").open("x") as log:
        monitor = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=timestamp,index,uuid,memory.used,utilization.gpu,power.draw",
                "--format=csv",
                "-l",
                "2",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            command(
                [python, "-m", "qorerl.cli", "train", "--config", config, "--out", directory / "run"],
                directory / "train.log",
                env,
            )
        finally:
            monitor.terminate()
            try:
                monitor.wait(timeout=10)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
    # train also returns zero when awaiting review. Only the evidence audit can pass a stage.
    argv = [
        python,
        "-m",
        "qorerl.cli",
        "validate-run",
        "--run",
        directory / "run",
        "--out",
        directory / "audit",
        "--min-updates",
        "2",
        "--check-checkpoints",
        "--max-logprob-gap",
        str(manifest["max_logprob_gap"]),
    ]
    if stage == "smoothquant":
        command(
            [
                python,
                "-m",
                "qorerl.cli",
                "report",
                "--run",
                directory / "run",
                "--view",
                "calibration",
                "--out",
                directory / "calibration.html",
            ],
            directory / "report.log",
            env,
        )
        argv.append("--require-calibration")
    command(argv, directory / "audit.log", env)
    print(f"{stage}: smoke acceptance passed. Evidence: {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--suite", required=True)
    prep.add_argument("--env-root", default="/opt/qorerl/envs")
    prep.add_argument("--steps", type=int, default=60)
    prep.add_argument("--calibration-every", type=int, default=20)
    prep.add_argument("--evaluation-scope", choices=("model_logits", "local"), default="model_logits")
    prep.add_argument("--approval", choices=("manual", "auto"), default="manual")
    prep.add_argument("--max-logprob-gap", type=float, required=True)
    commands.add_parser("download")
    run = commands.add_parser("run")
    run.add_argument("--suite", required=True)
    run.add_argument("--stage", choices=(*STAGES, "all"), required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args)
    elif args.action == "download":
        from huggingface_hub import snapshot_download

        print(
            snapshot_download(
                MODEL,
                revision=REVISION,
                allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "LICENSE*", "*.md"],
            )
        )
    else:
        for stage in STAGES if args.stage == "all" else (args.stage,):
            run_stage(Path(args.suite).resolve(), stage)


if __name__ == "__main__":
    main()
