"""Collect GSM8K at the frozen initial checkpoint without optimizer updates."""

import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import torch

from qorerl.engines.vllm import VLLMRollout
from qorerl.training.config import TrainConfig
from qorerl.training.contracts import PolicyVersion, WeightSnapshot, validate_and_order_trajectories
from qorerl.training.tasks import make_task


def main():
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--weights", type=Path, required=True, help="Canonical export from the initial learner"
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New JSON file")
    parser.add_argument("--batches", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    if args.out.exists() or args.batches <= 0:
        raise ValueError("Use a new output file and a positive batch count")
    checkpoint = (args.run / "checkpoints/step-000000").resolve()
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    cfg = replace(
        TrainConfig(**metadata["config"]),
        task_id="gsm8k",
        task_options={"data_path": str(args.data.resolve()), "sha256": args.sha256},
        max_new_tokens=args.max_new_tokens,
        max_model_len=2048,
    )
    policy = PolicyVersion.from_dict(metadata["policy_version"])
    if cfg.recipe.is_low_precision or policy.weight_version != 0:
        raise ValueError("Expected frozen initial BF16 policy")
    task = make_task(cfg)
    engine = VLLMRollout(cfg)
    try:
        tensors = torch.load(args.weights, map_location="cpu", weights_only=True)
        engine.install_weights(WeightSnapshot(policy, cfg.model, tensors))
        del tensors
        result = {"checkpoint": str(checkpoint), "config": cfg.to_dict(), "trajectories": [], "batches": []}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        for step in range(1, args.batches + 1):
            prompts = task.batch(step, cfg.prompts_per_step, cfg.seed)
            rows = validate_and_order_trajectories(
                prompts, engine.generate(prompts, policy, cfg.seed + step * 1000003), cfg.group_size, policy
            )
            rewards = task.rewards(prompts, rows)
            result["trajectories"].extend({"step": step, **asdict(row)} for row in rows)
            result["batches"].append(
                {
                    "step": step,
                    "rewards": rewards.tolist(),
                    "response_tokens": sum(len(row.response_ids) for row in rows),
                    "truncated_fraction": sum(row.finish_reason == "length" for row in rows) / len(rows),
                    **task.metrics(rows),
                }
            )
            args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print(json.dumps(result["batches"][-1]), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
