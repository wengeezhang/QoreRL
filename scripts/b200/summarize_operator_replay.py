"""Summarize isolated native operators replayed on identical saved inputs."""

import argparse
import json
from pathlib import Path

import torch


def compare_tensors(left, right):
    if left.shape != right.shape:
        raise ValueError(f"Operator output shapes differ: {left.shape} vs {right.shape}")
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError("Nonfinite operator output")
    a, b = left.double(), right.double()
    delta = a - b
    return {
        "shape": list(a.shape),
        "left_dtype": str(left.dtype),
        "right_dtype": str(right.dtype),
        "relative_l2": (delta.norm() / a.norm().clamp_min(1e-30)).item(),
        "max_abs": delta.abs().max().item(),
        "unequal_fraction": (a != b).double().mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    left = torch.load(args.directory / "learner-operator-replay.pt", map_location="cpu", weights_only=True)
    right = torch.load(args.directory / "rollout-operator-replay.pt", map_location="cpu", weights_only=True)
    if left.keys() != right.keys():
        raise ValueError("Operator replay coverage differs")
    result = {name: compare_tensors(left[name], right[name]) for name in left}
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    (args.directory / "operator-comparison.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
