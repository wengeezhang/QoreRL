"""Fail before model loading if the B200 environment differs from its lock."""

import argparse
import importlib.metadata
import json
import platform
import re
import tomllib
from pathlib import Path


def locked_versions(lock):
    text = lock.read_text()
    versions = dict(re.findall(r"^([a-zA-Z0-9-]+)==([^\s]+)", text, re.MULTILINE))
    metadata = tomllib.loads((lock.parent / "uv.toml").read_text())["dependency-metadata"]
    source_versions = {item["name"]: item["version"] for item in metadata}
    for name in re.findall(r"^([a-zA-Z0-9-]+)\s+@\s+", text, re.MULTILINE):
        # URL archives are hash-pinned in the lock; also check their installed version.
        versions[name] = source_versions[name]
    return versions


def verify(role, *, require_gpu=True):
    import torch

    lock = Path(__file__).resolve().parents[2] / f"environments/b200/{role}.txt"
    mismatches = []
    versions = {}
    for name, expected in locked_versions(lock).items():
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        versions[name] = installed
        if installed != expected:
            mismatches.append(f"{name}: expected {expected}, got {installed}")
    if platform.python_version() != "3.12.13":
        mismatches.append("Requires Python 3.12.13")
    if torch.version.cuda != "13.0":
        mismatches.append(f"Requires a CUDA 13.0 PyTorch build, got {torch.version.cuda}")
    if require_gpu:
        if torch.cuda.device_count() != 1:
            mismatches.append("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
        elif "B200" not in torch.cuda.get_device_name(0) or torch.cuda.get_device_capability(0) != (10, 0):
            mismatches.append("This experiment targets a B200 (SM100)")
    print(
        json.dumps(
            {
                "role": role,
                "python": platform.python_version(),
                "versions": versions,
                "mismatches": mismatches,
                "gpu_checked": require_gpu,
            },
            indent=2,
        )
    )
    return 1 if mismatches else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("learner", "rollout"), required=True)
    raise SystemExit(verify(parser.parse_args().role))
