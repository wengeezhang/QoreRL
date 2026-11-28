"""Split a hashed lock so CUDA builds run after their pinned build dependencies."""

import re
from pathlib import Path

BUILD_TOOLS = {"pip", "setuptools", "wheel", "packaging", "ninja", "cmake", "pybind11"}
CUDA_EXTENSIONS = {"transformer-engine-torch", "fast-hadamard-transform"}


def split_lock(source, destination):
    groups = {"tools": [], "packages": [], "extensions": []}
    for entry in re.split(r"\n(?=[a-zA-Z0-9])", Path(source).read_text()):
        match = re.match(r"([a-zA-Z0-9-]+)(?:==|\s+@\s+)", entry)
        if not match:
            continue
        name = match[1]
        group = "tools" if name in BUILD_TOOLS else "extensions" if name in CUDA_EXTENSIONS else "packages"
        groups[group].append(entry.strip())
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name, entries in groups.items():
        (destination / f"{name}.txt").write_text("\n".join(entries) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    args = parser.parse_args()
    split_lock(args.source, args.destination)
