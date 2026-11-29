"""Download immutable GSM8K sources and prepare deterministic, hash-pinned subsets."""

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
BASE = f"https://raw.githubusercontent.com/openai/grade-school-math/{REVISION}/grade_school_math/data"


def subset(payload, count, seed):
    rows = [json.loads(line) for line in payload.decode().splitlines() if line.strip()]
    if not 0 < count <= len(rows):
        raise ValueError("Subset size must be positive and fit the source split")
    indices = random.Random(seed).sample(range(len(rows)), count)
    selected = [{**rows[index], "source_row": index} for index in indices]
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected).encode()
    return data, indices


def prepare(output, train_count, test_count, seed):
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"repository": "openai/grade-school-math", "revision": REVISION, "seed": seed, "splits": {}}
    for split, count in (("train", train_count), ("test", test_count)):
        url = f"{BASE}/{split}.jsonl"
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
        data, indices = subset(payload, count, seed)
        target = output / f"{split}-{count}.jsonl"
        target.write_bytes(data)
        manifest["splits"][split] = {
            "url": url,
            "source_sha256": hashlib.sha256(payload).hexdigest(),
            "source_rows": indices,
            "data_path": target.name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "count": count,
        }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=128)
    parser.add_argument("--test-count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(prepare(args.out, args.train_count, args.test_count, args.seed), indent=2))


if __name__ == "__main__":
    main()
