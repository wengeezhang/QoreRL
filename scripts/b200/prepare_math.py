"""Download immutable Long-CoT math benchmarks and prepare deterministic, hash-pinned subsets.

Sources:
  - Train : BytedTsinghua-SIA/DAPO-Math-17k (deduplicated unique problems, wrapper stripped)
  - Eval  : HuggingFaceH4/MATH-500 (test split, up to 500 problems)
  - Eval  : HuggingFaceH4/aime_2024 (train split, 30 problems)
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

DAPO_REPO = "BytedTsinghua-SIA/DAPO-Math-17k"
MATH500_REPO = "HuggingFaceH4/MATH-500"
AIME2024_REPO = "HuggingFaceH4/aime_2024"

_DAPO_PREFIX_RE = re.compile(
    r"^\s*Solve the following math problem step by step\.\s*"
    r"The last line of your response should be of the form Answer:\s*\$Answer\s*"
    r"\(without quotes\)\s*where\s*\$Answer\s*is the answer to the problem\.\s*",
    re.IGNORECASE,
)
_DAPO_SUFFIX_RE = re.compile(
    r"\s*Remember to put your answer on its own line after\s+[\"']Answer:[\"']\.?\s*$",
    re.IGNORECASE,
)


def clean_dapo_question(prompt_field) -> str:
    """Extract raw problem statement from DAPO chat-prompt field and strip Answer:$Answer wrappers."""
    text = ""
    if isinstance(prompt_field, str):
        stripped = prompt_field.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                return clean_dapo_question(parsed)
            except json.JSONDecodeError:
                pass
        text = stripped
    elif isinstance(prompt_field, dict):
        text = str(prompt_field.get("content", ""))
    elif hasattr(prompt_field, "__iter__"):
        messages = list(prompt_field)
        user_msgs = [m for m in messages if isinstance(m, dict) and m.get("role") == "user"]
        chosen = user_msgs[-1] if user_msgs else (messages[-1] if messages else {})
        text = str(chosen.get("content", "")) if isinstance(chosen, dict) else str(chosen)
    text = _DAPO_PREFIX_RE.sub("", text)
    text = _DAPO_SUFFIX_RE.sub("", text)
    return text.strip()


def extract_dapo_row(raw_row: dict) -> dict | None:
    question = clean_dapo_question(raw_row.get("prompt", raw_row.get("question", "")))
    answer = None
    reward_model = raw_row.get("reward_model")
    if isinstance(reward_model, dict):
        answer = reward_model.get("ground_truth")
    if answer is None:
        answer = raw_row.get("answer")
    answer_str = "" if answer is None else str(answer).strip()
    if not question or not answer_str:
        return None
    return {
        "question": question,
        "answer": answer_str,
        "source": "dapo-math-17k",
    }


def extract_eval_row(raw_row: dict, source_name: str) -> dict | None:
    question = raw_row.get("problem", raw_row.get("question", ""))
    answer = raw_row.get("answer")
    q_str = "" if question is None else str(question).strip()
    a_str = "" if answer is None else str(answer).strip()
    if not q_str or not a_str:
        return None
    out = {
        "question": q_str,
        "answer": a_str,
        "source": source_name,
    }
    for meta_key in ("unique_id", "id", "subject", "level", "year"):
        if raw_row.get(meta_key) is not None:
            out[meta_key] = raw_row[meta_key]
    return out


def deduplicate_rows(rows: list[dict]) -> list[dict]:
    """Deduplicate rows by exact cleaned question string while preserving first-seen ordering."""
    seen = set()
    unique = []
    for row in rows:
        key = row["question"]
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def subset_jsonl(rows: list[dict], count: int, seed: int) -> tuple[bytes, list[int]]:
    if not 0 < count <= len(rows):
        raise ValueError(f"Subset size {count} must be positive and fit source pool ({len(rows)} rows)")
    if count == len(rows):
        indices = list(range(len(rows)))
    else:
        indices = random.Random(seed).sample(range(len(rows)), count)
    selected = [{**rows[index], "source_row": index} for index in indices]
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected).encode("utf-8")
    return payload, indices


def _load_hf_repo_rows(repo_id: str, revision: str | None) -> tuple[str, list[dict]]:
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    info = api.dataset_info(repo_id, revision=revision)
    resolved_sha = info.sha
    local_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            revision=resolved_sha,
            allow_patterns=["*.parquet", "*.jsonl"],
        )
    )
    parquet_files = sorted(p for p in local_dir.rglob("*.parquet") if p.is_file())
    rows = []
    if parquet_files:
        import pyarrow.parquet as pq

        for pfile in parquet_files:
            table = pq.read_table(pfile)
            rows.extend(table.to_pylist())
        return resolved_sha, rows

    jsonl_files = sorted(p for p in local_dir.rglob("*.jsonl") if p.is_file())
    if jsonl_files:
        for jfile in jsonl_files:
            for line in jfile.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        return resolved_sha, rows

    raise RuntimeError(f"No .parquet or .jsonl data files found in {repo_id}@{resolved_sha}")


def prepare(
    output: Path,
    *,
    train_count: int = 2048,
    math500_count: int = 500,
    seed: int = 42,
    primary_eval: str = "math500",
    dapo_revision: str | None = None,
    math500_revision: str | None = None,
    aime_revision: str | None = None,
) -> dict:
    if primary_eval not in ("math500", "aime2024"):
        raise ValueError("primary_eval must be 'math500' or 'aime2024'")
    output.mkdir(parents=True, exist_ok=False)

    dapo_sha, raw_dapo = _load_hf_repo_rows(DAPO_REPO, dapo_revision)
    parsed_dapo = [r for raw in raw_dapo if (r := extract_dapo_row(raw)) is not None]
    unique_dapo = deduplicate_rows(parsed_dapo)
    train_bytes, train_indices = subset_jsonl(unique_dapo, train_count, seed)
    train_file = output / f"train-dapo-{train_count}.jsonl"
    train_file.write_bytes(train_bytes)

    math500_sha, raw_math500 = _load_hf_repo_rows(MATH500_REPO, math500_revision)
    parsed_math500 = [r for raw in raw_math500 if (r := extract_eval_row(raw, "math-500")) is not None]
    math500_bytes, math500_indices = subset_jsonl(parsed_math500, math500_count, seed)
    math500_file = output / f"eval-math500-{math500_count}.jsonl"
    math500_file.write_bytes(math500_bytes)

    aime_sha, raw_aime = _load_hf_repo_rows(AIME2024_REPO, aime_revision)
    parsed_aime = [r for raw in raw_aime if (r := extract_eval_row(raw, "aime-2024")) is not None]
    aime_count = len(parsed_aime)
    aime_bytes, aime_indices = subset_jsonl(parsed_aime, aime_count, seed)
    aime_file = output / f"eval-aime2024-{aime_count}.jsonl"
    aime_file.write_bytes(aime_bytes)

    splits = {
        "train": {
            "repository": DAPO_REPO,
            "revision": dapo_sha,
            "raw_row_count": len(raw_dapo),
            "unique_problem_count": len(unique_dapo),
            "source_rows": train_indices,
            "data_path": train_file.name,
            "sha256": hashlib.sha256(train_bytes).hexdigest(),
            "count": train_count,
        },
        "math500": {
            "repository": MATH500_REPO,
            "revision": math500_sha,
            "raw_row_count": len(parsed_math500),
            "source_rows": math500_indices,
            "data_path": math500_file.name,
            "sha256": hashlib.sha256(math500_bytes).hexdigest(),
            "count": math500_count,
        },
        "aime2024": {
            "repository": AIME2024_REPO,
            "revision": aime_sha,
            "raw_row_count": len(parsed_aime),
            "source_rows": aime_indices,
            "data_path": aime_file.name,
            "sha256": hashlib.sha256(aime_bytes).hexdigest(),
            "count": aime_count,
        },
    }
    splits["test"] = dict(splits[primary_eval])

    manifest = {
        "schema": 1,
        "task_id": "math",
        "seed": seed,
        "primary_eval": primary_eval,
        "splits": splits,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-count", type=int, default=2048)
    parser.add_argument("--math500-count", type=int, default=500)
    parser.add_argument("--primary-eval", choices=("math500", "aime2024"), default="math500")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dapo-revision", default=None)
    parser.add_argument("--math500-revision", default=None)
    parser.add_argument("--aime-revision", default=None)
    args = parser.parse_args()
    manifest = prepare(
        args.out,
        train_count=args.train_count,
        math500_count=args.math500_count,
        seed=args.seed,
        primary_eval=args.primary_eval,
        dapo_revision=args.dapo_revision,
        math500_revision=args.math500_revision,
        aime_revision=args.aime_revision,
    )
    summary = {
        k: {sk: sv for sk, sv in v.items() if sk != "source_rows"}
        for k, v in manifest["splits"].items()
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
