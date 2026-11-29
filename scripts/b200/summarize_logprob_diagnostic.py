"""Compare frozen replay artifacts without loading a model or using a GPU."""

import argparse
import json
import math
from pathlib import Path


def key(item):
    return item["step"], item["group_id"], item["sample_id"]


def compare(left, right, left_field, right_field):
    right = {key(item): item for item in right}
    rows = []
    for item in left:
        other = right[key(item)]
        if item["prompt_ids"] != other["prompt_ids"] or item["response_ids"] != other["response_ids"]:
            raise ValueError("Cannot compare probabilities from different contexts")
        for i, (a, b) in enumerate(zip(item[left_field], other[right_field], strict=True)):
            if not math.isfinite(a) or not math.isfinite(b):
                raise ValueError("Nonfinite log-probability")
            rows.append(
                {
                    "step": item["step"],
                    "group_id": item["group_id"],
                    "sample_id": item["sample_id"],
                    "position": i,
                    "token": item["response_ids"][i],
                    "text": item["text"],
                    "left": a,
                    "right": b,
                    "delta": a - b,
                    "absolute_gap": abs(a - b),
                }
            )
    rows.sort(key=lambda item: item["absolute_gap"], reverse=True)
    return {
        "tokens": len(rows),
        "mean": sum(x["absolute_gap"] for x in rows) / len(rows),
        "max": rows[0]["absolute_gap"],
        "above_0_1": sum(x["absolute_gap"] > 0.1 for x in rows),
        "worst_tokens": rows[:20],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    results = {}
    for mode in (
        "default",
        "fp32",
        "default-separate-norm",
        "fp32-separate-norm",
        "default-native-rope",
        "default-native-rope-separate-norm",
    ):
        lp = args.directory / f"learner-head-{mode.split('-')[0]}.json"
        rp = args.directory / f"rollout-head-{mode}.json"
        if not lp.exists():
            continue
        learner = json.loads(lp.read_text())
        if mode in ("default", "fp32"):
            results[f"learner_{mode}_vs_saved_rollout"] = compare(
                learner, learner, "logprobs", "behavior_log_probs"
            )
        if not rp.exists():
            continue
        rollout = json.loads(rp.read_text())
        # A partial JSON is written after each completed sequence while running.
        available = {key(item) for item in rollout}
        paired = [item for item in learner if key(item) in available]
        results[f"learner_vs_rollout_prefill_{mode}"] = compare(
            paired, rollout, "logprobs", "prompt_logprobs"
        )
        results[f"learner_vs_rollout_decode_{mode}"] = compare(paired, rollout, "logprobs", "decode_logprobs")
        results[f"rollout_prefill_vs_decode_{mode}"] = compare(
            rollout, rollout, "prompt_logprobs", "decode_logprobs"
        )
        results[f"rollout_decode_vs_saved_{mode}"] = compare(
            rollout, rollout, "decode_logprobs", "behavior_log_probs"
        )
    (args.directory / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: {k: v for k, v in result.items() if k != "worst_tokens"}
                for name, result in results.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
