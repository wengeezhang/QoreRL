"""Fixed-token, frozen-pretrained BF16 engine comparison across dense Qwen3 sizes.

This scores preserved 1.7B trajectories under each model; it never treats 1.7B
behavior probabilities as 8B probabilities and never runs optimizer updates.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

from qorerl.training.config import TrainConfig
from scripts.b200.diagnose_logprobs import hf_reference, identity, learner, rollout, write_json
from scripts.b200.summarize_logprob_diagnostic import compare

REVISIONS = {
    "1.7b": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    "8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_records(arithmetic, gsm8k):
    """All original arithmetic cases; one response per GSM8K question, first 128 tokens."""
    selected = []
    for item in arithmetic:
        row = dict(item)
        row["dataset"] = "arithmetic"
        row.pop("behavior_log_probs", None)
        row.pop("logprobs", None)
        selected.append(row)
    seen = set()
    for item in gsm8k:
        group = (item["step"], item["group_id"])
        if group in seen:
            continue
        seen.add(group)
        row = dict(item)
        row["source_step"] = row["step"]
        row["step"] += 1000  # Keep arithmetic and GSM8K identities distinct.
        row["dataset"] = "gsm8k"
        row["response_ids"] = row["response_ids"][:128]
        row.pop("behavior_log_probs", None)
        row.pop("logprobs", None)
        selected.append(row)
    if len({identity(row) for row in selected}) != len(selected):
        raise ValueError("Duplicate diagnostic identities")
    return selected


def prepare(root, source):
    from transformers import AutoTokenizer

    root.mkdir(parents=True, exist_ok=False)
    arithmetic = source / "arithmetic/learner-head-default.json"
    gsm8k = source / "gsm8k-samples-v2.json"
    rows = select_records(json.loads(arithmetic.read_text()), json.loads(gsm8k.read_text())["trajectories"])
    tokenizers = [
        AutoTokenizer.from_pretrained(model, revision=revision) for model, revision in REVISIONS.values()
    ]
    if tokenizers[0].get_vocab() != tokenizers[1].get_vocab():
        raise ValueError("Token vocabularies differ; cannot reuse exact token IDs across models")
    write_json(root / "inputs.json", rows)
    write_json(
        root / "protocol.json",
        {
            "models": REVISIONS,
            "source_files": {str(f): digest(f) for f in (arithmetic, gsm8k)},
            "input_sha256": digest(root / "inputs.json"),
            "tokenizer_vocab_equal": True,
            "threshold": 0.1,
            "sampling": (
                "All 32 original arithmetic trajectories; first response per GSM8K group, "
                "at most 128 response tokens"
            ),
            "weight_source": "Pinned pretrained snapshots; no optimizer updates",
            "interpretation": (
                "Cross-model control changes weights and geometry together; "
                "it cannot isolate parameter count alone"
            ),
            "counts": {
                kind: {
                    "sequences": sum(r["dataset"] == kind for r in rows),
                    "tokens": sum(len(r["response_ids"]) for r in rows if r["dataset"] == kind),
                }
                for kind in ("arithmetic", "gsm8k")
            },
        },
    )


def verify_pretrained_export(cfg, directory):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    path = Path(snapshot_download(cfg.model, revision=cfg.model_revision, local_files_only=True))
    index = {}
    for shard in path.glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as f:
            index.update({key: shard for key in f.keys()})
    exported = torch.load(directory / "canonical-weights.pt", map_location="cpu", weights_only=True)
    tied = json.loads((path / "config.json").read_text()).get("tie_word_embeddings", False)
    comparisons = []
    for name, actual in exported.items():
        source = (
            "model.embed_tokens.weight" if name == "lm_head.weight" and name not in index and tied else name
        )
        with safe_open(index[source], framework="pt", device="cpu") as f:
            expected = f.get_tensor(source).to(actual.dtype)
        equal = torch.equal(actual, expected)
        comparisons.append({"name": name, "source": source, "shape": list(actual.shape), "equal": equal})
    if set(index) - set(exported):
        raise ValueError("Canonical export omitted pretrained tensors")
    write_json(directory / "pretrained-weight-readback.json", comparisons)
    if not all(row["equal"] for row in comparisons):
        raise ValueError("Bridge round-trip differs from pretrained tensors")


def summarize(root, size):
    base = root / size
    left = json.loads((base / "learner-head-default.json").read_text())
    result = {}
    for mode in ("ordinary", "batch-invariant", "aligned"):
        directory = base / mode
        suffix = "default-native-rope-separate-norm" if mode == "aligned" else "default"
        path = directory / f"rollout-head-{suffix}.json"
        if not path.exists():
            continue
        right = json.loads(path.read_text())
        if len(right) != len(left):
            raise ValueError("Incomplete rollout comparison")
        comparisons = {}
        for dataset in ("arithmetic", "gsm8k"):
            a = [r for r in left if r["dataset"] == dataset]
            b = [r for r in right if r["dataset"] == dataset]
            comparisons[dataset] = {
                "learner_vs_decode": compare(a, b, "logprobs", "decode_logprobs"),
                "rollout_prefill_vs_decode": compare(b, b, "prompt_logprobs", "decode_logprobs"),
                "rollout_reported_vs_recomputed": compare(
                    b, b, "reported_decode_logprobs", "decode_logprobs"
                ),
            }
            logits_rows = []
            for row in a:
                learner_logits = torch.load(base / f"learner-False-{identity(row)}.pt", weights_only=True)[
                    "logits"
                ].float()
                rollout_logits = torch.load(
                    directory / f"rollout-decode-{suffix}-{identity(row)}.pt", weights_only=True
                ).float()
                delta = learner_logits - rollout_logits
                logits_rows.append(
                    {
                        "id": identity(row),
                        "max_abs": delta.abs().max().item(),
                        "relative_l2": (delta.double().norm() / learner_logits.double().norm()).item(),
                    }
                )
            comparisons[dataset]["logits_per_sequence"] = logits_rows
            worst = comparisons[dataset]["learner_vs_decode"]["worst_tokens"][0]
            name = identity(worst)
            position, token = worst["position"], worst["token"]
            learner_row = torch.load(base / f"learner-False-{name}.pt", weights_only=True)["logits"][
                position
            ].float()
            rollout_row = torch.load(directory / f"rollout-decode-{suffix}-{name}.pt", weights_only=True)[
                position
            ].float()
            comparisons[dataset]["worst_logprob_decomposition"] = {
                "id": name,
                "position": position,
                "token": token,
                "learner_target_logit": learner_row[token].item(),
                "rollout_target_logit": rollout_row[token].item(),
                "learner_logsumexp": learner_row.logsumexp(0).item(),
                "rollout_logsumexp": rollout_row.logsumexp(0).item(),
                "target_logit_delta": (learner_row[token] - rollout_row[token]).item(),
                "logsumexp_delta": (learner_row.logsumexp(0) - rollout_row.logsumexp(0)).item(),
                "logprob_delta": worst["delta"],
            }
            layer_left = torch.load(base / f"learner-layers-False-{name}.pt", weights_only=True)
            layer_right = torch.load(
                directory / f"rollout-decode-{suffix}-{name}.pt.layers.pt", weights_only=True
            )
            comparisons[dataset]["worst_sequence_first_response_layer_diffs"] = [
                {"layer": i, "max_abs": (value.float() - layer_right[i].float()).abs().max().item()}
                for i, value in sorted(layer_left.items())
            ]
        result[mode] = comparisons
    for dtype in ("torch.float32", "torch.bfloat16"):
        path = base / f"hf-eager-{dtype}.json"
        if path.exists():
            reference = json.loads(path.read_text())
            result[f"hf_{dtype}"] = {
                kind: compare([r for r in left if r["dataset"] == kind], reference, "logprobs", "logprobs")
                for kind in ("arithmetic", "gsm8k")
            }
    write_json(base / "comparison.json", result)
    print(
        json.dumps(
            {
                mode: {
                    kind: {
                        k: {m: v for m, v in metric.items() if m != "worst_tokens"}
                        for k, metric in values.items()
                        if k
                        in (
                            "learner_vs_decode",
                            "rollout_prefill_vs_decode",
                            "rollout_reported_vs_recomputed",
                        )
                    }
                    for kind, values in data.items()
                }
                for mode, data in result.items()
                if not mode.startswith("hf_")
            },
            indent=2,
        )
    )


def replay_common_head(root, size):
    """Probe each mode's worst token with a common FP32 head; not BF16 acceptance."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    base = root / size
    comparisons = json.loads((base / "comparison.json").read_text())
    model, revision = REVISIONS[size]
    snapshot = Path(snapshot_download(model, revision=revision, local_files_only=True))
    tied = json.loads((snapshot / "config.json").read_text()).get("tie_word_embeddings", False)
    name = "model.embed_tokens.weight" if tied else "lm_head.weight"
    weight = None
    for shard in snapshot.glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as f:
            if name in f.keys():
                weight = f.get_tensor(name).cuda().float()
                break
    if weight is None:
        raise ValueError("Output head absent from pinned snapshot")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    rows = []
    for mode in ("ordinary", "batch-invariant", "aligned"):
        suffix = "default-native-rope-separate-norm" if mode == "aligned" else "default"
        for dataset in ("arithmetic", "gsm8k"):
            worst = comparisons[mode][dataset]["learner_vs_decode"]["worst_tokens"][0]
            key, position, token = identity(worst), worst["position"], worst["token"]
            left = torch.load(base / f"learner-False-{key}.pt", weights_only=True)["hidden"][position]
            right = torch.load(
                base / mode / f"rollout-decode-{suffix}-{key}.pt.hidden.pt", weights_only=True
            )[position]
            inputs = torch.stack((left, right)).cuda().float()
            with torch.no_grad():
                logits = torch.nn.functional.linear(inputs, weight)
                lp = logits.log_softmax(-1)[:, token].cpu()
            rows.append(
                {
                    "mode": mode,
                    "dataset": dataset,
                    "id": key,
                    "position": position,
                    "token": token,
                    "original_logprob_gap": worst["absolute_gap"],
                    "common_fp32_head_logprob_gap": abs(lp[0].item() - lp[1].item()),
                    "learner_hidden_logprob": lp[0].item(),
                    "rollout_hidden_logprob": lp[1].item(),
                    "hidden_max_abs": (left.float() - right.float()).abs().max().item(),
                    "hidden_relative_l2": (
                        (left.double() - right.double()).norm() / left.double().norm()
                    ).item(),
                }
            )
    write_json(
        base / "common-fp32-head.json",
        {
            "scope": "Only each mode/dataset's original worst token; not a full regression or BF16 fix",
            "weight_source": f"{model}@{revision}:{name}",
            "tf32": False,
            "results": rows,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("prepare", "learner", "rollout", "hf", "summarize", "head"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--size", choices=tuple(REVISIONS), default="8b")
    parser.add_argument(
        "--mode", choices=("ordinary", "batch-invariant", "aligned"), default="batch-invariant"
    )
    args = parser.parse_args()
    if args.role == "prepare":
        prepare(args.root, args.source)
        return
    if args.role == "summarize":
        summarize(args.root, args.size)
        return
    if args.role == "head":
        replay_common_head(args.root, args.size)
        return
    protocol = json.loads((args.root / "protocol.json").read_text())
    if protocol["input_sha256"] != digest(args.root / "inputs.json"):
        raise ValueError("Frozen input hash changed")
    items = json.loads((args.root / "inputs.json").read_text())
    model, revision = REVISIONS[args.size]
    cfg = TrainConfig(
        model=model,
        model_revision=revision,
        recipe_id="bf16-baseline-v1",
        max_model_len=2048,
        max_new_tokens=512,
        gpu_memory_utilization=0.55,
        rpc_timeout=1800,
    )
    base = args.root / args.size
    out = base / args.mode if args.role == "rollout" else base
    out.mkdir(parents=True, exist_ok=True)
    if args.role == "rollout":
        os.environ["VLLM_BATCH_INVARIANT"] = "0" if args.mode == "ordinary" else "1"
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        link = out / "canonical-weights.pt"
        if not link.exists():
            link.symlink_to(base.resolve() / "canonical-weights.pt")
    options = SimpleNamespace(
        run=args.root,
        output=out,
        full_fp32=False,
        learner_attention_backend=None,
        fp32_residuals=False,
        operator_inputs=None,
        trace_layers=True,
        trace_operators=False,
        default_head_only=True,
        fp32_head=False,
        native_rope=args.mode == "aligned",
        separate_residual_norm=args.mode == "aligned",
        flash_attention_version=None,
    )
    write_json(
        out / f"{args.role}-diagnostic-config.json",
        {
            "config": cfg.to_dict(),
            "mode": args.mode,
            "input_sha256": protocol["input_sha256"],
            "batch_invariance": os.environ.get("VLLM_BATCH_INVARIANT"),
        },
    )
    if args.role == "learner":
        learner(options, items, cfg, restore_initial=False)
        verify_pretrained_export(cfg, base)
    elif args.role == "rollout":
        rollout(options, items, cfg)
    else:
        hf_reference(options, items, cfg)


if __name__ == "__main__":
    main()
