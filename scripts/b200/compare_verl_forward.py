"""Replay the local verl forward helpers without importing its unrelated trainer stack.

Only NVIDIA, dense text, TP=PP=CP=1, no quantization, one sequence at a time.
The original helper sources must be supplied; no verl source is vendored here.
"""

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch

from qorerl.engines.megatron import MegatronLearner
from qorerl.training.config import TrainConfig
from scripts.b200.compare_model_size import REVISIONS
from scripts.b200.diagnose_logprobs import identity, score, write_json
from scripts.b200.summarize_logprob_diagnostic import compare


def reference_functions(directory):
    def unwrap(model):
        while hasattr(model, "module"):
            model = model.module
        return model

    namespace = {"is_npu_available": False, "unwrap_model": unwrap}
    hashes = {}
    for name in ("util.py", "model_forward.py"):
        path = directory / name
        namespace.update(__file__=str(path), __name__="qorerl_verl_reference")
        source = path.read_text()
        hashes[name] = hashlib.sha256(source.encode()).hexdigest()
        tree = ast.parse(source, filename=str(path))
        # Resolve only two infrastructure imports locally: NVIDIA device detection
        # and wrapper unwrapping. Relative util functions come from the first file.
        tree.body = [
            n
            for n in tree.body
            if not (isinstance(n, ast.ImportFrom) and (n.level or (n.module or "").startswith("verl.")))
        ]
        exec(compile(tree, str(path), "exec"), namespace)
    return namespace["gptmodel_forward_model_engine"], hashes


def main():
    from megatron.bridge.models.model_provider import ModelProviderMixin
    from megatron.core.transformer.enums import AttnBackend

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--size", choices=tuple(REVISIONS), default="1.7b")
    parser.add_argument("--attention-backend", choices=("auto", "flash"), default="auto")
    parser.add_argument("--vllm-site-packages", type=Path)
    args = parser.parse_args()
    if args.vllm_site_packages:
        sys.path.append(str(args.vllm_site_packages))
    forward, hashes = reference_functions(args.reference)
    model, revision = REVISIONS[args.size]
    cfg = TrainConfig(model=model, model_revision=revision, recipe_id="bf16-baseline-v1", rpc_timeout=1800)
    original = ModelProviderMixin.apply_overrides_and_finalize

    def finalize(provider, dtype=None, overrides=None):
        return original(
            provider,
            dtype=dtype,
            overrides={
                **(overrides or {}),
                "attention_backend": AttnBackend[args.attention_backend],
                "variable_seq_lengths": True,
                "moe_token_dispatcher_type": "alltoall",
                "moe_router_load_balancing_type": "none",
            },
        )

    try:
        with patch.object(ModelProviderMixin, "apply_overrides_and_finalize", finalize):
            engine = MegatronLearner(cfg)
    except BaseException:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        raise
    output = args.root / args.size / f"verl-forward-{args.attention_backend}"
    output.mkdir(exist_ok=True)
    items = json.loads((args.root / "inputs.json").read_text())
    baseline = json.loads((args.root / args.size / "learner-head-default.json").read_text())
    summary = {
        "reference_hashes": hashes,
        "scope": "Original forward/preprocessing helpers only; not full verl training",
        "attention_backend": args.attention_backend,
        "variants": {},
    }
    try:
        modes = (
            "qorerl-flash-bshd",
            "verl-flash-bshd",
            "verl-flash-thd",
            "qorerl-flash-full-bshd",
            "verl-flash-full-bshd",
            "verl-flash-full-thd",
            "qorerl-flash-train-bshd",
            "qorerl-flash-no-grad-bshd",
        )
        modes = tuple(m.replace("flash", args.attention_backend) for m in modes)
        if args.vllm_site_packages:
            modes += ("qorerl-vllmfa3-bshd",)
        for mode in modes:
            handles = []
            if mode == "qorerl-vllmfa3-bshd":
                from vllm.vllm_flash_attn import flash_attn_varlen_func

                def attention_hook(module, inputs, kwargs, output):
                    q, k, v = (t.squeeze(1).contiguous() for t in inputs[:3])
                    length = q.shape[0]
                    cu = torch.tensor([0, length], device=q.device, dtype=torch.int32)
                    with torch.no_grad():
                        result = flash_attn_varlen_func(
                            q,
                            k,
                            v,
                            length,
                            cu,
                            length,
                            cu,
                            causal=True,
                            softmax_scale=q.shape[-1] ** -0.5,
                            fa_version=3,
                        )
                    return result.reshape_as(output)

                core_model = engine.model
                while hasattr(core_model, "module"):
                    core_model = core_model.module
                for layer in core_model.decoder.layers:
                    handles.append(
                        layer.self_attention.core_attention.register_forward_hook(
                            attention_hook, with_kwargs=True
                        )
                    )
            engine.model.train("-train-" in mode)
            rows = []
            for item in items:
                ids = item["prompt_ids"] + item["response_ids"]
                tokens = torch.tensor(ids if "-full-" in mode else ids[:-1], device="cuda")
                start = len(item["prompt_ids"]) - 1
                with torch.set_grad_enabled("-no-grad-" not in mode):
                    if mode.startswith("qorerl-"):
                        logits = (
                            engine.logits(tokens.unsqueeze(0))[0, start : start + len(item["response_ids"])]
                            .detach()
                            .cpu()
                        )
                    else:
                        nested = torch.nested.as_nested_tensor([tokens], layout=torch.jagged)
                        result = forward(
                            engine.model,
                            nested,
                            {},
                            data_format=mode.rsplit("-", 1)[1],
                            pad_token_id=engine.pad_id,
                        )
                        logits = (
                            result[0][start : start + len(item["response_ids"]), : engine.vocab_size]
                            .detach()
                            .cpu()
                        )
                rows.append({**item, "logprobs": score(logits, item["response_ids"])})
                torch.save(logits.clone(), output / f"{mode}-{identity(item)}.pt")
            for handle in handles:
                handle.remove()
            write_json(output / f"{mode}.json", rows)
            comparisons = {}
            for dataset in ("arithmetic", "gsm8k"):
                selected = [r for r in rows if r["dataset"] == dataset]
                comparisons[dataset] = {
                    "original_learner": compare(selected, baseline, "logprobs", "logprobs")
                }
                for rollout_mode in ("ordinary", "batch-invariant", "aligned"):
                    suffix = "default-native-rope-separate-norm" if rollout_mode == "aligned" else "default"
                    rollout_rows = json.loads(
                        (args.root / args.size / rollout_mode / f"rollout-head-{suffix}.json").read_text()
                    )
                    comparisons[dataset][rollout_mode] = compare(
                        selected, rollout_rows, "logprobs", "decode_logprobs"
                    )
            summary["variants"][mode] = comparisons
            write_json(output / "comparison.json", summary)
            print(
                mode,
                {d: {m: (v["max"], v["above_0_1"]) for m, v in c.items()} for d, c in comparisons.items()},
                flush=True,
            )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
