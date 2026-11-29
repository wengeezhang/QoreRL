"""Run actual QoreRL and original verl rollout entry points on identical saved tokens.

Requires the pinned verl checkout on PYTHONPATH for the reference role. This is
single-GPU, frozen-weight rollout validation, not a full verl training run.
"""

import argparse
import asyncio
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch

from qorerl.engines.vllm import VLLMRollout, WeightLoaderExtension
from qorerl.training.config import TrainConfig
from qorerl.training.contracts import PolicyVersion, Prompt, WeightSnapshot
from scripts.b200.compare_model_size import REVISIONS
from scripts.b200.diagnose_logprobs import DiagnosticWorker, identity, write_json
from scripts.b200.summarize_logprob_diagnostic import compare


class CaptureMixin:
    def path_capture_start(self, tokens):
        model = self.model_runner.model
        original = model.compute_logits
        rows = []

        def capture(*args, **kwargs):
            logits = original(*args, **kwargs)
            if logits.shape[0] != 1 or len(rows) >= len(tokens):
                raise ValueError("Capture requires one serial forced-decode request")
            row = logits[0].float()
            lse = row.logsumexp(0)
            target = row[tokens[len(rows)]]
            rows.append(
                {
                    "logprob": (target - lse).item(),
                    "target_logit": target.item(),
                    "logsumexp": lse.item(),
                    "vocab_size": row.numel(),
                    "masked_logits": int(torch.isneginf(row).sum()),
                }
            )
            return logits

        self._path_capture = (original, rows, len(tokens))
        model.compute_logits = capture

    def path_capture_finish(self):
        original, rows, expected = self._path_capture
        self.model_runner.model.compute_logits = original
        del self._path_capture
        if len(rows) != expected:
            raise ValueError(f"Expected {expected} captured positions, got {len(rows)}")
        return rows

    def path_mask_oov(self, vocab_size):
        from verl.workers.rollout.vllm_rollout.utils import monkey_patch_compute_logits

        monkey_patch_compute_logits(self.model_runner.model, vocab_size)

    def path_config(self):
        return str(self.model_runner.vllm_config)


class QoreRLDiagnosticExtension(CaptureMixin, WeightLoaderExtension, DiagnosticWorker):
    pass


def config(args):
    model, revision = REVISIONS[args.size]
    return TrainConfig(
        model=model,
        model_revision=revision,
        recipe_id="bf16-baseline-v1",
        max_model_len=2048,
        group_size=2,
        max_new_tokens=128,
        gpu_memory_utilization=0.55,
        rpc_timeout=1800,
    )


def save_rows(path, rows):
    write_json(path, rows)
    print(path.name, len(rows), sum(len(x["response_ids"]) for x in rows), flush=True)


def qorerl(args, items, out):
    import vllm
    from transformers import AutoTokenizer

    cfg = config(args)
    llm_cls, sp_cls = vllm.LLM, vllm.SamplingParams

    def construct(**kwargs):
        kwargs.update(
            enable_trace_replay=True,
            max_num_seqs=256,
            max_num_batched_tokens=8192,
            worker_extension_cls="scripts.b200.compare_rollout_paths.QoreRLDiagnosticExtension",
        )
        return llm_cls(**kwargs)

    with patch.object(vllm, "LLM", construct):
        engine = VLLMRollout(cfg)
    tensors = torch.load(
        args.root / args.size / "canonical-weights.pt", map_location="cpu", weights_only=True
    )
    version = PolicyVersion(0, cfg.policy_recipe_id)
    engine.install_weights(WeightSnapshot(version, cfg.model, tensors))
    del tensors
    readback = engine.llm.collective_rpc(
        "diagnostic_load",
        args=(str(args.root / args.size / "canonical-weights.pt"),),
        kwargs={"reload_weights": False},
    )
    write_json(out / "qorerl-weight-readback.json", readback)
    write_json(out / "qorerl-engine-config.json", engine.llm.collective_rpc("path_config"))
    vocab = len(AutoTokenizer.from_pretrained(cfg.model, revision=cfg.model_revision))
    try:
        for masked in (False, True):
            if masked:
                engine.llm.collective_rpc("path_mask_oov", args=(vocab,))
            rows = []
            for item in items:
                tokens = item["response_ids"]

                def params(**kwargs):
                    # Score one saved trajectory at a time; no fresh GRPO group.
                    kwargs.update(n=1, max_tokens=len(tokens), trace_decode_token_ids=tokens, ignore_eos=True)
                    return sp_cls(**kwargs)

                engine.llm.collective_rpc("path_capture_start", args=(tokens,))
                try:
                    with patch.object(vllm, "SamplingParams", params):
                        result = engine.generate(
                            [Prompt(item["group_id"], tuple(item["prompt_ids"]), "")], version, 42
                        )[0]
                finally:
                    captures = engine.llm.collective_rpc("path_capture_finish")[0]
                if list(result.response_ids) != tokens:
                    raise ValueError("Forced token mismatch")
                rows.append(
                    {
                        **item,
                        "logprobs": list(result.behavior_log_probs),
                        "raw_logprobs": [x["logprob"] for x in captures],
                        "capture": captures,
                    }
                )
                write_json(out / f"qorerl-{'masked' if masked else 'original'}.json", rows)
            save_rows(out / f"qorerl-{'masked' if masked else 'original'}.json", rows)
    finally:
        engine.close()


async def verl(args, items, out):
    import ray
    from huggingface_hub import snapshot_download
    from verl.workers.config import HFModelConfig, RolloutConfig
    from verl.workers.rollout.replica import RolloutMode

    from scripts.b200.verl_rollout_reference import ReferenceServer

    cfg = config(args)
    snapshot = snapshot_download(cfg.model, revision=cfg.model_revision, local_files_only=True)
    rc = RolloutConfig(
        name="vllm",
        dtype="bfloat16",
        load_format="auto",
        max_model_len=2048,
        tensor_model_parallel_size=1,
        gpu_memory_utilization=0.55,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_sleep_mode=False,
        max_num_seqs=256,
        max_num_batched_tokens=8192,
        enable_chunked_prefill=True,
        calculate_log_probs=True,
        logprobs_mode="processed_logprobs",
        seed=42,
        engine_kwargs={"vllm": {"enable_trace_replay": True}},
    )
    mc = HFModelConfig(path=snapshot, enable_gradient_checkpointing=False)
    ray.init(num_cpus=2, num_gpus=0, include_dashboard=False, log_to_driver=False)
    server = ReferenceServer(rc, mc, RolloutMode.STANDALONE, [], 0, 0, 1, 1, "0")
    try:
        await server.launch_server()
        readback = await server.collective_rpc(
            "diagnostic_load", args=(str(args.root / args.size / "canonical-weights.pt"),)
        )
        write_json(out / "verl-weight-readback.json", readback)
        write_json(out / "verl-engine-config.json", await server.collective_rpc("path_config"))
        rows = []
        for item in items:
            tokens = item["response_ids"]
            await server.collective_rpc("path_capture_start", args=(tokens,))
            try:
                result = await server.generate(
                    item["prompt_ids"],
                    {
                        "max_tokens": len(tokens),
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                        "logprobs": True,
                        "ignore_eos": True,
                        "trace_decode_token_ids": tokens,
                        "seed": 42 + item["group_id"],
                    },
                    request_id=identity(item),
                )
            finally:
                captures = (await server.collective_rpc("path_capture_finish"))[0]
            if list(result.token_ids) != tokens:
                raise ValueError("Forced token mismatch")
            rows.append(
                {
                    **item,
                    "logprobs": result.log_probs,
                    "raw_logprobs": [x["logprob"] for x in captures],
                    "capture": captures,
                }
            )
            write_json(out / "verl.json", rows)
        save_rows(out / "verl.json", rows)
    finally:
        if hasattr(server, "engine"):
            result = server.engine.shutdown()
            if inspect.isawaitable(result):
                await result
        if getattr(server, "_server_task", None):
            server._server_task.cancel()
        ray.shutdown()


def summarize(args, items, out):
    result = {}
    q = json.loads((out / "qorerl-original.json").read_text())
    m = json.loads((out / "qorerl-masked.json").read_text())
    v = json.loads((out / "verl.json").read_text())
    for records in (q, m, v):
        if len(records) != len(items):
            raise ValueError("Incomplete comparison")
        if any(
            a["prompt_ids"] != b["prompt_ids"] or a["response_ids"] != b["response_ids"]
            for a, b in zip(records, items)
        ):
            raise ValueError("Mismatched input tokens")
        for record, item in zip(records, items, strict=True):
            if identity(record) != identity(item) or record["dataset"] != item["dataset"]:
                raise ValueError("Mismatched record identity")
            if any(
                len(record[field]) != len(item["response_ids"])
                for field in ("logprobs", "raw_logprobs", "capture")
            ):
                raise ValueError("Incomplete per-token capture")
    for dataset in ("arithmetic", "gsm8k"):

        def select(data):
            return [x for x in data if x["dataset"] == dataset]

        result[dataset] = {
            "qorerl_vs_verl": compare(select(q), v, "logprobs", "logprobs"),
            "qorerl_masked_vs_verl": compare(select(m), v, "logprobs", "logprobs"),
            "qorerl_mask_effect": compare(select(q), m, "logprobs", "logprobs"),
            "qorerl_reported_vs_logits": compare(select(q), q, "logprobs", "raw_logprobs"),
            "verl_reported_vs_logits": compare(select(v), v, "logprobs", "raw_logprobs"),
        }
    write_json(out / "comparison.json", result)
    print({d: {k: (x["max"], x["above_0_1"]) for k, x in values.items()} for d, values in result.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("role", choices=["qorerl", "verl", "summarize"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--size", choices=tuple(REVISIONS), default="1.7b")
    p.add_argument("--mode", choices=["ordinary", "batch-invariant"], default="batch-invariant")
    args = p.parse_args()
    os.environ["VLLM_BATCH_INVARIANT"] = "1" if args.mode == "batch-invariant" else "0"
    out = args.root / args.size / "rollout-paths" / args.mode
    out.mkdir(parents=True, exist_ok=True)
    items = json.loads((args.root / "inputs.json").read_text())
    if args.role != "summarize":
        write_json(
            out / f"{args.role}-manifest.json",
            {
                "model": REVISIONS[args.size],
                "input_sha256": hashlib.sha256((args.root / "inputs.json").read_bytes()).hexdigest(),
                "sequences": len(items),
                "positions": sum(len(x["response_ids"]) for x in items),
                "batch_invariance": os.environ["VLLM_BATCH_INVARIANT"],
                "versions": {
                    name: importlib.metadata.version(name)
                    for name in ("torch", "vllm", "transformers", "ray")
                },
                "source_sha256": {
                    name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                    for name in (
                        "compare_rollout_paths.py",
                        "verl_rollout_reference.py",
                        "diagnose_logprobs.py",
                    )
                },
                "scope": (
                    "Serial forced decode through actual rollout entry points; frozen weights; "
                    "not full trainers or distributed weight transfer"
                ),
            },
        )
    if args.role == "verl":
        asyncio.run(verl(args, items, out))
    elif args.role == "qorerl":
        qorerl(args, items, out)
    else:
        summarize(args, items, out)


if __name__ == "__main__":
    main()
