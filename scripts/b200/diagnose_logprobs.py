"""Frozen-checkpoint diagnostics; run each backend in its pinned environment.

This does not train or change acceptance thresholds. Outputs include exact token
contexts and full response logits so follow-up comparisons need no GPU.
"""

import argparse
import importlib.metadata
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def records(run, steps):
    # This tool always restores step-000000. A later rollout after an optimizer
    # update would compare different weights, invalidating the diagnosis.
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    for step in steps:
        earlier = [row for row in metrics if row["step"] < step]
        if any(row["optimizer_steps"] != 0 for row in earlier):
            raise ValueError(f"Step {step} follows an optimizer update; initial-checkpoint replay is invalid")
    items = [
        {"step": row["step"], **item}
        for line in (run / "trajectories.jsonl").read_text().splitlines()
        if (row := json.loads(line))["step"] in steps
        for item in row["trajectories"]
    ]
    if {item["step"] for item in items} != set(steps):
        raise ValueError("Some requested steps have no saved trajectories")
    return items


def identity(item):
    return f"{item['step']}-{item['group_id']}-{item['sample_id']}"


def score(logits, tokens):
    return logits.float().log_softmax(-1).gather(-1, torch.tensor(tokens)[:, None]).squeeze(-1).tolist()


def learner(args, items, cfg, *, restore_initial=True):
    from qorerl.engines.megatron import MegatronLearner

    if args.full_fp32 or args.learner_attention_backend or args.fp32_residuals:
        from megatron.bridge.models.model_provider import ModelProviderMixin

        original = ModelProviderMixin.apply_overrides_and_finalize

        def finalize(provider, dtype=None, overrides=None):
            extra = {}
            if args.full_fp32:
                dtype = torch.float32
                extra["autocast_dtype"] = torch.float32
            if args.learner_attention_backend:
                from megatron.core.transformer.enums import AttnBackend

                extra["attention_backend"] = AttnBackend[args.learner_attention_backend]
            if args.fp32_residuals:
                extra["fp32_residual_connection"] = True
            return original(
                provider,
                dtype=dtype,
                overrides={**(overrides or {}), **extra},
            )

        with patch.object(ModelProviderMixin, "apply_overrides_and_finalize", finalize):
            engine = MegatronLearner(cfg)
    else:
        engine = MegatronLearner(cfg)
    try:
        if restore_initial:
            checkpoint = args.run / "checkpoints/step-000000/learner.pt"
            if args.full_fp32:
                state = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model_state = state["model"]
                if set(model_state) != set(engine.model.state_dict()):
                    model_state = {name.removeprefix("module."): value for name, value in model_state.items()}
                engine.model.load_state_dict(model_state, strict=True)
                engine.optimizer_steps = state["optimizer_steps"]
                del state, model_state
            else:
                engine.restore(checkpoint.read_bytes())
        if engine.optimizer_steps != 0:
            raise ValueError("Expected initial checkpoint before all optimizer updates")
        snapshot = engine.export_weights()
        torch.save(snapshot.tensors, args.output / "canonical-weights.pt")
        write_json(
            args.output / "learner-environment.json",
            {
                **engine.execution_report(),
                "diagnostic_full_fp32_override": args.full_fp32,
                "weight_source": "initial_checkpoint" if restore_initial else "pinned_pretrained_snapshot",
                "model": cfg.model,
                "model_revision": cfg.model_revision,
                "diagnostic_attention_backend": args.learner_attention_backend,
                "diagnostic_fp32_residuals": args.fp32_residuals,
                "actual_parameter_dtypes": sorted({str(p.dtype) for p in engine.model.parameters()}),
            },
        )
        model = engine.modules[0]
        while hasattr(model, "module"):
            model = model.module
        head = model.output_layer
        if args.operator_inputs:
            from scripts.b200.operator_replay import replay_projections

            replay_projections(
                model, "learner", args.operator_inputs, args.output / "learner-operator-replay.pt"
            )
        write_json(args.output / "learner-config.json", {k: str(v) for k, v in vars(model.config).items()})
        for fp32_head in (False,) if args.full_fp32 or args.default_head_only else (False, True):
            captured = {}
            layer_values = {}
            layer_hooks = []
            if args.trace_layers:
                for index, layer in enumerate(model.decoder.layers):

                    def capture_layer(module, inputs, output, index=index):
                        value = output[0] if isinstance(output, tuple) else output
                        layer_values[index] = value[captured["position"], 0].detach().cpu().clone()

                    layer_hooks.append(layer.register_forward_hook(capture_layer))

            def capture(module, inputs, kwargs, output):
                hidden = inputs[0]
                captured["hidden"] = hidden.detach().cpu()
                captured["head_output_dtype"] = str(output[0].dtype)
                if fp32_head:
                    weight = kwargs.get("weight")
                    weight = module.weight if weight is None else weight
                    return F.linear(hidden.float(), weight.float()), output[1]

            hook = head.register_forward_hook(capture, with_kwargs=True)
            result = []
            try:
                for item in items:
                    operator_capture = None
                    if args.trace_operators:
                        from scripts.b200.operator_replay import OperatorCapture

                        operator_capture = OperatorCapture(model, "learner", args.operator_layer).start()
                    ids = item["prompt_ids"] + item["response_ids"]
                    start = len(item["prompt_ids"]) - 1
                    captured["position"] = start
                    # Match the original pre-update forward's autograd mode.
                    # Detach immediately; no backward or optimizer update is run.
                    with (
                        torch.enable_grad(),
                        torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.fp32_residuals),
                    ):
                        logits = (
                            engine.logits(torch.tensor([ids[:-1]], device="cuda"))[0, start:].detach().cpu()
                        )
                    if operator_capture:
                        operator_capture.finish(
                            args.output / f"learner-operators-{fp32_head}-{identity(item)}.pt"
                        )
                    hidden = captured["hidden"].reshape(len(ids) - 1, -1)[start:].clone()
                    result.append(
                        {
                            **item,
                            "logprobs": score(logits, item["response_ids"]),
                            "head_output_dtype": captured["head_output_dtype"],
                        }
                    )
                    torch.save(
                        {"logits": logits, "hidden": hidden},
                        args.output / f"learner-{fp32_head}-{identity(item)}.pt",
                    )
                    if args.trace_layers:
                        torch.save(
                            layer_values, args.output / f"learner-layers-{fp32_head}-{identity(item)}.pt"
                        )
            finally:
                hook.remove()
                for layer_hook in layer_hooks:
                    layer_hook.remove()
            write_json(args.output / f"learner-head-{'fp32' if fp32_head else 'default'}.json", result)
            print(f"learner fp32_head={fp32_head}: {len(result)} sequences", flush=True)
    finally:
        engine.close()


def hf_reference(args, items, cfg):
    from transformers import AutoModelForCausalLM

    canonical = torch.load(args.output / "canonical-weights.pt", map_location="cpu", weights_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model, revision=cfg.model_revision, dtype=torch.float32, attn_implementation="eager"
    )
    model.load_state_dict(canonical, strict=True)
    del canonical
    model.eval().to("cuda")
    for dtype in (torch.float32, torch.bfloat16):
        model.to(dtype)
        result = []
        for item in items:
            ids = item["prompt_ids"] + item["response_ids"]
            start = len(item["prompt_ids"]) - 1
            with torch.no_grad():
                logits = (
                    model(torch.tensor([ids[:-1]], device="cuda"), use_cache=False).logits[0, start:].cpu()
                )
            result.append({**item, "logprobs": score(logits, item["response_ids"])})
        write_json(args.output / f"hf-eager-{dtype}.json", result)
        print(f"HF eager {dtype}: {len(result)} sequences", flush=True)


class DiagnosticWorker:
    """vLLM extension: verify refit and force one saved decode trajectory at a time."""

    def diagnostic_operator_start(self, layer_index=0):
        from scripts.b200.operator_replay import OperatorCapture

        self._operator_capture = OperatorCapture(self.model_runner.model, "rollout", layer_index).start()

    def diagnostic_operator_finish(self, path):
        self._operator_capture.finish(path)
        del self._operator_capture

    def diagnostic_operator_replay(self, inputs_path, output_path):
        from scripts.b200.operator_replay import replay_projections

        replay_projections(self.model_runner.model, "rollout", inputs_path, output_path)

    def diagnostic_load(self, path, *, reload_weights=True):
        tensors = torch.load(path, map_location="cpu", weights_only=True)
        model = self.model_runner.model
        if reload_weights:
            model.load_weights((name, value.to("cuda")) for name, value in tensors.items())
        comparisons = []
        for name, actual in model.named_parameters():
            if name in tensors:
                expected = tensors[name]
            elif ".qkv_proj." in name:
                expected = torch.cat(
                    [tensors[name.replace("qkv_proj", part)] for part in ("q_proj", "k_proj", "v_proj")]
                )
            elif ".gate_up_proj." in name:
                expected = torch.cat(
                    [tensors[name.replace("gate_up_proj", part)] for part in ("gate_proj", "up_proj")]
                )
            else:
                raise ValueError(f"No canonical mapping for {name}")
            value = actual.detach().cpu()
            comparisons.append(
                {
                    "name": name,
                    "shape": list(value.shape),
                    "equal": torch.equal(value, expected),
                    "max_abs_difference": (value.float() - expected.float()).abs().max().item(),
                }
            )
        if not all(row["equal"] for row in comparisons):
            raise ValueError(f"Weight readback failed: {[x for x in comparisons if not x['equal']]}")
        return comparisons

    def diagnostic_capture(self, path):
        rows, hidden = [], []
        layers, layer_hooks = {}, []
        for index, layer in enumerate(self.model_runner.model.model.layers):

            def capture_layer(module, inputs, output, index=index):
                if index not in layers:
                    # vLLM defers residual addition until the next fused norm.
                    # Capture the equivalent block output at the last prompt token.
                    layers[index] = (output[0][-1] + output[1][-1]).detach().cpu().clone()

            layer_hooks.append(layer.register_forward_hook(capture_layer))

        def capture(module, inputs, output):
            if output.shape[0] != 1:
                raise ValueError("Decode capture requires exactly one active request")
            rows.append(output.detach().cpu().clone())
            hidden.append(inputs[1].detach().cpu().clone())

        hook = self.model_runner.model.logits_processor.register_forward_hook(capture)
        self._diagnostic = (hook, rows, hidden, path, layers, layer_hooks)

    def diagnostic_finish(self):
        hook, rows, hidden, path, layers, layer_hooks = self._diagnostic
        hook.remove()
        for layer_hook in layer_hooks:
            layer_hook.remove()
        torch.save(torch.cat(rows), path)
        torch.save(torch.cat(hidden), path + ".hidden.pt")
        torch.save(layers, path + ".layers.pt")
        del self._diagnostic
        return len(rows)

    def diagnostic_separate_residual_norm(self, fp32_residuals=False):
        from vllm.model_executor.layers.layernorm import RMSNorm

        names = []
        for name, module in self.model_runner.model.named_modules():
            if not isinstance(module, RMSNorm):
                continue
            original = module.forward

            def separate(x, residual=None, original=original):
                if residual is None:
                    return original(x)
                if fp32_residuals:
                    summed = x.float() + residual.float()
                    # TE LayerNormLinear and standalone RMSNorm both cast the
                    # input to the BF16 activation/parameter dtype before norm.
                    return original(summed.to(x.dtype)), summed
                summed = x + residual
                return original(summed), summed

            module.forward = separate
            names.append(name)
        return names


def rollout(args, items, cfg):
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=cfg.model,
        revision=cfg.model_revision,
        tokenizer_revision=cfg.model_revision,
        dtype="float32" if args.full_fp32 else "bfloat16",
        tensor_parallel_size=1,
        distributed_executor_backend="uni",
        max_model_len=cfg.max_model_len,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        enable_prefix_caching=False,
        enforce_eager=True,
        enable_trace_replay=True,
        generation_config="vllm",
        seed=cfg.seed,
        hf_overrides={"head_dtype": "float32"} if args.fp32_head else {},
        worker_extension_cls="scripts.b200.diagnose_logprobs.DiagnosticWorker",
        compilation_config={"custom_ops": ["all", "-rotary_embedding"]} if args.native_rope else {},
        attention_config={"backend": "FLASH_ATTN", "flash_attn_version": args.flash_attention_version}
        if args.flash_attention_version
        else {},
    )
    comparisons = llm.collective_rpc("diagnostic_load", args=(str(args.output / "canonical-weights.pt"),))
    mode = "fp32" if args.fp32_head else "default"
    if args.native_rope:
        mode += "-native-rope"
    if args.separate_residual_norm or args.fp32_residuals:
        mode += "-separate-norm"
        changed = llm.collective_rpc("diagnostic_separate_residual_norm", args=(args.fp32_residuals,))
        write_json(args.output / f"rollout-norm-ablation-{mode}.json", changed)
    write_json(args.output / f"rollout-weight-readback-{mode}.json", comparisons)
    if args.operator_inputs:
        llm.collective_rpc(
            "diagnostic_operator_replay",
            args=(str(args.operator_inputs), str(args.output / "rollout-operator-replay.pt")),
        )
    results = []
    for item in items:
        ids = item["prompt_ids"] + item["response_ids"]
        response = llm.generate(
            [{"prompt_token_ids": ids}],
            SamplingParams(max_tokens=1, temperature=1, top_p=1, top_k=-1, prompt_logprobs=0),
            use_tqdm=False,
        )[0]
        start = len(item["prompt_ids"])
        prompt_lp = [
            response.prompt_logprobs[start + i][token].logprob for i, token in enumerate(item["response_ids"])
        ]
        path = args.output / f"rollout-decode-{mode}-{identity(item)}.pt"
        llm.collective_rpc("diagnostic_capture", args=(str(path),))
        if args.trace_operators:
            llm.collective_rpc("diagnostic_operator_start", args=(args.operator_layer,))
        try:
            decoded = llm.generate(
                [{"prompt_token_ids": item["prompt_ids"]}],
                SamplingParams(
                    max_tokens=len(item["response_ids"]),
                    ignore_eos=True,
                    temperature=1,
                    top_p=1,
                    top_k=-1,
                    trace_decode_token_ids=item["response_ids"],
                    logprobs=0,
                ),
                use_tqdm=False,
            )[0]
            if list(decoded.outputs[0].token_ids) != item["response_ids"]:
                raise ValueError("Forced decode did not follow the saved sequence")
        finally:
            llm.collective_rpc("diagnostic_finish")
            if args.trace_operators:
                llm.collective_rpc(
                    "diagnostic_operator_finish",
                    args=(str(args.output / f"rollout-operators-{identity(item)}.pt"),),
                )
        logits = torch.load(path, map_location="cpu", weights_only=True)
        results.append(
            {
                **item,
                "prompt_logprobs": prompt_lp,
                "decode_logprobs": score(logits, item["response_ids"]),
                "reported_decode_logprobs": [
                    lp[token].logprob
                    for lp, token in zip(decoded.outputs[0].logprobs, item["response_ids"], strict=True)
                ],
            }
        )
        write_json(args.output / f"rollout-head-{mode}.json", results)
        print(f"rollout head={mode} sequence={identity(item)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("learner", "rollout", "hf"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", nargs="+", type=int, default=[2, 6])
    parser.add_argument("--fp32-head", action="store_true")
    parser.add_argument("--learner-attention-backend", choices=("flash", "fused", "unfused"))
    parser.add_argument("--flash-attention-version", type=int, choices=(2, 3, 4))
    parser.add_argument("--fp32-residuals", action="store_true", help="Diagnostic: retain FP32 residual sums")
    parser.add_argument(
        "--native-rope", action="store_true", help="Diagnostic: match unfused BF16 RoPE rounding"
    )
    parser.add_argument("--separate-residual-norm", action="store_true")
    parser.add_argument("--trace-layers", action="store_true")
    parser.add_argument(
        "--trace-operators", action="store_true", help="Capture first-block operator boundaries"
    )
    parser.add_argument(
        "--operator-inputs", type=Path, help="Replay projections/norms on saved learner inputs"
    )
    parser.add_argument("--operator-layer", type=int, default=0)
    parser.add_argument("--sample-key")
    parser.add_argument("--full-fp32", action="store_true", help="Diagnostic only; not a BF16 acceptance run")
    parser.add_argument(
        "--default-head-only", action="store_true", help="Skip the extra output-head ablation"
    )
    parser.add_argument(
        "--frozen-records", type=Path, help="Explicit frozen-snapshot sample bundle, e.g. GSM8K"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    versions = {}
    for package in ("torch", "transformer-engine", "flash-attn", "flash-attn-4", "vllm"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    write_json(
        args.output / f"{args.role}-invocation-{time.time_ns()}.json",
        {
            "arguments": {
                key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
            },
            "packages": versions,
            "environment": {
                name: os.environ.get(name)
                for name in (
                    "PYTHONPATH",
                    "VLLM_BATCH_INVARIANT",
                    "NVTE_FLASH_ATTN",
                    "NVTE_FUSED_ATTN",
                )
            },
        },
    )
    from qorerl.training.config import TrainConfig

    metadata = json.loads((args.run / "checkpoints/step-000000/metadata.json").read_text())
    cfg = TrainConfig(**metadata["config"])
    frozen = json.loads(args.frozen_records.read_text()) if args.frozen_records else None
    if frozen is not None:
        if frozen["checkpoint"] != str((args.run / "checkpoints/step-000000").resolve()):
            raise ValueError("Frozen samples refer to a different checkpoint")
        sample_cfg = TrainConfig(**frozen["config"])
        if (sample_cfg.model, sample_cfg.model_revision, sample_cfg.policy_recipe_id) != (
            cfg.model,
            cfg.model_revision,
            cfg.policy_recipe_id,
        ):
            raise ValueError("Frozen samples refer to a different model or recipe")
        if any(row["policy_version"] != metadata["policy_version"] for row in frozen["trajectories"]):
            raise ValueError("Frozen samples must use the initial checkpoint policy")
        cfg = sample_cfg
    if cfg.recipe.is_low_precision:
        raise ValueError("This diagnostic requires the BF16 baseline")
    torch.manual_seed(cfg.seed)
    items = frozen["trajectories"] if frozen is not None else records(args.run, args.steps)
    if not items:
        raise ValueError("No replay trajectories")
    if args.sample_key:
        items = [item for item in items if identity(item) == args.sample_key]
        if not items:
            raise ValueError("No saved sample matches --sample-key")
    {"learner": learner, "rollout": rollout, "hf": hf_reference}[args.role](args, items, cfg)


if __name__ == "__main__":
    main()
