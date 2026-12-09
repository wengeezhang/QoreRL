"""vLLM rollout adapter; canonical-weight refits and explicit recipe rebuilds."""

import gc
import os

import torch

from qorerl.engines.base import validate_install, validate_unchanged_policy_advance
from qorerl.training.contracts import (
    Trajectory,
    decode_recipe_state,
    decode_weight_tensors,
    encode_recipe_state,
    encode_weight_tensors,
)


class WeightLoaderExtension:
    """Runs inside vLLM's worker, where the executable model actually lives."""

    def qorerl_load_weights(self, payload, recipe_state=None, expected_recipe_id=None):
        # vLLM's untyped utility RPC args do not reconstruct nested torch tensors.
        tensors = decode_weight_tensors(payload)
        recipe_state = decode_recipe_state(recipe_state)
        model = self.model_runner.model
        installation = getattr(self, "qorerl_recipe_installation", None)
        if installation is not None:
            incoming_identity = installation.state.validate(recipe_state)
            if expected_recipe_id is not None or installation.state.spec.uses_smoothquant:
                if expected_recipe_id != incoming_identity:
                    raise ValueError("Published policy identity disagrees with the worker's recipe state")
            installation.state.validate_weights(tensors)
            installation.invalidate()
        elif recipe_state is not None:
            raise ValueError("Recipe weights cannot be installed on a BF16 worker")
        try:
            loaded = model.load_weights((name, value.to("cuda")) for name, value in tensors.items())
            if not loaded:
                raise RuntimeError("vLLM did not report any loaded parameters")
            # HF names can fuse into qkv/gate_up names. Check coverage against the
            # executable model's names, not by comparing HF and packed names directly.
            expected = set(dict(model.named_parameters()))
            missing = expected - set(loaded)
            if missing:
                raise RuntimeError(f"Incomplete vLLM refit: {sorted(missing)}")
            if installation is not None:
                if installation.state.spec.uses_smoothquant:
                    installation.state.install_smoothing_factors(recipe_state["scales"])
                installation.refresh()
            torch.cuda.synchronize()
        except BaseException:
            # refresh() publishes its carriers before asynchronous CUDA work is
            # synchronized. A later failure must also disable those new caches.
            if installation is not None:
                installation.invalidate()
            raise
        if installation is not None and installation.state.spec.uses_smoothquant:
            return installation.state.active_identity
        return len(loaded)

    def qorerl_prepare_sleep(self):
        installation = getattr(self, "qorerl_recipe_installation", None)
        if installation is not None:
            installation.clear_caches()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        return True

    def qorerl_refresh_weights(self, expected_recipe_id=None):
        installation = getattr(self, "qorerl_recipe_installation", None)
        if installation is None:
            return 0
        if (
            expected_recipe_id is not None or installation.state.spec.uses_smoothquant
        ) and expected_recipe_id != installation.state.active_identity:
            raise ValueError("Published policy identity disagrees with the worker's recipe state")
        try:
            installation.refresh()
            torch.cuda.synchronize()
        except BaseException:
            installation.invalidate()
            raise
        if installation.state.spec.uses_smoothquant:
            return installation.state.active_identity
        return len(installation.methods)

    def qorerl_execution_report(self):
        from qorerl.validation import environment_report

        installation = getattr(self, "qorerl_recipe_installation", None)
        report = installation.report() if installation is not None else {"precision": "bf16"}
        report["environment"] = environment_report()
        return report


class VLLMRollout:
    def __init__(self, cfg):
        if not torch.cuda.is_available():
            raise RuntimeError("vLLM requires a Ray-assigned NVIDIA GPU; no CPU fallback")
        self._sleep_enabled = bool(cfg.worker_placement == "collocate" and cfg.collocate_offload)
        if self._sleep_enabled and "expandable_segments:true" in os.environ.get(
            "PYTORCH_CUDA_ALLOC_CONF", ""
        ).lower():
            raise RuntimeError(
                "vLLM sleep mode (CuMemAllocator) is incompatible with "
                "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; omit it from rollout_runtime_env"
            )
        from vllm import LLM

        self.cfg, self.policy_version = cfg, None
        self._sleep_state = None
        worker_options = {"worker_extension_cls": "qorerl.engines.vllm.WeightLoaderExtension"}
        if cfg.recipe.is_low_precision:
            worker_options = {
                "worker_cls": "qorerl.engines.vllm_worker.QoreRLRecipeWorker",
                "additional_config": {
                    "qorerl_recipe": {"name": cfg.recipe_id, "options": cfg.recipe_options}
                },
            }
        sleep_options = {"enable_sleep_mode": True} if self._sleep_enabled else {}
        self.llm = LLM(
            model=cfg.model,
            revision=cfg.model_revision,
            tokenizer_revision=cfg.model_revision,
            dtype="bfloat16",
            tensor_parallel_size=1,
            distributed_executor_backend="uni",
            max_model_len=cfg.max_model_len,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            enable_prefix_caching=False,
            enforce_eager=True,
            generation_config="vllm",  # Do not inherit HF sampling penalties/filters.
            seed=cfg.seed,
            **sleep_options,
            **worker_options,
        )

    def sleep(self, level=2):
        if not getattr(self, "_sleep_enabled", False):
            raise RuntimeError(
                "Rollout sleep requires worker_placement='collocate' and collocate_offload=True"
            )
        if level not in (1, 2):
            raise ValueError("vLLM sleep level must be 1 or 2")
        sleep_state = getattr(self, "_sleep_state", None)
        if sleep_state is not None:
            if sleep_state["level"] == level:
                return
            raise RuntimeError("Rollout is already sleeping at a different sleep level")
        if self.policy_version is None:
            raise RuntimeError("Cannot sleep rollout without an acknowledged policy")
        saved_policy = self.policy_version
        self.policy_version = None
        self.llm.collective_rpc("qorerl_prepare_sleep", timeout=self.cfg.rpc_timeout)
        self.llm.sleep(level=level)
        self._sleep_state = {"level": level, "policy_version": saved_policy}

    def install_weights(self, snapshot):
        sleep_state = getattr(self, "_sleep_state", None)
        current_policy = sleep_state["policy_version"] if sleep_state is not None else self.policy_version
        validate_install(snapshot, current_policy, self.cfg)
        # generate() is blocking; no in-flight requests exist at publication.
        # Prefix caching and CUDA graphs are disabled in this initial refit path.
        self.policy_version = None
        if sleep_state is not None:
            self.llm.wake_up(tags=["weights"])
        encoded_weights = getattr(snapshot, "_encoded_payload", None)
        if encoded_weights is None:
            encoded_weights = encode_weight_tensors(snapshot.tensors)
        acknowledgements = self.llm.collective_rpc(
            "qorerl_load_weights",
            args=(
                encoded_weights,
                encode_recipe_state(snapshot.recipe_state),
                snapshot.policy_version.recipe_id,
            ),
            timeout=self.cfg.rpc_timeout,
        )
        if self.cfg.recipe.uses_smoothquant and acknowledgements != [snapshot.policy_version.recipe_id]:
            raise RuntimeError("vLLM worker failed to acknowledge the active SmoothQuant transform identity")
        if sleep_state is not None:
            self.llm.wake_up(tags=["kv_cache"])
            self._sleep_state = None
        self.policy_version = snapshot.policy_version
        return self.policy_version

    def acknowledge_unchanged_policy(self, previous, target):
        sleep_state = getattr(self, "_sleep_state", None)
        current_policy = sleep_state["policy_version"] if sleep_state is not None else self.policy_version
        validated = validate_unchanged_policy_advance(current_policy, previous, target)
        if sleep_state is not None:
            if sleep_state["level"] != 1:
                raise RuntimeError(
                    "Cannot acknowledge unchanged policy after level-2 sleep without weight reload"
                )
            self.llm.wake_up()
            if self.cfg.recipe.is_low_precision:
                acks = self.llm.collective_rpc(
                    "qorerl_refresh_weights",
                    args=(validated.recipe_id,),
                    timeout=self.cfg.rpc_timeout,
                )
                if self.cfg.recipe.uses_smoothquant and acks != [validated.recipe_id]:
                    raise RuntimeError(
                        "vLLM worker failed to acknowledge refreshed SmoothQuant transform identity"
                    )
            self._sleep_state = None
        self.policy_version = validated
        return self.policy_version

    def execution_report(self):
        return {
            "identity": self.policy_version.recipe_id if self.policy_version is not None else None,
            "workers": self.llm.collective_rpc("qorerl_execution_report", timeout=self.cfg.rpc_timeout),
        }

    def generate(self, prompts, policy_version, seed):
        if self.policy_version != policy_version:
            raise ValueError("Rollout must acknowledge the exact requested policy first")
        from vllm import SamplingParams

        params = [
            SamplingParams(
                n=self.cfg.group_size,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
                max_tokens=self.cfg.max_new_tokens,
                logprobs=0,
                seed=seed + p.group_id,
            )
            for p in prompts
        ]
        requests = self.llm.generate(
            [{"prompt_token_ids": list(p.token_ids)} for p in prompts], params, use_tqdm=False
        )
        if len(requests) != len(prompts):
            raise RuntimeError("vLLM returned an incomplete prompt batch")
        result = []
        for prompt, request in zip(prompts, requests, strict=True):
            if tuple(request.prompt_token_ids) != prompt.token_ids:
                raise RuntimeError("vLLM output prompt identity mismatch")
            for output in request.outputs:
                if output.logprobs is None or len(output.logprobs) != len(output.token_ids):
                    raise RuntimeError("vLLM omitted sampled token log probabilities")
                result.append(
                    Trajectory(
                        prompt.group_id,
                        output.index,
                        prompt.token_ids,
                        tuple(output.token_ids),
                        tuple(
                            lp[token].logprob
                            for lp, token in zip(output.logprobs, output.token_ids, strict=True)
                        ),
                        output.text,
                        output.finish_reason,
                        policy_version,
                    )
                )
        return result

    def generate_eval(self, prompts, policy_version, *, max_new_tokens=None):
        """Deterministic greedy n=1 evaluation under the exact active rollout policy."""
        if self.policy_version != policy_version:
            raise ValueError("Rollout must acknowledge the exact requested policy first")
        from vllm import SamplingParams

        limit = self.cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
        params = [
            SamplingParams(
                n=1,
                temperature=0.0,
                top_p=1.0,
                top_k=-1,
                max_tokens=limit,
                logprobs=0,
            )
            for _ in prompts
        ]
        requests = self.llm.generate(
            [{"prompt_token_ids": list(p.token_ids)} for p in prompts], params, use_tqdm=False
        )
        if len(requests) != len(prompts):
            raise RuntimeError("vLLM returned an incomplete eval prompt batch")
        result = []
        for prompt, request in zip(prompts, requests, strict=True):
            if tuple(request.prompt_token_ids) != prompt.token_ids:
                raise RuntimeError("vLLM eval output prompt identity mismatch")
            [output] = request.outputs
            if output.logprobs is None or len(output.logprobs) != len(output.token_ids):
                raise RuntimeError("vLLM omitted eval token log probabilities")
            result.append(
                Trajectory(
                    prompt.group_id,
                    0,
                    prompt.token_ids,
                    tuple(output.token_ids),
                    tuple(
                        lp[token].logprob
                        for lp, token in zip(output.logprobs, output.token_ids, strict=True)
                    ),
                    output.text,
                    output.finish_reason,
                    policy_version,
                )
            )
        return result

    def close(self):
        # Ray terminates this dedicated actor (and its single-process executor).
        del self.llm
