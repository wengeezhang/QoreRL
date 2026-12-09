"""Small, explicit configuration surface; unsupported execution is rejected."""

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

from qorerl.observability.config import RecipeObservationConfig
from qorerl.recipes.calibration import CalibrationConfig
from qorerl.recipes.spec import resolve_recipe


@dataclass(frozen=True)
class TrainConfig:
    learner_backend: str = "megatron"
    rollout_backend: str = "vllm"
    model: str = "Qwen/Qwen3-0.6B"
    model_revision: str = "main"
    task_id: str = "arithmetic"
    task_options: dict = field(default_factory=dict)
    seed: int = 42
    steps: int = 10
    prompts_per_step: int = 4
    group_size: int = 4
    micro_batch_size: int = 2
    update_epochs: int = 1
    learning_rate: float = 1e-6
    clip_epsilon: float = 0.2
    clip_epsilon_high: float | None = None
    loss_reduction: str = "sequence_mean"
    overlong_buffer_tokens: int = 0
    overlong_penalty: float = 0.0
    max_grad_norm: float = 1.0
    max_new_tokens: int = 64
    max_model_len: int = 512
    rollout_workers: int = 1
    worker_placement: str = "separate"
    collocate_offload: bool = False
    gpu_memory_utilization: float | None = None
    recompute_granularity: str | None = None
    loss_chunk_tokens: int = 512
    checkpoint_every: int = 5
    keep_checkpoints: int | None = None
    save_learner_weights: bool = True
    eval_every: int = 0
    eval_options: dict = field(default_factory=dict)
    rpc_timeout: float = 600.0
    recipe_id: str = "mlp-down-v1"
    recipe_options: dict = field(default_factory=dict)
    recipe_observation: dict = field(default_factory=dict)
    recipe_calibration: dict = field(default_factory=dict)
    learner_runtime_env: dict = field(default_factory=dict)
    rollout_runtime_env: dict = field(default_factory=dict)

    @property
    def is_cpu_test(self):
        return self.learner_backend == self.rollout_backend == "torch_test"

    @property
    def recipe(self):
        return resolve_recipe(self.recipe_id, self.recipe_options)

    @property
    def policy_recipe_id(self):
        return self.recipe.identity

    @property
    def observation(self):
        return RecipeObservationConfig.from_dict(self.recipe_observation)

    @property
    def calibration(self):
        return CalibrationConfig.from_dict(self.recipe_calibration)

    @property
    def active_calibration(self):
        if self.recipe_calibration or self.recipe.candidate_handler is not None:
            return self.calibration
        return None

    def __post_init__(self):
        if self.task_id not in ("arithmetic", "gsm8k", "math"):
            raise ValueError("task_id must be arithmetic, gsm8k, or math")
        if not isinstance(self.task_options, dict):
            raise ValueError("task_options must be an object")
        if self.task_id == "arithmetic" and self.task_options:
            raise ValueError("arithmetic does not accept task_options")
        if self.task_id in ("gsm8k", "math"):
            if self.is_cpu_test:
                raise ValueError(f"{self.task_id} requires native model/tokenizer engines")
            allowed_task_keys = (
                {"data_path", "sha256"}
                if self.task_id == "gsm8k"
                else {"data_path", "sha256", "enable_thinking"}
            )
            if not {"data_path", "sha256"} <= set(self.task_options) <= allowed_task_keys:
                raise ValueError(f"{self.task_id} requires data_path and sha256 in task_options")
            if (
                "enable_thinking" in self.task_options
                and type(self.task_options["enable_thinking"]) is not bool
            ):
                raise ValueError("math task_options.enable_thinking must be a bool")
            path, digest = self.task_options["data_path"], self.task_options["sha256"]
            if not isinstance(path, str) or not path.strip():
                raise ValueError(f"{self.task_id} data_path must be a nonempty path")
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
            ):
                raise ValueError(f"{self.task_id} sha256 must be a lowercase SHA256 digest")
        if self.recompute_granularity not in (None, "selective", "full"):
            raise ValueError("recompute_granularity must be None, 'selective', or 'full'")
        if type(self.loss_chunk_tokens) is not int or self.loss_chunk_tokens < 0:
            raise ValueError("loss_chunk_tokens must be a nonnegative integer")
        if self.worker_placement not in ("separate", "collocate"):
            raise ValueError("worker_placement must be separate or collocate")
        if type(self.collocate_offload) is not bool:
            raise ValueError("collocate_offload must be a bool")
        if self.collocate_offload and self.worker_placement != "collocate":
            raise ValueError("collocate_offload requires worker_placement='collocate'")
        if self.worker_placement == "collocate" and self.rollout_workers != 1:
            raise ValueError("collocate currently requires exactly one rollout worker")
        if self.gpu_memory_utilization is None:
            # Reserve room for learner parameters, optimizer state and activations
            # when both engines remain resident on one GPU, or allow full KV cache
            # sizing when bidirectional offload puts the learner to sleep first.
            default_util = (
                0.75
                if self.worker_placement == "collocate" and self.collocate_offload
                else (0.2 if self.worker_placement == "collocate" else 0.7)
            )
            object.__setattr__(self, "gpu_memory_utilization", default_util)
        pair = (self.learner_backend, self.rollout_backend)
        if pair not in {("megatron", "vllm"), ("torch_test", "torch_test")}:
            raise ValueError("Supported pairs: megatron/vllm or explicit torch_test/torch_test")
        recipe = self.recipe
        if not isinstance(self.recipe_calibration, dict):
            raise ValueError("recipe_calibration must be an object")
        calibration = self.active_calibration
        if (
            calibration
            and calibration.evaluation_scope == "model_logits"
            and not hasattr(recipe.candidate_handler, "prepare_model_candidate")
        ):
            raise ValueError("This recipe does not support model_logits candidate evaluation")
        if (
            calibration
            and recipe.candidate_handler is None
            and not (calibration.discovery_only and not self.is_cpu_test)
        ):
            raise ValueError("This recipe cannot prepare candidates; native recipes support discovery_only")
        if self.is_cpu_test and not (
            recipe.name == "fp32-test-v1" or (recipe.is_mxfp8 and recipe.uses_smoothquant)
        ):
            raise ValueError(
                "CPU test engines only support fp32-test-v1 and explicit SmoothQuant emulation; "
                "no native quantization fallback"
            )
        if not self.is_cpu_test and recipe.name == "fp32-test-v1":
            raise ValueError("fp32-test-v1 requires the explicit CPU test engines")
        observation = self.observation
        if observation.enabled and (self.is_cpu_test or not recipe.is_mxfp8):
            raise ValueError("recipe_observation requires a native Megatron MXFP8 recipe; no CPU fallback")
        if observation.enabled and recipe.uses_smoothquant:
            raise ValueError(
                "Use recipe_calibration for SmoothQuant evidence; Recipe Insights compares the fixed recipes"
            )
        for name in (
            "steps",
            "prompts_per_step",
            "micro_batch_size",
            "update_epochs",
            "max_new_tokens",
            "max_model_len",
            "rollout_workers",
            "checkpoint_every",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.group_size) is not int or self.group_size < 2:
            raise ValueError("group_size must be >= 2")
        if self.rollout_workers > self.prompts_per_step:
            raise ValueError("Each rollout worker must receive at least one prompt")
        for name in ("learning_rate", "max_grad_norm", "rpc_timeout"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if (
            type(self.gpu_memory_utilization) not in (int, float)
            or not 0 < self.clip_epsilon < 1
            or not 0 < self.gpu_memory_utilization < 1
        ):
            raise ValueError("clip_epsilon and gpu_memory_utilization must be between 0 and 1")
        if self.clip_epsilon_high is not None and (
            type(self.clip_epsilon_high) not in (int, float)
            or not math.isfinite(self.clip_epsilon_high)
            or self.clip_epsilon_high <= 0
        ):
            raise ValueError("clip_epsilon_high must be a positive finite number or None")
        if self.loss_reduction not in ("sequence_mean", "token_mean"):
            raise ValueError("loss_reduction must be 'sequence_mean' or 'token_mean'")
        if (
            type(self.overlong_buffer_tokens) is not int
            or not 0 <= self.overlong_buffer_tokens <= self.max_new_tokens
        ):
            raise ValueError("overlong_buffer_tokens must be an integer in [0, max_new_tokens]")
        if (
            type(self.overlong_penalty) not in (int, float)
            or not math.isfinite(self.overlong_penalty)
            or self.overlong_penalty < 0
        ):
            raise ValueError("overlong_penalty must be a nonnegative finite number")
        if self.overlong_penalty > 0 and self.overlong_buffer_tokens == 0:
            raise ValueError("overlong_penalty > 0 requires overlong_buffer_tokens > 0")
        if self.max_new_tokens >= self.max_model_len:
            raise ValueError("max_new_tokens must leave room for the prompt")
        if self.keep_checkpoints is not None and (
            type(self.keep_checkpoints) is not int or self.keep_checkpoints < 1
        ):
            raise ValueError("keep_checkpoints must be a positive integer or None")
        if type(self.save_learner_weights) is not bool:
            raise ValueError("save_learner_weights must be a bool")
        if type(self.eval_every) is not int or self.eval_every < 0:
            raise ValueError("eval_every must be a nonnegative integer")
        if not isinstance(self.eval_options, dict):
            raise ValueError("eval_options must be an object")
        if self.eval_every == 0 and self.eval_options:
            raise ValueError("eval_options requires eval_every > 0")
        if self.eval_every > 0:
            eval_limit = self.eval_options.get("max_new_tokens", self.max_new_tokens)
            if type(eval_limit) is not int or eval_limit <= 0 or eval_limit >= self.max_model_len:
                raise ValueError("eval max_new_tokens must be a positive integer below max_model_len")
            if self.task_id in ("gsm8k", "math"):
                allowed_eval_extra = (
                    {"max_new_tokens"} if self.task_id == "gsm8k" else {"max_new_tokens", "enable_thinking"}
                )
                keys = set(self.eval_options) - allowed_eval_extra
                if keys != {"data_path", "sha256"}:
                    raise ValueError(f"{self.task_id} eval_options requires data_path and sha256")
                if (
                    "enable_thinking" in self.eval_options
                    and type(self.eval_options["enable_thinking"]) is not bool
                ):
                    raise ValueError("math eval_options.enable_thinking must be a bool")
                epath, edigest = self.eval_options["data_path"], self.eval_options["sha256"]
                if not isinstance(epath, str) or not epath.strip():
                    raise ValueError(f"{self.task_id} eval data_path must be a nonempty path")
                if (
                    not isinstance(edigest, str)
                    or len(edigest) != 64
                    or any(c not in "0123456789abcdef" for c in edigest)
                ):
                    raise ValueError(f"{self.task_id} eval sha256 must be a lowercase SHA256 digest")
                if (
                    edigest == self.task_options["sha256"]
                    or Path(epath).resolve() == Path(self.task_options["data_path"]).resolve()
                ):
                    raise ValueError(
                        f"{self.task_id} eval dataset must be disjoint from training task_options"
                    )
            else:
                extra = set(self.eval_options) - {"count", "seed", "max_new_tokens"}
                if extra:
                    raise ValueError(f"Unsupported eval_options fields: {sorted(extra)}")
                count = self.eval_options.get("count", 16)
                seed = self.eval_options.get("seed", self.seed + 999983)
                if type(count) is not int or count <= 0 or type(seed) is not int:
                    raise ValueError("eval count must be a positive int and seed must be an int")

    @classmethod
    def load(cls, path):
        path = Path(path)
        data = json.loads(path.read_text())
        task_options = data.get("task_options")
        if isinstance(task_options, dict) and isinstance(task_options.get("data_path"), str):
            task_options["data_path"] = str((path.parent / task_options["data_path"]).resolve())
        eval_options = data.get("eval_options")
        if isinstance(eval_options, dict) and isinstance(eval_options.get("data_path"), str):
            eval_options["data_path"] = str((path.parent / eval_options["data_path"]).resolve())
        calibration = data.get("recipe_calibration")
        if isinstance(calibration, dict):
            for key in ("initial_artifact", "scale_artifact"):
                value = calibration.get(key)
                if isinstance(value, str) and value.strip():
                    calibration[key] = str((path.parent / value).resolve())
        return cls(**data)

    def to_dict(self):
        result = asdict(self)
        options = result["recipe_calibration"]
        if "scale_artifact" in options:
            options["initial_artifact"] = options.pop("scale_artifact")
        return result
