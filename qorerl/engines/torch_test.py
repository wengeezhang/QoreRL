"""CPU integration fixture. Real sampling/backprop, NOT Megatron or vLLM."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from qorerl.engines.base import validate_install, validate_unchanged_policy_advance
from qorerl.engines.single_rank_learner import SingleRankGRPOLearner, cpu_tree
from qorerl.recipes.state import RecipeState, down_proj_name, gate_up_proj_name
from qorerl.training.contracts import Trajectory, WeightSnapshot


def _emulated_mxfp8_operand(value):
    """Rowwise E4M3 rounding with a shared power-of-two scale for each group of 32."""
    with torch.no_grad():
        blocks = value.float().reshape(-1, 32)
        maximum = blocks.abs().amax(dim=-1, keepdim=True)
        exponent = (torch.floor(maximum.log2()) - 8).clamp(-127, 127)
        block_scales = torch.exp2(exponent)
        rounded = (blocks / block_scales).clamp(-448, 448).to(torch.float8_e4m3fn).float()
        rounded = (rounded * block_scales).reshape_as(value).to(value.dtype)
    # An explicit straight-through derivative exercises canonical optimizer updates.
    return rounded + (value - value.detach())


def _emulated_mxfp8_linear(x, weight):
    return F.linear(_emulated_mxfp8_operand(x), _emulated_mxfp8_operand(weight))


class TestProjection(nn.Module):
    """Known per-channel imbalance makes held-out selection measurable on the CPU fixture."""

    def __init__(self, index, *, full_mlp=False):
        super().__init__()
        self.full_mlp = full_mlp
        if full_mlp:
            self.gate_up_proj = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
        gain = torch.ones(32, dtype=torch.bfloat16)
        gain[index] = (65536, 2048, 1)[index]
        self.register_buffer("gain", gain, persistent=False)
        with torch.no_grad():
            self.down_proj.weight.div_(gain)
            if full_mlp:
                self.gate_up_proj.weight.div_(gain)

    def _run_proj(self, module, x, name, installation):
        if installation.calibrator is not None and name in installation.weights:
            installation.calibrator.capture(name, x)
        state = installation.state
        if installation.reference_mode or name not in state.targets:
            return module(x)
        return installation.linear(
            state.transform_input(x, name), state.transform_weight(module.weight, name)
        )

    def forward(self, x, index, installation):
        if self.full_mlp:
            x_fc1 = x.to(torch.bfloat16) * self.gain
            fc1_out = self._run_proj(self.gate_up_proj, x_fc1, gate_up_proj_name(index), installation)
            gate, up = fc1_out.chunk(2, dim=-1)
            x_down = (F.silu(gate.float()) * up.float()).to(torch.bfloat16) * self.gain
            return self._run_proj(self.down_proj, x_down, down_proj_name(index), installation)
        x = x.to(torch.bfloat16) * self.gain
        down_name = index if isinstance(index, str) else down_proj_name(index)
        return self._run_proj(self.down_proj, x, down_name, installation)


class TestLM(nn.Module):
    def __init__(self, recipe=None):
        super().__init__()
        self.embedding = nn.Embedding(14, 32)
        self.rnn = nn.GRU(32, 32, batch_first=True)
        self.head = nn.Linear(32, 14)
        self.installation = None
        self._prefix_cache = None
        if recipe is not None and recipe.uses_smoothquant:
            # Preserve the canonical HF names used by the production payload.
            self.model = nn.Module()
            self.model.layers = nn.ModuleList()
            state, weights = RecipeState(recipe), {}
            selected = recipe.select_layers(3)
            for index in range(3):
                layer = nn.Module()
                layer.mlp = TestProjection(index, full_mlp=recipe.uses_full_mlp)
                self.model.layers.append(layer)
                if index in selected:
                    for proj in recipe.projections_for_layer(index):
                        mod = layer.mlp.gate_up_proj if proj == "gate_up_proj" else layer.mlp.down_proj
                        weights[state.add_target(index, mod.weight, projection=proj)] = mod.weight
            self.installation = SimpleNamespace(
                state=state,
                weights=weights,
                calibrator=None,
                linear=_emulated_mxfp8_linear,
                reference_mode=False,
                observer=None,
            )

    def forward(self, ids):
        cache = self._prefix_cache
        if cache is not None and cache.get("mode") == "replay":
            start = cache["start_layer"]
            x = cache["state"].clone()
            if self.installation is not None:
                for index in range(start, len(self.model.layers)):
                    mlp_out = self.model.layers[index].mlp(x, index, self.installation)
                    x = x + mlp_out.float().tanh()
            return self.head(x)
        x = self.rnn(self.embedding(ids))[0]
        if self.installation is not None:
            store = cache["store"] if cache is not None and cache.get("mode") == "record" else None
            targets = cache["layers"] if store is not None else ()
            for index, layer in enumerate(self.model.layers):
                if store is not None and index in targets:
                    store[index] = x.detach().clone()
                x = x + layer.mlp(x, index, self.installation).float().tanh()
        return self.head(x)

    def execution_report(self):
        report = {"backend": "torch_test"}
        if self.installation is not None:
            state = self.installation.state
            report.update(
                identity=state.active_identity,
                smoothing_factor_digest=state.smoothing_factor_digest,
                targets=dict(state.targets),
                smoothquant_targets=sorted(name for name in state.targets if state.is_active(name)),
                fprop="cpu_emulated_rowwise_block32_e4m3_bf16_linear",
                backward="straight_through_fixture",
            )
            if state.spec.allow_layer_expansion:
                report["eligible_targets"] = sorted(state.targets)
        return report


class TestLearner(SingleRankGRPOLearner):
    def __init__(self, cfg):
        torch.set_num_threads(1)
        torch.manual_seed(cfg.seed)
        model = TestLM(cfg.recipe)
        self.recipe_installation = model.installation
        if self.recipe_installation is not None:
            self.recipe_state = self.recipe_installation.state
        self.setup_optimizer(cfg, model, 0, "cpu")

    def logits(self, input_ids):
        return self.model(input_ids)

    def export_weights(self):
        self._require_awake()
        tensors = cpu_tree(self.model.state_dict())
        state = None
        if self.recipe_installation is not None:
            if self.policy_version.recipe_id != self.recipe_state.active_identity:
                raise ValueError("Export policy does not match active SmoothQuant smoothing factors")
            self.recipe_state.validate_weights(tensors)
            state = self.recipe_state.to_dict()
        return WeightSnapshot(self.policy_version, self.cfg.model, tensors, state)

    def execution_report(self):
        return self.model.execution_report()


class TestRollout:
    def __init__(self, cfg):
        torch.set_num_threads(1)
        self.cfg, self.model, self.policy_version = cfg, TestLM(cfg.recipe).eval(), None
        self._sleep_state = None

    def sleep(self, level=2):
        if level not in (1, 2):
            raise ValueError("Rollout sleep level must be 1 or 2")
        if self._sleep_state is not None:
            if self._sleep_state["level"] == level:
                return
            raise RuntimeError("Rollout is already sleeping at a different level")
        if self.policy_version is None:
            raise RuntimeError("Cannot sleep rollout without an acknowledged policy")
        saved = self.policy_version
        self.policy_version = None
        self._sleep_state = {"level": level, "policy_version": saved}

    def install_weights(self, snapshot):
        current = (
            self._sleep_state["policy_version"]
            if self._sleep_state is not None
            else self.policy_version
        )
        validate_install(snapshot, current, self.cfg)
        installation = self.model.installation
        if installation is not None:
            installation.state.validate(snapshot.recipe_state)
            installation.state.validate_weights(snapshot.tensors)
        elif snapshot.recipe_state is not None:
            raise ValueError("CPU baseline cannot install a transformed recipe")
        self.policy_version = None
        self.model.load_state_dict(snapshot.tensors, strict=True)
        if installation is not None:
            installation.state.load(snapshot.recipe_state)
        self._sleep_state = None
        self.policy_version = snapshot.policy_version
        return self.policy_version

    def acknowledge_unchanged_policy(self, previous, target):
        current = (
            self._sleep_state["policy_version"]
            if self._sleep_state is not None
            else self.policy_version
        )
        validated = validate_unchanged_policy_advance(current, previous, target)
        if self._sleep_state is not None:
            if self._sleep_state["level"] != 1:
                raise RuntimeError("Cannot acknowledge unchanged policy after level-2 sleep")
            self._sleep_state = None
        self.policy_version = validated
        return self.policy_version

    def execution_report(self):
        return self.model.execution_report()

    @torch.no_grad()
    def generate(self, prompts, policy_version, seed):
        if self.policy_version != policy_version:
            raise ValueError("Rollout must acknowledge the exact requested policy first")
        result = []
        for prompt in prompts:
            for sample_id in range(self.cfg.group_size):
                rng = torch.Generator().manual_seed(seed + prompt.group_id * self.cfg.group_size + sample_id)
                tokens = list(prompt.token_ids)
                response, behavior_log_probs = [], []
                for _ in range(self.cfg.max_new_tokens):
                    probs = self.model(torch.tensor([tokens]))[0, -1].log_softmax(-1)
                    token = torch.multinomial(probs.exp(), 1, generator=rng).item()
                    response.append(token)
                    behavior_log_probs.append(probs[token].item())
                    tokens.append(token)
                    if token == 2:
                        break
                text = " ".join(str(t - 4) if t >= 4 else "?" for t in response if t != 2)
                result.append(
                    Trajectory(
                        prompt.group_id,
                        sample_id,
                        prompt.token_ids,
                        tuple(response),
                        tuple(behavior_log_probs),
                        text,
                        "stop" if response[-1] == 2 else "length",
                        policy_version,
                    )
                )
        return result

    @torch.no_grad()
    def generate_eval(self, prompts, policy_version, *, max_new_tokens=None):
        if self.policy_version != policy_version:
            raise ValueError("Rollout must acknowledge the exact requested policy first")
        limit = self.cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
        result = []
        for prompt in prompts:
            tokens = list(prompt.token_ids)
            response, behavior_log_probs = [], []
            for _ in range(limit):
                probs = self.model(torch.tensor([tokens]))[0, -1].log_softmax(-1)
                token = int(probs.argmax().item())
                response.append(token)
                behavior_log_probs.append(probs[token].item())
                tokens.append(token)
                if token == 2:
                    break
            text = " ".join(str(t - 4) if t >= 4 else "?" for t in response if t != 2)
            result.append(
                Trajectory(
                    prompt.group_id,
                    0,
                    prompt.token_ids,
                    tuple(response),
                    tuple(behavior_log_probs),
                    text,
                    "stop" if response[-1] == 2 else "length",
                    policy_version,
                )
            )
        return result

    def close(self):
        pass
