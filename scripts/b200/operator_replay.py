"""Capture first-block boundaries and replay projections/norms on identical inputs.

Diagnostic only. Attention remains in the real model context; its captured Q/K/V
are retained to distinguish upstream drift from attention execution differences.
"""

from pathlib import Path

import torch


def tensors(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, (tuple, list)):
        return tuple(tensors(item) for item in value)
    if isinstance(value, dict):
        return {key: tensors(item) for key, item in value.items()}
    return value if isinstance(value, (str, int, float, bool, type(None))) else str(value)


class OperatorCapture:
    def __init__(self, model, role, layer_index=0):
        if role == "learner":
            layer = model.decoder.layers[layer_index]
            self.modules = {
                "qkv": layer.self_attention.linear_qkv,
                "q_norm": layer.self_attention.q_layernorm,
                "k_norm": layer.self_attention.k_layernorm,
                "attention": layer.self_attention.core_attention,
                "o_proj": layer.self_attention.linear_proj,
                "gate_up": layer.mlp.linear_fc1,
                "down_proj": layer.mlp.linear_fc2,
            }
        else:
            layer = model.model.layers[layer_index]
            self.modules = {
                "input_norm": layer.input_layernorm,
                "qkv": layer.self_attn.qkv_proj,
                "q_norm": layer.self_attn.q_norm,
                "k_norm": layer.self_attn.k_norm,
                "attention": layer.self_attn.attn,
                "o_proj": layer.self_attn.o_proj,
                "post_attention_norm": layer.post_attention_layernorm,
                "gate_up": layer.mlp.gate_up_proj,
                "down_proj": layer.mlp.down_proj,
            }
        self.rows, self.handles = {"_layer_index": layer_index}, []

    def start(self):
        for name, module in self.modules.items():

            def capture(module, args, kwargs, output, name=name):
                if name not in self.rows:
                    self.rows[name] = {
                        "args": tensors(args),
                        "kwargs": tensors(kwargs),
                        "output": tensors(output),
                    }

            self.handles.append(module.register_forward_hook(capture, with_kwargs=True))
        return self

    def finish(self, path):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        torch.save(self.rows, path)


def first_tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    return next(item for item in value if isinstance(item, torch.Tensor))


def canonical_qkv(value, config):
    """Megatron stores each KV group's Q heads, K and V together; vLLM concatenates Q,K,V."""
    heads, groups, dim = config.num_attention_heads, config.num_query_groups, config.kv_channels
    value = value.reshape(-1, groups, heads // groups + 2, dim)
    q = value[:, :, : heads // groups].reshape(value.shape[0], heads * dim)
    k = value[:, :, heads // groups].reshape(value.shape[0], groups * dim)
    v = value[:, :, heads // groups + 1].reshape(value.shape[0], groups * dim)
    return torch.cat((q, k, v), dim=-1)


def replay_projections(model, role, inputs_path, output_path):
    """Replay both backends on the learner's captured pre-operation inputs.

    No model weights or live inputs are mutated. Each operation runs separately;
    the output of one replay is never used as input to the next operation.
    """
    samples = torch.load(inputs_path, map_location="cpu", weights_only=True)
    capture = OperatorCapture(model, role, samples.get("_layer_index", 0))
    results = {}
    for name in ("qkv", "q_norm", "k_norm", "o_proj", "gate_up", "down_proj"):
        value = samples[name]["args"][0].to("cuda")
        if role == "rollout":
            value = value.reshape(-1, value.shape[-1])
            if name == "qkv":
                value = capture.modules["input_norm"](value)
            elif name == "gate_up":
                value = capture.modules["post_attention_norm"](value)
        with torch.no_grad():
            output = first_tensor(capture.modules[name](value))
        if role == "learner" and name == "qkv":
            output = canonical_qkv(output, model.config)
        results[name] = output.detach().cpu().reshape(-1, output.shape[-1]).clone()
    torch.save(results, Path(output_path))
