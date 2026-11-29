"""Compare vLLM FlashAttention kernels against captured learner attention.

Run in the rollout environment. Reuses identical post-RoPE Q/K/V; no model or
weights are loaded and no training state is changed. This is an operator probe,
not an end-to-end acceptance test.
"""

import argparse
import json
from pathlib import Path

import torch

from scripts.b200.summarize_operator_replay import compare_tensors


def main():
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--versions", nargs="+", type=int, choices=(2, 3, 4), default=[2, 3])
    args = parser.parse_args()
    rows = torch.load(args.capture, map_location="cpu", weights_only=True)
    inputs = rows["attention"]["args"][:3]
    if any(x.ndim != 4 or x.shape[1] != 1 for x in inputs):
        raise ValueError("Expected single-sequence learner Q/K/V in SBHD layout")
    q, k, v = (x.squeeze(1).cuda().contiguous() for x in inputs)
    expected = rows["o_proj"]["args"][0].squeeze(1).cuda()
    length = q.shape[0]
    if k.shape[0] != length or v.shape[0] != length:
        raise ValueError("This probe supports full causal self-attention only")
    cu = torch.tensor([0, length], device="cuda", dtype=torch.int32)
    result = {"capture": str(args.capture), "layer_index": rows.get("_layer_index", 0), "versions": {}}
    for version in args.versions:
        with torch.no_grad():
            actual = flash_attn_varlen_func(
                q,
                k,
                v,
                length,
                cu,
                length,
                cu,
                causal=True,
                softmax_scale=q.shape[-1] ** -0.5,
                fa_version=version,
            ).reshape(length, -1)
        result["versions"][str(version)] = compare_tensors(expected, actual)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
