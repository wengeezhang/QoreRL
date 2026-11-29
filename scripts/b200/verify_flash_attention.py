"""GPU smoke check: force TE FlashAttention, then verify finite BF16 forward/backward."""

import os

# Select before importing Transformer Engine; do not accept a silent fallback.
os.environ.update(
    NVTE_FLASH_ATTN="1", NVTE_FUSED_ATTN="0", NVTE_UNFUSED_ATTN="0", NVTE_DEBUG="1", NVTE_DEBUG_LEVEL="2"
)

import json

import torch
from transformer_engine.pytorch import DotProductAttention

torch.manual_seed(7)
attention = DotProductAttention(16, 128, num_gqa_groups=8, qkv_format="bshd", attention_dropout=0.0).cuda()
q = torch.randn(1, 64, 16, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(1, 64, 8, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
v = torch.randn_like(k, requires_grad=True)
y = attention(q, k, v)
y.float().square().mean().backward()
torch.cuda.synchronize()
result = {
    "output_finite": bool(torch.isfinite(y).all()),
    "gradients_finite": [bool(torch.isfinite(t.grad).all()) for t in (q, k, v)],
    "shape": list(y.shape),
    "dtype": str(y.dtype),
}
assert result["output_finite"] and all(result["gradients_finite"])
print(json.dumps(result))
