"""GRPO: group-standardized advantages and response-sequence-mean PPO surrogate.

Uses saved rollout log probabilities as the behavior denominator. beta=0 (no
reference KL). Sampling is fixed to temperature=1, top_p=1, no top_k filtering.
"""

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def compute_group_advantages(rewards, group_size):
    """Standardize contiguous complete groups using population std and epsilon 1e-6."""
    if type(group_size) is not int or group_size < 2:
        raise ValueError("GRPO group_size must be an integer >= 2")
    if rewards.ndim != 1 or not rewards.numel() or rewards.numel() % group_size:
        raise ValueError("Rewards must be a nonempty vector of complete groups")
    if not rewards.is_floating_point() or not torch.isfinite(rewards).all():
        raise ValueError("Rewards must be finite floating-point values")
    grouped = rewards.reshape(-1, group_size)
    return (
        (grouped - grouped.mean(-1, keepdim=True)) / (grouped.std(-1, unbiased=False, keepdim=True) + 1e-6)
    ).flatten()


def _chunk_log_probs(logits_slice, labels_slice):
    return -F.cross_entropy(logits_slice.float(), labels_slice, reduction="none")


def token_log_probs(logits, labels, *, chunk_tokens=512):
    """Compute per-position selected-token log-probs without materializing [B*S, V] in FP32."""
    if type(chunk_tokens) is not int or chunk_tokens < 0:
        raise ValueError("chunk_tokens must be a nonnegative integer")
    batch_size, seq_len, vocab_size = logits.shape
    flat_logits = logits.reshape(-1, vocab_size)
    flat_labels = labels.reshape(-1)
    total = flat_labels.numel()
    if chunk_tokens == 0 or total <= chunk_tokens:
        return _chunk_log_probs(flat_logits, flat_labels).reshape(batch_size, seq_len)
    use_ckpt = logits.requires_grad and torch.is_grad_enabled()
    parts = []
    for start in range(0, total, chunk_tokens):
        logit_chunk = flat_logits[start : start + chunk_tokens]
        label_chunk = flat_labels[start : start + chunk_tokens]
        if use_ckpt:
            parts.append(checkpoint(_chunk_log_probs, logit_chunk, label_chunk, use_reentrant=False))
        else:
            parts.append(_chunk_log_probs(logit_chunk, label_chunk))
    return torch.cat(parts, dim=0).reshape(batch_size, seq_len)


def grpo_loss(logits, batch, clip_epsilon, *, chunk_tokens=512):
    if logits.shape[:2] != batch.labels.shape:
        raise ValueError("Engine must return [batch, sequence, vocabulary] logits")
    mask = batch.response_mask
    # Normalize over the real vocabulary, not a Megatron padded vocabulary.
    log_probs = token_log_probs(logits, batch.labels, chunk_tokens=chunk_tokens)
    delta = torch.where(mask, log_probs - batch.behavior_log_probs, 0)
    ratio = delta.exp()
    if not torch.isfinite(log_probs[mask]).all() or not torch.isfinite(ratio[mask]).all():
        raise FloatingPointError("Non-finite response log probability/importance ratio")
    advantages = batch.advantages[:, None]
    raw = ratio * advantages
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon) * advantages
    terms = -torch.minimum(raw, clipped)
    lengths = mask.sum(-1)
    if (lengths == 0).any():
        raise ValueError("Empty response mask")
    loss = (torch.where(mask, terms, 0).sum(-1) / lengths).mean()
    metrics = {
        "loss": loss.detach().item(),
        "ratio_sum": ratio.detach()[mask].sum().item(),
        "abs_log_ratio_sum": delta.detach()[mask].abs().sum().item(),
        "abs_log_ratio_max": delta.detach()[mask].abs().max().item(),
        "clipped_tokens": ((raw > clipped) & mask).sum().item(),
        "tokens": lengths.sum().item(),
    }
    return loss, metrics
