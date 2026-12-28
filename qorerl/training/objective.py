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


def apply_overlong_reward_shaping(
    rewards,
    trajectories,
    *,
    max_new_tokens: int,
    buffer_tokens: int = 0,
    penalty: float = 0.0,
):
    """Apply DAPO linear soft overlong punishment inside the trailing buffer window."""
    if type(buffer_tokens) is not int or buffer_tokens < 0:
        raise ValueError("buffer_tokens must be a nonnegative integer")
    if penalty < 0:
        raise ValueError("penalty must be nonnegative")
    if len(trajectories) != rewards.numel():
        raise ValueError("trajectories length must match rewards")
    if buffer_tokens == 0 or penalty == 0.0:
        return rewards, torch.zeros_like(rewards)
    threshold = max_new_tokens - buffer_tokens
    penalties = torch.tensor(
        [
            0.0
            if (resp_len := len(t.response_ids)) <= threshold
            else min(1.0, (resp_len - threshold) / buffer_tokens) * float(penalty)
            for t in trajectories
        ],
        dtype=rewards.dtype,
        device=rewards.device,
    )
    return rewards - penalties, penalties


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


def grpo_loss(
    logits,
    batch,
    clip_epsilon,
    *,
    clip_epsilon_high=None,
    loss_reduction="sequence_mean",
    chunk_tokens=512,
    tail_k=0,
):
    if loss_reduction not in ("sequence_mean", "token_mean"):
        raise ValueError("loss_reduction must be 'sequence_mean' or 'token_mean'")
    if logits.shape[:2] != batch.labels.shape:
        raise ValueError("Engine must return [batch, sequence, vocabulary] logits")
    mask = batch.response_mask
    # Normalize over the real vocabulary, not a Megatron padded vocabulary.
    log_probs = token_log_probs(logits, batch.labels, chunk_tokens=chunk_tokens)
    delta = torch.where(mask, log_probs - batch.behavior_log_probs, 0)
    ratio = delta.exp()
    if not torch.isfinite(log_probs[mask]).all() or not torch.isfinite(ratio[mask]).all():
        raise FloatingPointError("Non-finite response log probability/importance ratio")
    eps_high = clip_epsilon if clip_epsilon_high is None else clip_epsilon_high
    advantages = batch.advantages[:, None]
    raw = ratio * advantages
    clipped = ratio.clamp(1 - clip_epsilon, 1 + eps_high) * advantages
    terms = -torch.minimum(raw, clipped)
    lengths = mask.sum(-1)
    if (lengths == 0).any():
        raise ValueError("Empty response mask")
    masked_terms = torch.where(mask, terms, 0)
    if loss_reduction == "token_mean":
        loss = masked_terms.sum() / lengths.sum()
    else:
        loss = (masked_terms.sum(-1) / lengths).mean()
    delta_masked = delta.detach()[mask]
    clipped_mask = (raw > clipped) & mask
    metrics = {
        "loss": loss.detach().item(),
        "ratio_sum": ratio.detach()[mask].sum().item(),
        "abs_log_ratio_sum": delta_masked.abs().sum().item(),
        "abs_log_ratio_max": delta_masked.abs().max().item(),
        "log_ratio_min": delta_masked.min().item(),
        "log_ratio_max": delta_masked.max().item(),
        "clipped_tokens": clipped_mask.sum().item(),
        "tokens": lengths.sum().item(),
    }
    if tail_k > 0:
        coords = mask.nonzero(as_tuple=False)
        k = min(int(tail_k), int(delta_masked.numel()))
        _, pos_idx = torch.topk(delta_masked, k=k, largest=True)
        _, neg_idx = torch.topk(delta_masked, k=k, largest=False)

        def _pack_tail(idx_tensor):
            records = []
            for flat_i in idx_tensor.tolist():
                r_i, p_i = coords[flat_i].tolist()
                records.append(
                    {
                        "row": int(r_i),
                        "pos": int(p_i),
                        "token_id": int(batch.labels[r_i, p_i].item()),
                        "delta": float(delta[r_i, p_i].detach().item()),
                        "ratio": float(ratio[r_i, p_i].detach().item()),
                        "log_p_learner": float(log_probs[r_i, p_i].detach().item()),
                        "log_p_rollout": float(batch.behavior_log_probs[r_i, p_i].detach().item()),
                        "advantage": float(batch.advantages[r_i].detach().item()),
                        "clipped": bool(clipped_mask[r_i, p_i].item()),
                    }
                )
            return records

        metrics["tail_pos"] = _pack_tail(pos_idx)
        metrics["tail_neg"] = _pack_tail(neg_idx)
    return loss, metrics
