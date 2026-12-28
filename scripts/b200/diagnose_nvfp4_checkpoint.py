"""Single-checkpoint, fixed-batch native NVFP4 forward + backward diagnostic tool.

Executes four low-cost pre-RL validation checks on one frozen checkpoint and a
locked trajectory batch (without mutating model weights or running multi-step RL):

1. Phase 0 (Determinism & Norm Alignment):
   Verifies BF16 self-replay determinism and isolates any fused-RMSNorm vs
   explicit F.rms_norm + F.linear delta before precision comparisons.
2. Phase 1 (4-Way Matched-Weight Precision Intervention — R-10):
   Evaluates BF16, fc1-only NVFP4, fc2-only NVFP4, and full-MLP NVFP4 under
   matched RMSNorm inputs (S = 1), verifying per-projection call counts and
   reporting K1, K2, K12, and signed interaction (K12 - K1 - K2).
3. Phase 2 (Activation / 16x16 Tile Anatomy & Sparse SmoothQuant Gate — R-02/04/05):
   Measures amax, P95, block-16 dominance occupancy, energy, and 16x16 weight-tile
   scale inflation / reconstruction relative-L2 / zero-rate separately for gate,
   up, and down rows; runs selective calibration (preserving 0.6 group consistency
   and untouched held-out gate) and cross-checks serialized S against evidence.
4. Phase 3 (Grad-Enabled Dgrad/Wgrad & 1-Step Update Fidelity — R-12):
   Outside CalibrationReplay's no_grad context, measures both local (dX, dW) under
   fixed upstream dY and full end-to-end canonical parameter gradients + 1-step
   optimizer delta-W (relative L2, cosine similarity, nonfinite count) vs BF16.

Supports `--backend megatron` (real Blackwell native TE 2.18 NVFP4) and
`--backend torch_test` (local CPU dry-run with emulated 2D-16x16 / 1D-1x16 E2M1).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
from contextlib import ExitStack
from pathlib import Path
from types import MethodType

import torch
from torch.nn import functional as F

from qorerl.engines.factory import make_learner_engine
from qorerl.recipes.calibration import (
    channel_activation_stat,
    channel_block_occupancy,
    channel_block_ratios,
    discover_bf16_fc1_layers,
)
from qorerl.recipes.smoothquant import apply_smoothquant_candidate
from qorerl.recipes.state import gate_up_proj_name, smooth_input, smooth_weight
from qorerl.training.config import TrainConfig
from qorerl.training.contracts import TrainingBatch, Trajectory

_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _emulate_nvfp4_quantize(tensor: torch.Tensor, *, tile_2d: bool) -> tuple[torch.Tensor, dict]:
    """Reference NVFP4 (FP32 per-tensor scale + E4M3 micro-block scale + E2M1 levels) simulator."""
    with torch.no_grad():
        x = tensor.detach().float()
        orig_shape = x.shape
        if tile_2d:
            rows, cols = orig_shape
            assert rows % 16 == 0 and cols % 16 == 0
            blocks = x.reshape(rows // 16, 16, cols // 16, 16).permute(0, 2, 1, 3).reshape(-1, 256)
        else:
            assert orig_shape[-1] % 16 == 0
            blocks = x.reshape(-1, 16)
        global_amax = blocks.abs().amax()
        if global_amax.item() == 0.0:
            return tensor.clone(), {"zero_fraction": 1.0, "relative_l2": 0.0, "mean_block_scale": 0.0}
        # Two-level NVFP4 scaling: global FP32 maps tensor max to 448 * 6, E4M3 encodes per-block max / 6
        global_encode = 448.0 * 6.0 / global_amax
        block_amax = blocks.abs().amax(dim=-1, keepdim=True)
        raw_e4m3 = (block_amax * (global_encode / 6.0)).clamp(0.0, 448.0)
        q_e4m3 = raw_e4m3.to(torch.float8_e4m3fn).float()
        eff_scale = (q_e4m3 / global_encode).clamp_min(1e-30)
        scaled = (blocks.abs() / eff_scale).clamp(0.0, 6.0)
        levels = torch.tensor(_E2M1_LEVELS, device=x.device, dtype=torch.float32)
        idx = (scaled.unsqueeze(-1) - levels).abs().argmin(dim=-1)
        q_mag = levels[idx]
        q_blocks = torch.copysign(q_mag, blocks) * torch.where(
            q_e4m3 > 0, eff_scale, torch.zeros_like(eff_scale)
        )
        zero_frac = float((q_mag == 0.0).float().mean().item())
        if tile_2d:
            rows, cols = orig_shape
            q_x = (
                q_blocks.reshape(rows // 16, cols // 16, 16, 16)
                .permute(0, 2, 1, 3)
                .reshape(orig_shape)
            )
        else:
            q_x = q_blocks.reshape(orig_shape)
        denom = torch.linalg.vector_norm(x.double()).item()
        rel_l2 = (
            torch.linalg.vector_norm((q_x - x).double()).item() / denom if denom > 0 else 0.0
        )
        dequant = q_x.to(tensor.dtype)
    return dequant + (tensor - tensor.detach()), {
        "zero_fraction": zero_frac,
        "relative_l2": float(rel_l2),
        "mean_block_scale": float(eff_scale.mean().item()),
    }


class _EmulatedNVFP4Autograd(torch.autograd.Function):
    """CPU dry-run autograd kernel quantizing Fprop, Dgrad, and Wgrad with 2D/1D block-16 E2M1."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        qx, _ = _emulate_nvfp4_quantize(x.reshape(-1, x.shape[-1]), tile_2d=False)
        qx = qx.reshape_as(x)
        qw, _ = _emulate_nvfp4_quantize(weight, tile_2d=True)
        ctx.save_for_backward(x, weight)
        return F.linear(qx, qw)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        g2d = grad_out.reshape(-1, grad_out.shape[-1])
        qg, _ = _emulate_nvfp4_quantize(g2d, tile_2d=False)
        qw_t, _ = _emulate_nvfp4_quantize(weight, tile_2d=True)
        qx, _ = _emulate_nvfp4_quantize(x.reshape(-1, x.shape[-1]), tile_2d=False)
        grad_x = (qg @ qw_t).reshape_as(x)
        grad_w = qg.T @ qx
        return grad_x, grad_w


def emulated_nvfp4_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _EmulatedNVFP4Autograd.apply(x, weight)


def _tensor_kl(cand_logits: torch.Tensor, ref_logits: torch.Tensor, mask: torch.Tensor) -> float:
    ref_flat = ref_logits[mask].double()
    cand_flat = cand_logits[mask].double()
    ref_logp = torch.log_softmax(ref_flat, dim=-1)
    cand_logp = torch.log_softmax(cand_flat, dim=-1)
    return float((ref_logp.exp() * (ref_logp - cand_logp)).sum(dim=-1).mean().clamp_min(0.0).item())


def _relative_l2_and_cosine(cand: torch.Tensor, ref: torch.Tensor) -> dict:
    c = cand.detach().double().reshape(-1)
    r = ref.detach().double().reshape(-1)
    finite = bool(torch.isfinite(c).all().item() and torch.isfinite(r).all().item())
    if not finite:
        return {"finite": False, "relative_l2": None, "cosine": None}
    r_norm = torch.linalg.vector_norm(r).item()
    c_norm = torch.linalg.vector_norm(c).item()
    diff_norm = torch.linalg.vector_norm(c - r).item()
    rel_l2 = diff_norm / r_norm if r_norm > 0 else (0.0 if diff_norm == 0 else None)
    cosine = float(torch.dot(c, r).item() / (c_norm * r_norm)) if (c_norm > 0 and r_norm > 0) else 1.0
    return {"finite": True, "relative_l2": float(rel_l2), "cosine": cosine}


def _relative_l2_and_cosine_stream(
    cand_iter,
    ref_list: list[torch.Tensor],
    *,
    compute_device: torch.device,
) -> dict:
    """Stream parameter-by-parameter FP64 inner products without materializing 65 GiB flat vectors."""
    r_sq = 0.0
    c_sq = 0.0
    diff_sq = 0.0
    dot_cr = 0.0
    with torch.no_grad():
        for cand_t, ref_t in zip(cand_iter, ref_list, strict=True):
            c = cand_t.detach().to(device=compute_device, dtype=torch.float64).reshape(-1)
            r = ref_t.detach().to(device=compute_device, dtype=torch.float64).reshape(-1)
            if not bool(torch.isfinite(c).all().item() and torch.isfinite(r).all().item()):
                return {"finite": False, "relative_l2": None, "cosine": None}
            r_sq += float(torch.dot(r, r).item())
            c_sq += float(torch.dot(c, c).item())
            diff = c - r
            diff_sq += float(torch.dot(diff, diff).item())
            dot_cr += float(torch.dot(c, r).item())
    r_norm = math.sqrt(max(r_sq, 0.0))
    c_norm = math.sqrt(max(c_sq, 0.0))
    diff_norm = math.sqrt(max(diff_sq, 0.0))
    rel_l2 = diff_norm / r_norm if r_norm > 0 else (0.0 if diff_norm == 0 else None)
    cosine = float(dot_cr / (c_norm * r_norm)) if (c_norm > 0 and r_norm > 0) else 1.0
    return {"finite": True, "relative_l2": float(rel_l2), "cosine": cosine}


@contextlib.contextmanager
def _projection_intervention(
    learner,
    active_projections: set[str],
    *,
    capture_dict: dict | None = None,
    bf16_bypass_targets: set[str] | None = None,
):
    """Route only `active_projections` (minus `bf16_bypass_targets`) through low-precision linear."""
    inst = learner.recipe_installation
    orig_linear = inst.linear
    call_counts = {"low_precision": {}, "bf16_bypass": {}}

    if hasattr(inst, "layernorms"):
        # MegatronRecipeInstallation: hook inst.forward so F.rms_norm is identical across all arms
        orig_inst_forward = inst.forward

        def hooked_megatron_forward(self_inst, module, x, name):
            proj = "gate_up_proj" if name.endswith(".mlp.gate_up_proj.weight") else "down_proj"
            x_norm = self_inst._post_norm_input(module, x, name)
            if capture_dict is not None and name not in capture_dict:
                capture_dict[name] = x_norm.detach().reshape(-1, x_norm.shape[-1]).cpu()
            bypass = bf16_bypass_targets is not None and name in bf16_bypass_targets
            if proj in active_projections and not bypass:
                call_counts["low_precision"][name] = call_counts["low_precision"].get(name, 0) + 1
                tx = self_inst.state.transform_input(x_norm, name)
                tw = self_inst.state.transform_weight(module.weight, name)
                out = orig_linear(tx, tw)
            else:
                call_counts["bf16_bypass"][name] = call_counts["bf16_bypass"].get(name, 0) + 1
                out = F.linear(x_norm, module.weight)
            return out, None

        inst.forward = MethodType(hooked_megatron_forward, inst)
        try:
            yield call_counts
        finally:
            inst.forward = orig_inst_forward
    else:
        # CPU TestLM fixture: hook layer.mlp._run_proj per layer
        layers = list(learner.model.model.layers)
        orig_runs = [layer.mlp._run_proj for layer in layers]

        def make_hook():
            def hooked_run_proj(self_mlp, module, x, name, installation):
                proj = "gate_up_proj" if name.endswith(".mlp.gate_up_proj.weight") else "down_proj"
                if capture_dict is not None and name not in capture_dict:
                    capture_dict[name] = x.detach().reshape(-1, x.shape[-1]).cpu()
                bypass = bf16_bypass_targets is not None and name in bf16_bypass_targets
                if proj in active_projections and not bypass and name in installation.state.targets:
                    call_counts["low_precision"][name] = call_counts["low_precision"].get(name, 0) + 1
                    tx = installation.state.transform_input(x, name)
                    tw = installation.state.transform_weight(module.weight, name)
                    return orig_linear(tx, tw)
                call_counts["bf16_bypass"][name] = call_counts["bf16_bypass"].get(name, 0) + 1
                return F.linear(x, module.weight)

            return hooked_run_proj

        for layer in layers:
            layer.mlp._run_proj = MethodType(make_hook(), layer.mlp)
        try:
            yield call_counts
        finally:
            for layer, orig_fn in zip(layers, orig_runs):
                layer.mlp._run_proj = orig_fn


def _load_or_make_trajectories(
    learner, trajectories_jsonl: str | None, max_groups: int, vocab_cap: int = 14
) -> list[Trajectory]:
    """Load real Long-CoT trajectories from trajectories.jsonl or build deterministic CPU fixture rows."""
    pv = learner.policy_version
    if trajectories_jsonl:
        rows = []
        with Path(trajectories_jsonl).open(encoding="utf-8") as handle:
            for line in handle:
                step_obj = json.loads(line)
                for item in step_obj.get("trajectories", ()):
                    p_ids = tuple(int(t) for t in item["prompt_ids"])
                    r_ids = tuple(int(t) for t in item["response_ids"])
                    if not r_ids:
                        continue
                    rows.append(
                        Trajectory(
                            group_id=int(item["group_id"]),
                            sample_id=int(item["sample_id"]),
                            prompt_ids=p_ids,
                            response_ids=r_ids,
                            behavior_log_probs=tuple(-0.5 for _ in r_ids),
                            text=str(item.get("text", "")),
                            finish_reason=str(item.get("finish_reason", "stop")),
                            policy_version=pv,
                        )
                    )
                if len({r.group_id for r in rows}) >= max_groups:
                    break
        keep_gids = sorted({r.group_id for r in rows})[:max_groups]
        keep_set = set(keep_gids)
        return [r for r in rows if r.group_id in keep_set]

    # Deterministic 8-group synthetic trajectories for local CPU dry-run
    out = []
    for g in range(max_groups):
        for s in range(2):
            p_ids = (1, 3 + (g % (vocab_cap - 4)), 4 + ((g + s) % (vocab_cap - 5)))
            r_ids = tuple(3 + ((g + s + k) % (vocab_cap - 4)) for k in range(20)) + (2,)
            out.append(
                Trajectory(
                    group_id=g,
                    sample_id=s,
                    prompt_ids=p_ids,
                    response_ids=r_ids,
                    behavior_log_probs=tuple(-0.5 for _ in r_ids),
                    text="synthetic",
                    finish_reason="stop",
                    policy_version=pv,
                )
            )
    return out


def _build_padded_tensor_batch(
    trajectories: list[Trajectory],
    pad_id: int,
    device,
    max_seqs: int = 2,
    max_seq_tokens: int = 4096,
):
    chosen = trajectories[:max_seqs]
    seqs = [(list(t.prompt_ids) + list(t.response_ids))[:max_seq_tokens] for t in chosen]
    p_lens = [min(len(t.prompt_ids), max_seq_tokens - 1) for t in chosen]
    width = max(len(s) for s in seqs)
    # Pad sequence length to multiple of 32 for Megatron TE native alignment
    width = ((width + 31) // 32) * 32
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long, device=device)
    loss_mask = torch.zeros((len(seqs), width), dtype=torch.bool, device=device)
    logit_mask = torch.zeros((len(seqs), width), dtype=torch.bool, device=device)
    for row_idx, (seq, plen) in enumerate(zip(seqs, p_lens)):
        ids[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        # Response prediction positions are [plen - 1, len(seq) - 2] predicting seq[plen : len(seq)]
        start = max(plen - 1, 0)
        end = max(len(seq) - 1, start + 1)
        loss_mask[row_idx, start:end] = True
        logit_mask[row_idx, : len(seq)] = True
    return ids, logit_mask, loss_mask


def _analyze_weight_tiles_16x16(
    weight_cpu: torch.Tensor, s_vec: torch.Tensor | None, *, is_fc1: bool
) -> dict:
    """Measure 16x16 NVFP4 tile reconstruction relative-L2, zero-rate, and block scale separately."""
    w_base = weight_cpu.detach().to(torch.bfloat16)
    w_eval = w_base if s_vec is None else smooth_weight(w_base, s_vec)
    segments = (
        {"gate": w_eval[: w_eval.shape[0] // 2], "up": w_eval[w_eval.shape[0] // 2 :]}
        if is_fc1 and w_eval.shape[0] >= 32 and (w_eval.shape[0] // 2) % 16 == 0
        else {"full": w_eval}
    )
    report = {}
    for seg_name, seg_w in segments.items():
        _, stats = _emulate_nvfp4_quantize(seg_w, tile_2d=True)
        report[seg_name] = stats
    return report


def run_diagnostic(args) -> dict:
    torch.manual_seed(args.seed)
    is_cpu = args.backend == "torch_test"
    block_sz = 32 if is_cpu else 16
    recipe_opts = (
        {"allow_layer_expansion": True}
        if is_cpu
        else {
            "precision": "nvfp4",
            "allow_layer_expansion": True,
            **(
                {"stochastic_rounding": False}
                if getattr(args, "disable_stochastic_rounding", False)
                else {}
            ),
        }
    )
    cfg_kwargs = {}
    if not is_cpu:
        cfg_kwargs["recompute_granularity"] = "full"
        cfg_kwargs["loss_chunk_tokens"] = 512
    cfg = TrainConfig(
        learner_backend=args.backend,
        rollout_backend="torch_test" if is_cpu else "vllm",
        model="cpu-fixture" if is_cpu else args.model,
        model_revision="main" if is_cpu else args.model_revision,
        task_id="arithmetic",
        seed=args.seed,
        steps=1,
        prompts_per_step=args.prompt_groups,
        group_size=args.group_size,
        learning_rate=1e-5,
        **cfg_kwargs,
        recipe_id="smoothquant-mlp-v1",
        recipe_options=recipe_opts,
        recipe_calibration={
            "evaluation_scope": "model_logits",
            "logits_metric": "kl",
            "sampling_strategy": "balanced",
            "position_sampling": "strided",
            "candidate_strategy": "selective",
            "factor_mode": "both",
            "alpha": 0.5,
            "alpha_candidates": [0.25, 0.5],
            "activation_quantile": args.activation_quantile,
            "sparse_channel_ratio": args.sparse_channel_ratio,
            "min_channel_occupancy": args.min_channel_occupancy,
            "quant_block_size": None,
            "include_all_fitted": False,
            "include_fc1_fitted": True,
            "max_singleton_layers": args.max_singleton_layers,
            "two_stage_refine_top_layers": args.two_stage_refine_top_layers,
            "min_factor_log2_drift": 0.25,
            "min_select_group_improve_fraction": 0.6,
            "min_relative_improvement": 0.01,
            "max_rows": args.max_rows,
            "max_rows_per_group": args.max_rows_per_group,
            "max_seq_len": args.max_seq_tokens,
        },
    )
    learner = make_learner_engine(cfg)
    if is_cpu:
        # Install realistic 2D-16x16 / 1D-1x16 NVFP4 emulator on the CPU fixture
        learner.recipe_installation.linear = emulated_nvfp4_linear

    trajs = _load_or_make_trajectories(
        learner, args.trajectories_jsonl, max_groups=args.prompt_groups
    )
    batch = TrainingBatch(
        trajectories=list(trajs),
        rewards=torch.ones(len(trajs), dtype=torch.float32),
        advantages=torch.zeros(len(trajs), dtype=torch.float32),
        policy_version=learner.policy_version,
    )
    ids, logit_mask, loss_mask = _build_padded_tensor_batch(
        trajs,
        learner.pad_id,
        learner.device,
        max_seqs=min(len(trajs), args.eval_sequences),
        max_seq_tokens=args.max_seq_tokens,
    )

    # Save exact canonical BF16 parameters, FP32 master parameters, and optimizer state
    saved_params = [p.detach().cpu().clone() for p in learner.parameters]
    saved_masters = [m.detach().cpu().clone() for m in learner.master_parameters]
    saved_opt_state = copy.deepcopy(learner.optimizer.state_dict())
    was_training = learner.model.training
    learner.model.eval()

    try:
        print("[Diag] Starting Phase 0: BF16 self-replay determinism & norm alignment...", flush=True)
        # ---------------- Phase 0: BF16 Self-Replay Determinism & Norm Alignment ----------------
        captured_activations: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            with _projection_intervention(learner, set(), capture_dict=captured_activations) as c_bf16_1:
                bf16_logits_1 = learner.logits(ids).detach()
            with _projection_intervention(learner, set()):
                bf16_logits_2 = learner.logits(ids).detach()
            learner.recipe_installation.reference_mode = True
            try:
                native_ref_logits = learner.logits(ids).detach()
            finally:
                learner.recipe_installation.reference_mode = False

        phase0 = {
            "self_replay_kl": _tensor_kl(bf16_logits_2, bf16_logits_1, logit_mask),
            "self_replay_l2": _relative_l2_and_cosine(
                bf16_logits_2[logit_mask], bf16_logits_1[logit_mask]
            )["relative_l2"],
            "fused_ref_vs_explicit_rmsnorm_kl": _tensor_kl(
                native_ref_logits, bf16_logits_1, logit_mask
            ),
            "bf16_bypass_calls": sum(c_bf16_1["bf16_bypass"].values()),
            "low_precision_calls": sum(c_bf16_1["low_precision"].values()),
        }

        del bf16_logits_2, native_ref_logits
        if not is_cpu:
            torch.cuda.empty_cache()

        print("[Diag] Starting Phase 1: 4-way matched-weight NVFP4 interventions...", flush=True)
        # ---------------- Phase 1: Matched-Weight Precision Intervention + Recipe #2 Shield ----------------
        shield_threshold = float(getattr(args, "shield_outlier_threshold", 25.0))
        shield_fc1_layers, shield_diagnostics = discover_bf16_fc1_layers(
            captured_activations,
            shield_outlier_threshold=shield_threshold,
            activation_quantile=args.activation_quantile,
            sparse_channel_ratio=args.sparse_channel_ratio,
            min_channel_occupancy=args.min_channel_occupancy,
            precision="mxfp8" if is_cpu else "nvfp4",
            quant_block_size=block_sz,
            max_rows=args.max_rows,
        )
        shield_target_names = {gate_up_proj_name(idx) for idx in shield_fc1_layers}
        arms_spec = {
            "fc1_only_nvfp4": ({"gate_up_proj"}, None),
            "fc2_only_nvfp4": ({"down_proj"}, None),
            "full_mlp_nvfp4": ({"gate_up_proj", "down_proj"}, None),
            "recipe2_bf16_fc1_shield_nvfp4": ({"gate_up_proj", "down_proj"}, shield_target_names),
        }
        phase1_arms = {}
        with torch.no_grad():
            for arm_name, (active_set, bypass_set) in arms_spec.items():
                with _projection_intervention(
                    learner, active_set, bf16_bypass_targets=bypass_set
                ) as call_log:
                    arm_logits = learner.logits(ids).detach()
                kl_val = _tensor_kl(arm_logits, bf16_logits_1, logit_mask)
                l2_cos = _relative_l2_and_cosine(arm_logits[logit_mask], bf16_logits_1[logit_mask])
                del arm_logits
                phase1_arms[arm_name] = {
                    "kl_vs_bf16": kl_val,
                    "relative_l2_vs_bf16": l2_cos["relative_l2"],
                    "low_precision_target_count": len(call_log["low_precision"]),
                    "low_precision_total_calls": sum(call_log["low_precision"].values()),
                    "bf16_bypass_target_count": len(call_log["bf16_bypass"]),
                }
        del bf16_logits_1
        if not is_cpu:
            torch.cuda.empty_cache()
        k1 = phase1_arms["fc1_only_nvfp4"]["kl_vs_bf16"]
        k2 = phase1_arms["fc2_only_nvfp4"]["kl_vs_bf16"]
        k12 = phase1_arms["full_mlp_nvfp4"]["kl_vs_bf16"]
        k_r2 = phase1_arms["recipe2_bf16_fc1_shield_nvfp4"]["kl_vs_bf16"]
        phase1 = {
            "arms": phase1_arms,
            "k1_fc1_only": k1,
            "k2_fc2_only": k2,
            "k12_full_mlp": k12,
            "interaction_k12_minus_k1_minus_k2": float(k12 - k1 - k2),
            "bf16_fc1_shield_layers": shield_fc1_layers,
            "bf16_fc1_shield_threshold": shield_threshold,
            "k_recipe2_bf16_fc1_shield": k_r2,
            "recipe2_kl_reduction_vs_full_mlp": float((k12 - k_r2) / k12) if k12 > 0 else 0.0,
        }

        print("[Diag] Starting Phase 2: GPU activation/16x16 tile anatomy & SmoothQuant...", flush=True)
        # ---------------- Phase 2: Activation / 16x16 Tile Anatomy & Sparse SQ Gate ----------------
        anatomy_by_family: dict[str, list[dict]] = {"gate_up_proj": [], "down_proj": []}
        for t_name in sorted(captured_activations):
            act = captured_activations[t_name].to(learner.device)
            rows_n = int(act.shape[0])
            fam = "gate_up_proj" if t_name.endswith(".mlp.gate_up_proj.weight") else "down_proj"
            amax_v = channel_activation_stat(act, None)
            p95_blk_ratio = channel_block_ratios(act, block_sz, args.activation_quantile)
            occ_v = channel_block_occupancy(act, block_sz, args.sparse_channel_ratio)
            rms_energy = float(act.double().square().mean().sqrt().item())
            persistent_mask = (p95_blk_ratio >= args.sparse_channel_ratio) & (
                occ_v >= args.min_channel_occupancy
            )
            eligible_ratios = p95_blk_ratio[occ_v >= args.min_channel_occupancy]
            max_eligible_ratio = (
                float(eligible_ratios.max().item()) if eligible_ratios.numel() > 0 else 0.0
            )
            del act
            anatomy_by_family[fam].append(
                {
                    "target": t_name,
                    "rows_captured": rows_n,
                    "global_amax_over_mean": float((amax_v.max() / amax_v.mean().clamp_min(1e-12)).item()),
                    "max_p95_block16_ratio": max_eligible_ratio,
                    "max_block16_occupancy": float(occ_v.max().item()),
                    "persistent_outlier_channels": int(persistent_mask.sum().item()),
                    "rms_energy": rms_energy,
                }
            )

        prep = learner.prepare_candidate(batch, force_refresh=True)
        comp = prep.comparison or {}
        ev_by_target = {r["target"]: r for r in prep.evidence}

        # Independently recompute drift & non-identity count from serialized S vs installed S (R-04 check)
        payload_audit = {}
        eval_factors: dict[str, torch.Tensor] = {}
        if prep.candidate is not None:
            for t_name, raw_vec in prep.candidate["scales"].items():
                s_cand = torch.tensor(raw_vec, dtype=torch.float32)
                s_cur = learner.recipe_state.smoothing_factors.get(t_name, torch.ones_like(s_cand))
                recomp_drift = float(torch.log2(s_cand.double() / s_cur.double()).abs().max().item())
                recomp_non_id = int((s_cand != 1.0).sum().item())
                ev_row = ev_by_target.get(t_name, {})
                payload_audit[t_name] = {
                    "recomputed_log2_drift": recomp_drift,
                    "evidence_log2_drift": ev_row.get("max_factor_log2_drift"),
                    "recomputed_non_identity_channels": recomp_non_id,
                    "evidence_non_identity_channels": ev_row.get("non_identity_channels"),
                    "matches_evidence": (
                        math.isclose(
                            recomp_drift,
                            float(ev_row.get("max_factor_log2_drift", -1.0)),
                            rel_tol=1e-5,
                            abs_tol=1e-6,
                        )
                        and recomp_non_id == ev_row.get("non_identity_channels")
                    ),
                }
                eval_factors[t_name] = s_cand
        else:
            # Fit real sparse factors (continuous@0.25) on captured fc1 activations as shadow probe
            from qorerl.recipes.smoothquant import _fit_smoothing_factor

            for item in anatomy_by_family["gate_up_proj"]:
                if item["persistent_outlier_channels"] <= 0:
                    continue
                t_name = item["target"]
                act = captured_activations[t_name].to(learner.device)
                w_t = learner.recipe_installation.weights[t_name].detach()
                p95_v = channel_activation_stat(act, args.activation_quantile)
                x_ratio_v = channel_block_ratios(act, block_sz, args.activation_quantile)
                occ_v = channel_block_occupancy(act, block_sz, args.sparse_channel_ratio)
                s_shadow = _fit_smoothing_factor(
                    p95_v,
                    w_t,
                    torch.ones(act.shape[1], dtype=torch.float32),
                    0.25,
                    power_of_two=False,
                    sparse_channel_ratio=args.sparse_channel_ratio,
                    quant_block_size=block_sz,
                    occupancy=occ_v,
                    min_channel_occupancy=args.min_channel_occupancy,
                    weight_2d_tiles=(not is_cpu),
                    x_ratios=x_ratio_v,
                    is_fused_gate_up=True,
                )
                del act
                if not (s_shadow == 1.0).all().item():
                    eval_factors[t_name] = s_shadow

        tile_comparison = {}
        for t_name, s_vec in list(eval_factors.items())[:8]:
            w_dev = learner.recipe_installation.weights[t_name].detach()
            is_fc1 = t_name.endswith(".mlp.gate_up_proj.weight")
            tile_comparison[t_name] = {
                "s_identity": _analyze_weight_tiles_16x16(w_dev, None, is_fc1=is_fc1),
                "s_evaluated": _analyze_weight_tiles_16x16(
                    w_dev, s_vec.to(w_dev.device), is_fc1=is_fc1
                ),
            }
        if not is_cpu:
            torch.cuda.empty_cache()

        phase2 = {
            "calibration_status": comp.get("status"),
            "calibration_reason": comp.get("reason"),
            "selected_candidate": comp.get("selected_candidate"),
            "select_current_kl": comp.get("select_current_kl"),
            "select_candidate_kl": comp.get("select_candidate_kl"),
            "heldout_current_kl": comp.get("current_kl"),
            "heldout_candidate_kl": comp.get("candidate_kl"),
            "heldout_kl_relative_improvement": comp.get("kl_relative_improvement"),
            "candidate_count": len(comp.get("candidates", ())),
            "candidates": comp.get("candidates", ()),
            "coverage": comp.get("coverage"),
            "payload_evidence_audit": payload_audit,
            "evaluation_factors_source": (
                "proposed_candidate" if prep.candidate is not None else "fitted_fc1_shadow_probe"
            ),
            "evaluation_factors_target_count": len(eval_factors),
            "anatomy_per_target": anatomy_by_family,
            "anatomy_summary": {
                fam: {
                    "target_count": len(items),
                    "targets_with_persistent_channels": sum(
                        1 for it in items if it["persistent_outlier_channels"] > 0
                    ),
                    "total_persistent_channels": sum(it["persistent_outlier_channels"] for it in items),
                    "max_p95_block16_ratio": max(
                        (it["max_p95_block16_ratio"] for it in items), default=0.0
                    ),
                }
                for fam, items in anatomy_by_family.items()
            },
            "tile_16x16_reconstruction": tile_comparison,
            "recipe2_bf16_fc1_discovery": {
                "selected_layers": shield_fc1_layers,
                "threshold": shield_threshold,
                "per_layer": shield_diagnostics,
            },
        }

        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(
                    {
                        "schema": 1,
                        "backend": args.backend,
                        "model": cfg.model,
                        "seed": args.seed,
                        "phase0_determinism": phase0,
                        "phase1_precision_interventions": phase1,
                        "phase2_anatomy_and_smoothquant": phase2,
                        "phase3_backward_and_update_fidelity": None,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

        print("[Diag] Starting Phase 3: Grad-enabled Dgrad/Wgrad & 1-step delta-W...", flush=True)
        # ---------------- Phase 3: Grad-Enabled Dgrad/Wgrad & 1-Step Update Fidelity (R-12) ----------------
        def _restore_exact_learner_state():
            with torch.no_grad():
                for p_live, p_saved in zip(learner.parameters, saved_params, strict=True):
                    p_live.data.copy_(p_saved)
                    p_live.grad = None
                for m_live, m_saved in zip(learner.master_parameters, saved_masters, strict=True):
                    m_live.data.copy_(m_saved)
                    m_live.grad = None
            learner.optimizer.load_state_dict(copy.deepcopy(saved_opt_state))
            learner.optimizer.zero_grad(set_to_none=True)
            if not is_cpu:
                torch.cuda.empty_cache()

        def _chunked_masked_ce(logits_t: torch.Tensor, target_ids: torch.Tensor, mask_t: torch.Tensor):
            valid_logits = logits_t[mask_t]
            valid_targets = target_ids[mask_t]
            total_toks = valid_logits.shape[0]
            chunk = 512
            parts = []
            for start in range(0, total_toks, chunk):
                end = min(start + chunk, total_toks)
                parts.append(
                    F.cross_entropy(
                        valid_logits[start:end].float(), valid_targets[start:end], reduction="sum"
                    )
                )
            return torch.stack(parts).sum() / max(total_toks, 1)

        stream_dev = torch.device("cpu") if is_cpu else learner.device

        def _run_grad_and_one_step(
            active_projs: set[str],
            s_override: dict[str, torch.Tensor] | None,
            *,
            ref_tensors: dict | None = None,
            bf16_bypass_targets: set[str] | None = None,
        ):
            _restore_exact_learner_state()
            base_factors = {
                k: torch.ones_like(v) for k, v in learner.recipe_state.smoothing_factors.items()
            }
            learner.recipe_state.install_smoothing_factors(base_factors)
            if s_override:
                apply_smoothquant_candidate(learner.recipe_state, s_override)

            use_recompute_train = (
                not is_cpu and getattr(learner.cfg, "recompute_granularity", None) is not None
            )
            if use_recompute_train:
                learner.model.train()
            try:
                with ExitStack() as grad_hooks:
                    for param, master in zip(learner.parameters, learner.master_parameters, strict=True):

                        def _acc_hook(p, target=master):
                            if p.grad is not None:
                                g32 = p.grad.detach().to(dtype=torch.float32, copy=True)
                                if target.grad is None:
                                    target.grad = g32
                                else:
                                    target.grad.add_(g32)
                                p.grad = None

                        grad_hooks.callback(param.register_post_accumulate_grad_hook(_acc_hook).remove)

                    with torch.enable_grad():
                        with _projection_intervention(
                            learner, active_projs, bf16_bypass_targets=bf16_bypass_targets
                        ) as call_log:
                            logits = learner.logits(ids)
                            targets = torch.roll(ids, shifts=-1, dims=1)
                            loss = _chunked_masked_ce(logits, targets, loss_mask)
                            loss.backward()
            finally:
                if use_recompute_train:
                    learner.model.eval()

            loss_val = float(loss.detach().cpu().item())
            del logits, targets, loss
            if not is_cpu:
                torch.cuda.empty_cache()

            if ref_tensors is None:
                ref_grads = [
                    (
                        m.grad.detach().cpu().float()
                        if m.grad is not None
                        else torch.zeros_like(m, device="cpu", dtype=torch.float32)
                    )
                    for m in learner.master_parameters
                ]
                learner.optimizer.step()
                with torch.no_grad():
                    for param, master in zip(learner.parameters, learner.master_parameters, strict=True):
                        param.copy_(master)
                ref_deltas = [
                    (m.detach().cpu().float() - m_saved.float())
                    for m, m_saved in zip(learner.master_parameters, saved_masters, strict=True)
                ]
                return {
                    "loss": loss_val,
                    "ref_grads": ref_grads,
                    "ref_deltas": ref_deltas,
                    "low_precision_calls": sum(call_log["low_precision"].values()),
                }

            grad_metrics = _relative_l2_and_cosine_stream(
                (
                    m.grad if m.grad is not None else torch.zeros_like(m, dtype=torch.float32)
                    for m in learner.master_parameters
                ),
                ref_tensors["ref_grads"],
                compute_device=stream_dev,
            )
            learner.optimizer.step()
            with torch.no_grad():
                for param, master in zip(learner.parameters, learner.master_parameters, strict=True):
                    param.copy_(master)
            delta_metrics = _relative_l2_and_cosine_stream(
                (
                    m.detach() - m_saved.to(device=m.device, dtype=m.dtype)
                    for m, m_saved in zip(learner.master_parameters, saved_masters, strict=True)
                ),
                ref_tensors["ref_deltas"],
                compute_device=stream_dev,
            )
            return {
                "loss": loss_val,
                "canonical_grad": grad_metrics,
                "one_step_delta_w": delta_metrics,
                "low_precision_calls": sum(call_log["low_precision"].values()),
            }

        ref_step = _run_grad_and_one_step(set(), None, ref_tensors=None)
        nvfp4_s1_step = _run_grad_and_one_step({"gate_up_proj", "down_proj"}, None, ref_tensors=ref_step)
        nvfp4_bf16_shield_step = _run_grad_and_one_step(
            {"gate_up_proj", "down_proj"},
            None,
            ref_tensors=ref_step,
            bf16_bypass_targets=shield_target_names,
        )
        nvfp4_sq_step = (
            _run_grad_and_one_step({"gate_up_proj", "down_proj"}, eval_factors, ref_tensors=ref_step)
            if eval_factors
            else None
        )
        del ref_step["ref_grads"], ref_step["ref_deltas"]

        # Local single-projection (dX, dW) check under fixed upstream dY
        local_bwd = {}
        if eval_factors:
            probe_target, probe_s = next(iter(eval_factors.items()))
            w_orig = learner.recipe_installation.weights[probe_target].detach()
            x_orig = captured_activations[probe_target][:32].to(w_orig.device, dtype=torch.bfloat16)
            torch.manual_seed(args.seed + 99)
            dy = torch.randn((x_orig.shape[0], w_orig.shape[0]), device=w_orig.device, dtype=torch.bfloat16)

            def _local_grads(use_quant: bool, s_vec: torch.Tensor | None):
                x_leaf = x_orig.clone().requires_grad_(True)
                w_leaf = w_orig.clone().requires_grad_(True)
                with torch.enable_grad():
                    tx = x_leaf if s_vec is None else smooth_input(x_leaf, s_vec.to(x_leaf.device))
                    tw = w_leaf if s_vec is None else smooth_weight(w_leaf, s_vec.to(w_leaf.device))
                    y = learner.recipe_installation.linear(tx, tw) if use_quant else F.linear(tx, tw)
                    y.backward(dy)
                return x_leaf.grad.detach().cpu(), w_leaf.grad.detach().cpu()

            dx_bf16, dw_bf16 = _local_grads(False, None)
            dx_s1, dw_s1 = _local_grads(True, None)
            dx_sq, dw_sq = _local_grads(True, probe_s)
            local_bwd = {
                "target": probe_target,
                "nvfp4_s1_vs_bf16": {
                    "dX": _relative_l2_and_cosine(dx_s1, dx_bf16),
                    "dW": _relative_l2_and_cosine(dw_s1, dw_bf16),
                },
                "nvfp4_sq_vs_bf16": {
                    "dX": _relative_l2_and_cosine(dx_sq, dx_bf16),
                    "dW": _relative_l2_and_cosine(dw_sq, dw_bf16),
                },
            }

        phase3 = {
            "bf16_loss": ref_step["loss"],
            "backward_stochastic_rounding": bool(
                not is_cpu and learner.recipe_state.spec.uses_backward_stochastic_rounding
            ),
            "nvfp4_s1_vs_bf16": {
                "loss": nvfp4_s1_step["loss"],
                "low_precision_calls": nvfp4_s1_step["low_precision_calls"],
                "canonical_grad": nvfp4_s1_step["canonical_grad"],
                "one_step_delta_w": nvfp4_s1_step["one_step_delta_w"],
            },
            "nvfp4_bf16_shield_vs_bf16": {
                "bf16_fc1_layers": shield_fc1_layers,
                "loss": nvfp4_bf16_shield_step["loss"],
                "low_precision_calls": nvfp4_bf16_shield_step["low_precision_calls"],
                "canonical_grad": nvfp4_bf16_shield_step["canonical_grad"],
                "one_step_delta_w": nvfp4_bf16_shield_step["one_step_delta_w"],
            },
            "nvfp4_sq_vs_bf16": (
                {
                    "loss": nvfp4_sq_step["loss"],
                    "low_precision_calls": nvfp4_sq_step["low_precision_calls"],
                    "canonical_grad": nvfp4_sq_step["canonical_grad"],
                    "one_step_delta_w": nvfp4_sq_step["one_step_delta_w"],
                }
                if nvfp4_sq_step is not None
                else None
            ),
            "local_projection_backward": local_bwd,
        }

        report = {
            "schema": 1,
            "backend": args.backend,
            "model": cfg.model,
            "seed": args.seed,
            "phase0_determinism": phase0,
            "phase1_precision_interventions": phase1,
            "phase2_anatomy_and_smoothquant": phase2,
            "phase3_backward_and_update_fidelity": phase3,
        }
        if args.output:
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        # Unconditionally restore canonical BF16 weights, FP32 masters, identity S=1, and optimizer
        with torch.no_grad():
            for p_live, p_saved in zip(learner.parameters, saved_params, strict=True):
                p_live.data.copy_(p_saved)
                p_live.grad = None
            for m_live, m_saved in zip(learner.master_parameters, saved_masters, strict=True):
                m_live.data.copy_(m_saved)
                m_live.grad = None
        learner.optimizer.load_state_dict(saved_opt_state)
        learner.optimizer.zero_grad(set_to_none=True)
        learner.recipe_state.install_smoothing_factors(
            {k: torch.ones_like(v) for k, v in learner.recipe_state.smoothing_factors.items()}
        )
        learner.model.train(was_training)
        if hasattr(learner, "close"):
            learner.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("megatron", "torch_test"), default="megatron")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--model-revision", default="b968826d9c46dd6066d109eabc6255188de91218")
    p.add_argument("--trajectories-jsonl", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt-groups", type=int, default=8)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--eval-sequences", type=int, default=2)
    p.add_argument("--max-seq-tokens", type=int, default=7168)
    p.add_argument("--max-rows", type=int, default=1024)
    p.add_argument("--max-rows-per-group", type=int, default=128)
    p.add_argument("--activation-quantile", type=float, default=0.95)
    p.add_argument("--sparse-channel-ratio", type=float, default=4.0)
    p.add_argument("--min-channel-occupancy", type=float, default=0.5)
    p.add_argument("--max-singleton-layers", type=int, default=12)
    p.add_argument("--two-stage-refine-top-layers", type=int, default=4)
    p.add_argument(
        "--shield-outlier-threshold",
        type=float,
        default=25.0,
        help="Intra-microblock P95 outlier threshold for Recipe #2 BF16 fc1 shielding discovery.",
    )
    p.add_argument(
        "--disable-stochastic-rounding",
        action="store_true",
        help="Disable NVFP4 backward gradient stochastic rounding for Phase-3 ablation.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    report = run_diagnostic(args)
    p1 = report["phase1_precision_interventions"]
    p2 = report["phase2_anatomy_and_smoothquant"]
    p3 = report["phase3_backward_and_update_fidelity"]
    print(
        json.dumps(
            {
                "backend": report["backend"],
                "self_replay_kl": report["phase0_determinism"]["self_replay_kl"],
                "k1_fc1_only": p1["k1_fc1_only"],
                "k2_fc2_only": p1["k2_fc2_only"],
                "k12_full_mlp": p1["k12_full_mlp"],
                "interaction_k12_minus_k1_minus_k2": p1["interaction_k12_minus_k1_minus_k2"],
                "bf16_fc1_shield_layers": p1["bf16_fc1_shield_layers"],
                "k_recipe2_bf16_fc1_shield": p1["k_recipe2_bf16_fc1_shield"],
                "recipe2_kl_reduction_vs_full_mlp": p1["recipe2_kl_reduction_vs_full_mlp"],
                "calibration_status": p2["calibration_status"],
                "selected_candidate": p2["selected_candidate"],
                "heldout_kl_gain": p2["heldout_kl_relative_improvement"],
                "nvfp4_s1_grad_cosine": p3["nvfp4_s1_vs_bf16"]["canonical_grad"]["cosine"],
                "nvfp4_bf16_shield_grad_cosine": p3["nvfp4_bf16_shield_vs_bf16"]["canonical_grad"]["cosine"],
                "nvfp4_sq_grad_cosine": (
                    p3["nvfp4_sq_vs_bf16"]["canonical_grad"]["cosine"]
                    if p3["nvfp4_sq_vs_bf16"] is not None
                    else None
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
