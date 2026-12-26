"""SmoothQuant fitting from full-model BF16 activations and joint/selective logits selection."""

import math
import re
from copy import deepcopy
from dataclasses import replace

import torch

from qorerl.recipes.calibration import (
    CandidatePreparation,
    NonfiniteLogits,
    activation_windows,
    channel_activation_stat,
    channel_block_occupancy,
    channel_block_ratios,
    resolve_quant_block_size,
)
from qorerl.recipes.smoothquant import (
    _fit_smoothing_factor,
    apply_smoothquant_candidate,
    make_smoothing_artifact,
    prepare_smoothquant_candidate,
)
from qorerl.recipes.state import smoothing_factor_digest

_LAYER_RE = re.compile(r"model\.layers\.(\d+)\.mlp\.(down_proj|gate_up_proj)\.weight$")


def _layer_index(name):
    match = _LAYER_RE.fullmatch(name)
    return int(match[1]) if match else -1


def _singleton_base_label(name, uses_full_mlp):
    match = _LAYER_RE.fullmatch(name)
    if match is None:
        return f"only_L{_layer_index(name)}"
    idx, proj = int(match[1]), match[2]
    if not uses_full_mlp:
        return f"only_L{idx}"
    tag = "fc1" if proj == "gate_up_proj" else "down"
    return f"only_L{idx}_{tag}"


def _min_layer_index(targets):
    indices = [_layer_index(t) for t in targets]
    valid = [idx for idx in indices if idx >= 0]
    return min(valid) if valid and len(valid) == len(indices) else None


def _candidate_label(base, mode, configured_mode, *, alpha=None, multi_alpha=False):
    label = base if configured_mode != "both" else f"{base}:{mode}"
    if multi_alpha and alpha is not None:
        sep = "@" if configured_mode == "both" else ":"
        return f"{label}{sep}a{alpha:g}"
    return label


def _live_outlier_scores(live_samples, config, *, fit_indices=None, precision=None):
    """Compute per-target channel outlier scores (strictly intra-block + occupancy when sparse)."""
    scores = {}
    if not live_samples:
        return scores
    sparse_ratio = getattr(config, "sparse_channel_ratio", None)
    min_occ = getattr(config, "min_channel_occupancy", None)
    block_size = resolve_quant_block_size(config, precision) if sparse_ratio is not None else None
    for name, x in live_samples.items():
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[1] == 0:
            continue
        rows = x[: config.max_rows].detach()
        fit = rows[fit_indices] if fit_indices is not None else rows[: len(rows) // 2]
        if not len(fit) or not torch.isfinite(fit).all().item():
            continue
        maxima = channel_activation_stat(fit, getattr(config, "activation_quantile", None))
        peak = maxima.max().item()
        if peak > 0:
            if sparse_ratio is not None:
                x_ratio = channel_block_ratios(
                    fit, block_size, getattr(config, "activation_quantile", None)
                )
                if min_occ is not None:
                    occ = channel_block_occupancy(fit, block_size, sparse_ratio)
                    eligible = (maxima > 0) & (occ >= float(min_occ))
                    score = float(x_ratio[eligible].max().item()) if eligible.any().item() else 0.0
                else:
                    score = float(x_ratio.max().item())
            else:
                score = peak / maxima.mean().item()
            if math.isfinite(score):
                scores[name] = float(score)
    return scores


def _is_eligible_for_refinement(
    name, mode_factors, current_factors, min_factor_log2_drift=0.0
) -> bool:
    """Determine whether a Stage-1 winner is eligible for Stage-2 evaluation at another spec."""
    factor = mode_factors.get(name)
    if factor is None:
        return False
    min_drift = float(min_factor_log2_drift or 0.0)
    if min_drift <= 0.0:
        return True
    cur = current_factors.get(name)
    if cur is None:
        cur = torch.ones_like(factor)
    drift = torch.log2(factor.double() / cur.double()).abs().max().item()
    return bool(math.isfinite(drift) and drift >= min_drift)


def _select_singleton_targets(
    ordered,
    mode_factors,
    mode_ev,
    current_factors,
    max_singleton_layers,
    *,
    live_outliers=None,
    min_factor_log2_drift=0.0,
):
    """Prune low-drift layers and cap singletons with an elastic 1/4 floor per projection family."""
    min_drift = float(min_factor_log2_drift or 0.0)
    if max_singleton_layers is None and min_drift <= 0.0:
        return list(ordered)
    ev_by_target = {row["target"]: row for row in mode_ev}
    scored = []
    for name in ordered:
        factor = mode_factors[name]
        cur = current_factors.get(name)
        if cur is None:
            cur = torch.ones_like(factor)
        drift = torch.log2(factor.double() / cur.double()).abs().max().item()
        if min_drift > 0.0 and drift < min_drift:
            continue
        outlier = ev_by_target.get(name, {}).get("outlier_score")
        outlier_val = float(outlier) if outlier is not None and math.isfinite(outlier) else 1.0
        if live_outliers is not None and name in live_outliers:
            live_val = live_outliers[name]
            if math.isfinite(live_val):
                outlier_val = min(outlier_val, float(live_val))
        scored.append((outlier_val * drift, _layer_index(name), name))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    if max_singleton_layers is not None and len(scored) > max_singleton_layers:
        fc1_items = [it for it in scored if it[2].endswith(".mlp.gate_up_proj.weight")]
        down_items = [it for it in scored if it[2].endswith(".mlp.down_proj.weight")]
        if fc1_items and down_items and max_singleton_layers >= 2:
            floor = max(1, max_singleton_layers // 4)
            picked = []
            picked_names = set()
            for bucket in (fc1_items[:floor], down_items[:floor], scored):
                for it in bucket:
                    if len(picked) >= max_singleton_layers:
                        break
                    if it[2] not in picked_names:
                        picked.append(it)
                        picked_names.add(it[2])
            scored = picked
        else:
            scored = scored[:max_singleton_layers]
    elif max_singleton_layers is not None:
        scored = scored[:max_singleton_layers]
    chosen = {name for _, _, name in scored}
    return [name for name in ordered if name in chosen]


def _resolve_two_stage_specs(modes, alphas, config, *, uses_full_mlp: bool):
    """Resolve Stage-1 primary specs; fc1 uses continuous min(alpha) to avoid power-of-two dead zones."""
    primary_mode = "power_of_two" if "power_of_two" in modes else modes[0]
    down_primary_alpha = config.alpha if config.alpha in alphas else alphas[0]
    fc1_primary_mode = "continuous" if (uses_full_mlp and "continuous" in modes) else primary_mode
    fc1_primary_alpha = min(alphas) if (uses_full_mlp and len(alphas) > 1) else down_primary_alpha
    primary_spec = (primary_mode, down_primary_alpha)
    fc1_primary_spec = (fc1_primary_mode, fc1_primary_alpha)
    return primary_spec, fc1_primary_spec


def _build_two_stage_pool(
    mode_fits,
    smoothing_factors,
    config,
    *,
    fc1_primary_spec,
    primary_spec,
    live_outliers=None,
):
    """Build the mixed Stage-1 singleton pool, isolating any per-target invalid fits."""
    combined_factors = {}
    combined_ev_by_target = {}
    for spec_key, is_fc1_spec in ((fc1_primary_spec, True), (primary_spec, False)):
        s_factors, s_ev = mode_fits.get(spec_key, ({}, []))
        invalid_targets = {r["target"] for r in s_ev if r["status"] == "invalid_candidate"}
        for n, f in s_factors.items():
            if n not in invalid_targets and n.endswith(".mlp.gate_up_proj.weight") == is_fc1_spec:
                combined_factors[n] = f
        for r in s_ev:
            t = r["target"]
            if t not in invalid_targets and t.endswith(".mlp.gate_up_proj.weight") == is_fc1_spec:
                combined_ev_by_target[t] = r
    if not combined_factors:
        return []
    combined_ordered = sorted(combined_factors, key=lambda n: (_layer_index(n), n))
    return _select_singleton_targets(
        combined_ordered,
        combined_factors,
        list(combined_ev_by_target.values()),
        smoothing_factors,
        config.max_singleton_layers,
        live_outliers=live_outliers,
        min_factor_log2_drift=config.min_factor_log2_drift,
    )


def _update_frozen_probe_baseline(replay, frozen_result, *, accepted=False):
    """Persist the latest post-window frozen-probe KL on the replay probe plan for drift triggering."""
    plan = getattr(replay, "frozen_probe", None)
    if not isinstance(plan, dict) or not isinstance(frozen_result, dict):
        return
    if accepted and frozen_result.get("candidate_kl") is not None:
        val = frozen_result["candidate_kl"]
    else:
        val = frozen_result.get("current_kl")
    if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
        plan["last_kl"] = float(val)


def _fit_joint_factors(
    samples,
    weights,
    current_factors,
    config,
    *,
    fit_indices=None,
    eval_indices=None,
    power_of_two=False,
    alpha=None,
    precision=None,
):
    """Fit all selected layers; no local-error filter can qualify a joint proposal."""
    cand_projs = getattr(config, "candidate_projections", None)
    if cand_projs is not None:
        allowed_suffixes = tuple(f".mlp.{p}.weight" for p in cand_projs)
        samples = {k: v for k, v in samples.items() if k.endswith(allowed_suffixes)}
        weights = {k: v for k, v in weights.items() if k.endswith(allowed_suffixes)}
        current_factors = {k: v for k, v in current_factors.items() if k.endswith(allowed_suffixes)}
        if not samples:
            return {}, []
    factors, evidence = {}, []
    fit_alpha = config.alpha if alpha is None else alpha
    sparse_ratio = getattr(config, "sparse_channel_ratio", None)
    min_occ = getattr(config, "min_channel_occupancy", None)
    block_size = resolve_quant_block_size(config, precision) if sparse_ratio is not None else 16
    weight_2d_tiles = precision != "mxfp8"
    window_kwargs = (
        {"fit_indices": fit_indices, "eval_indices": eval_indices} if fit_indices is not None else {}
    )
    for name, maxima, _, event in activation_windows(
        samples,
        config,
        explicit_targets=current_factors,
        precision=precision,
        **window_kwargs,
    ):
        event["alpha"] = fit_alpha
        event["action"] = "refresh" if name in current_factors else "activate"
        evidence.append(event)
        if event["status"] != "discovered":
            continue
        weight = weights[name].detach()
        if (
            weight.dtype != torch.bfloat16
            or weight.ndim != 2
            or weight.shape[1] != maxima.numel()
            or weight.device != maxima.device
            or not torch.isfinite(weight).all().item()
        ):
            raise ValueError(f"Expected matching finite canonical BF16 weights for {name}")
        current_factor = current_factors.get(name, torch.ones(weight.shape[1], dtype=torch.float32))
        occ_vec = None
        x_ratio_vec = None
        if sparse_ratio is not None:
            raw_rows = samples[name][: config.max_rows].detach()
            fit_slice = (
                raw_rows[fit_indices]
                if fit_indices is not None
                else raw_rows[: len(raw_rows) // 2]
            )
            x_ratio_vec = channel_block_ratios(
                fit_slice, block_size, getattr(config, "activation_quantile", None)
            )
            if min_occ is not None:
                occ_vec = channel_block_occupancy(fit_slice, block_size, sparse_ratio)
        fit_out = _fit_smoothing_factor(
            maxima,
            weight,
            current_factor,
            fit_alpha,
            power_of_two=power_of_two,
            sparse_channel_ratio=sparse_ratio,
            quant_block_size=block_size,
            occupancy=occ_vec,
            min_channel_occupancy=min_occ,
            weight_2d_tiles=weight_2d_tiles,
            is_fused_gate_up=name.endswith(".mlp.gate_up_proj.weight"),
            return_diagnostics=(sparse_ratio is not None),
            x_ratios=x_ratio_vec,
        )
        if sparse_ratio is not None:
            factor, fit_diag = fit_out
            event.update(fit_diag)
        else:
            factor = fit_out
        if not torch.isfinite(factor).all().item() or not (factor > 0).all().item():
            event.update(status="invalid_candidate", reason="smoothing_factor_outside_positive_fp32_range")
        elif torch.equal(factor, current_factor):
            event.update(status="unchanged", reason="unchanged_smoothing_factor")
        else:
            factors[name] = factor
            event["status"] = "fitted"
    return factors, evidence


def _logits_relative_l2(logits, reference, reference_norm):
    if logits.shape != reference.shape:
        raise ValueError("Full-model logits must share token positions and vocabulary shape")
    value = (torch.linalg.vector_norm(logits.double() - reference.double()) / reference_norm).item()
    if not math.isfinite(value):
        raise NonfiniteLogits("Nonfinite full-model relative L2")
    return value


def _logits_kl(logits, reference):
    if logits.shape != reference.shape:
        raise ValueError("Full-model logits must share token positions and vocabulary shape")
    ref_logp = torch.log_softmax(reference.double(), dim=-1)
    cand_logp = torch.log_softmax(logits.double(), dim=-1)
    kl = (ref_logp.exp() * (ref_logp - cand_logp)).sum(dim=-1).mean().clamp_min(0.0).item()
    if not math.isfinite(kl):
        raise NonfiniteLogits("Nonfinite full-model KL divergence")
    return kl


def _per_group_select_scores(logits, reference, group_ids, *, use_kl):
    """Compute per-prompt-group mean KL or relative L2 on select rows (0 extra forwards)."""
    if not group_ids or len(group_ids) != logits.shape[0]:
        return {}
    buckets = {}
    for idx, gid in enumerate(group_ids):
        buckets.setdefault(gid, []).append(idx)
    if len(buckets) < 2:
        return {}
    scores = {}
    if use_kl:
        ref_logp = torch.log_softmax(reference.double(), dim=-1)
        cand_logp = torch.log_softmax(logits.double(), dim=-1)
        per_row = (ref_logp.exp() * (ref_logp - cand_logp)).sum(dim=-1).clamp_min(0.0)
        for gid, idxs in buckets.items():
            val = per_row[idxs].mean().item()
            if not math.isfinite(val):
                raise NonfiniteLogits("Nonfinite per-group select KL divergence")
            scores[gid] = val
    else:
        diff = logits.double() - reference.double()
        ref_d = reference.double()
        for gid, idxs in buckets.items():
            ref_norm = torch.linalg.vector_norm(ref_d[idxs]).item()
            if not math.isfinite(ref_norm) or ref_norm == 0:
                continue
            val = (torch.linalg.vector_norm(diff[idxs]) / ref_norm).item()
            if not math.isfinite(val):
                raise NonfiniteLogits("Nonfinite per-group select relative L2")
            scores[gid] = val
    return scores


def _group_improve_fraction(cand_scores, base_scores):
    shared = [gid for gid in base_scores if gid in cand_scores]
    if not shared:
        return None
    improved = sum(1 for gid in shared if cand_scores[gid] < base_scores[gid])
    return improved / len(shared)


def _has_native_selective_replay(replay):
    cls_fn = getattr(type(replay), "run_splits", None)
    inst_fn = getattr(replay, "run_splits", None)
    return (
        hasattr(replay, "run_selective")
        and cls_fn is not None
        and getattr(inst_fn, "__func__", None) is cls_fn
    )


def _run_replay(
    replay,
    *,
    reference=False,
    state=None,
    collect_inputs=False,
    need_select=True,
    need_heldout=True,
    record_prefix_layers=(),
    start_layer=None,
):
    if _has_native_selective_replay(replay):
        return replay.run_selective(
            reference=reference,
            state=state,
            collect_inputs=collect_inputs,
            need_select=need_select,
            need_heldout=need_heldout,
            record_prefix_layers=record_prefix_layers,
            start_layer=start_layer,
        )
    if hasattr(replay, "run_splits"):
        return replay.run_splits(reference=reference, state=state, collect_inputs=collect_inputs)
    inputs, heldout = replay.run(reference=reference, state=state, collect_inputs=collect_inputs)
    return inputs, torch.empty(0, 0), heldout


def _evaluate_local_shadow(
    config,
    state,
    installation,
    replay,
    live_samples,
    *,
    use_select,
    ref_select,
    select_norm,
    reference,
    reference_norm,
    current_select_l2,
    current_select_kl,
    current_heldout_l2,
    current_heldout_kl,
):
    fit_idx = getattr(replay, "fit_indices", None)
    eval_idx = (
        (replay.select_indices if use_select else replay.heldout_indices) if fit_idx is not None else None
    )
    local_cfg = replace(
        config,
        evaluation_scope="local",
        logits_metric="kl",
        candidate_strategy="all",
        factor_mode="power_of_two" if config.factor_mode == "power_of_two" else "continuous",
        compare_local=False,
        alpha_candidates=None,
        first_refresh_optimizer_steps=None,
        frozen_probe_max_rows=0,
        include_all_fitted=True,
        include_fc1_fitted=False,
        min_select_group_improve_fraction=0.0,
        min_factor_log2_drift=0.0,
        two_stage_refine_top_layers=None,
        drift_trigger_kl_ratio=None,
        drift_trigger_metric_ratio=None,
        max_singleton_layers=None,
        evaluate_all_heldout=False,
        max_logits_relative_l2=None,
        max_logits_kl=None,
    )
    local_factors, raw_local_layers = prepare_smoothquant_candidate(
        {name: installation.weights[name] for name in live_samples},
        live_samples,
        state.smoothing_factors,
        local_cfg,
        fprop=installation.linear,
        allow_layer_expansion=state.spec.allow_layer_expansion,
        fit_indices=fit_idx,
        eval_indices=eval_idx,
        precision=getattr(state.spec, "precision", None),
    )
    local_layers = []
    for row in raw_local_layers:
        cur_l2, cand_l2 = row.get("current_relative_l2"), row.get("candidate_relative_l2")
        item = {
            "target": row["target"],
            "layer": _layer_index(row["target"]),
            "status": row["status"],
            "reason": row.get("reason"),
            "action": row.get("action"),
            "selection": row.get("selection"),
            "outlier_score": row.get("outlier_score"),
            "threshold": row.get("threshold"),
            "alpha": row.get("alpha"),
            "fit_rows": row.get("fit_rows"),
            "heldout_rows": row.get("heldout_rows"),
            "current_relative_l2": cur_l2,
            "candidate_relative_l2": cand_l2,
            "direct_low_precision_relative_l2": row.get("direct_low_precision_relative_l2"),
            "relative_improvement": (
                (cur_l2 - cand_l2) / cur_l2 if cur_l2 and cand_l2 is not None else None
            ),
        }
        local_layers.append(item)
    shadow = {
        "activation_source": "live_recipe",
        "status": "no_gain",
        "targets": sorted(local_factors),
        "select_relative_l2": current_select_l2,
        "select_kl": current_select_kl,
        "heldout_relative_l2": current_heldout_l2,
        "heldout_kl": current_heldout_kl,
        "relative_improvement": 0.0 if current_heldout_l2 > 0 else None,
        "kl_relative_improvement": 0.0 if current_heldout_kl > 0 else None,
        "layers": local_layers,
    }
    if not local_factors:
        return shadow

    provisional = deepcopy(state)
    apply_smoothquant_candidate(provisional, local_factors)
    try:
        _, local_select, local_heldout = _run_replay(
            replay,
            state=provisional,
            need_select=use_select,
            need_heldout=True,
            start_layer=_min_layer_index(local_factors),
        )
        heldout_l2 = _logits_relative_l2(local_heldout, reference, reference_norm)
        heldout_kl = _logits_kl(local_heldout, reference)
        select_l2 = (
            _logits_relative_l2(local_select, ref_select, select_norm) if use_select else None
        )
        select_kl = _logits_kl(local_select, ref_select) if use_select else None
    except NonfiniteLogits:
        shadow.update(
            status="invalid_candidate",
            select_relative_l2=None,
            select_kl=None,
            heldout_relative_l2=None,
            heldout_kl=None,
            relative_improvement=None,
            kl_relative_improvement=None,
        )
        return shadow

    shadow.update(
        status="proposed",
        select_relative_l2=select_l2,
        select_kl=select_kl,
        heldout_relative_l2=heldout_l2,
        heldout_kl=heldout_kl,
        relative_improvement=(
            (current_heldout_l2 - heldout_l2) / current_heldout_l2 if current_heldout_l2 > 0 else None
        ),
        kl_relative_improvement=(
            (current_heldout_kl - heldout_kl) / current_heldout_kl if current_heldout_kl > 0 else None
        ),
    )
    return shadow


def _evaluate_frozen_probe(state, replay, selected_factors=None):
    """Diagnostic-only fixed-input probe to isolate RL weight drift from rollout input shift."""
    probe = getattr(replay, "frozen_probe", None)
    if not probe or not probe.get("plan") or not hasattr(replay, "run_frozen_probe"):
        return None
    result = {
        "rows": int(probe["rows"]),
        "sequences": int(probe["sequences"]),
        "digest": str(probe["digest"]),
        "status": "evaluated",
        "uncalibrated_relative_l2": None,
        "uncalibrated_kl": None,
        "current_relative_l2": None,
        "current_kl": None,
        "paired_kl_delta": None,
        "paired_kl_ratio": None,
        "candidate_relative_l2": None,
        "candidate_kl": None,
        "kl_relative_improvement": None,
    }
    try:
        ref_logits = replay.run_frozen_probe(reference=True)
        if ref_logits.numel() == 0:
            result["status"] = "insufficient_rows"
            return result
        ref_norm = torch.linalg.vector_norm(ref_logits.double()).item()
        if not math.isfinite(ref_norm) or ref_norm == 0:
            result["status"] = "insufficient_signal"
            return result
        cur_logits = replay.run_frozen_probe(state=None)
        cur_l2 = _logits_relative_l2(cur_logits, ref_logits, ref_norm)
        cur_kl = _logits_kl(cur_logits, ref_logits)
        del cur_logits
        result["current_relative_l2"] = cur_l2
        result["current_kl"] = cur_kl

        has_non_unit = any(
            not torch.equal(factor, torch.ones_like(factor))
            for factor in state.smoothing_factors.values()
        )
        if has_non_unit:
            uncal_state = deepcopy(state)
            uncal_state.install_smoothing_factors(
                {name: torch.ones_like(factor) for name, factor in state.smoothing_factors.items()}
            )
            uncal_logits = replay.run_frozen_probe(state=uncal_state)
            result["uncalibrated_relative_l2"] = _logits_relative_l2(uncal_logits, ref_logits, ref_norm)
            result["uncalibrated_kl"] = _logits_kl(uncal_logits, ref_logits)
            del uncal_logits
        else:
            result["uncalibrated_relative_l2"] = cur_l2
            result["uncalibrated_kl"] = cur_kl
        uncal_kl = result["uncalibrated_kl"]
        result["paired_kl_delta"] = float(cur_kl - uncal_kl)
        result["paired_kl_ratio"] = float(cur_kl / uncal_kl) if uncal_kl > 0 else None

        if selected_factors:
            cand_state = deepcopy(state)
            apply_smoothquant_candidate(cand_state, selected_factors)
            cand_logits = replay.run_frozen_probe(state=cand_state)
            cand_l2 = _logits_relative_l2(cand_logits, ref_logits, ref_norm)
            cand_kl = _logits_kl(cand_logits, ref_logits)
            del cand_logits
            result["candidate_relative_l2"] = cand_l2
            result["candidate_kl"] = cand_kl
            result["kl_relative_improvement"] = (cur_kl - cand_kl) / cur_kl if cur_kl > 0 else None
    except NonfiniteLogits:
        result["status"] = "invalid_candidate"
    return result


@torch.no_grad()
def prepare_candidate(cfg, state, installation, replay, *, force_refresh=False):
    config = cfg.calibration
    precision = getattr(state.spec, "precision", None)
    resolved_block_size = (
        resolve_quant_block_size(config, precision) if config.sparse_channel_ratio is not None else None
    )
    use_select = config.candidate_strategy == "selective"
    use_kl = config.logits_metric == "kl"
    non_unit_targets = {
        name: torch.ones_like(factor)
        for name, factor in state.smoothing_factors.items()
        if not torch.equal(factor, torch.ones_like(factor))
    }
    select_rows = getattr(replay, "select_rows", 0)
    comparison = {
        "scope": "model_logits",
        "logits_metric": config.logits_metric,
        "reference": "full_model_bf16",
        "activation_source": "full_model_bf16",
        "reference_execution": replay.reference_execution,
        "fit_rows": replay.fit_rows,
        "heldout_rows": replay.heldout_rows,
        "current_relative_l2": None,
        "candidate_relative_l2": None,
        "relative_improvement": None,
        "kl_relative_improvement": None,
        "min_relative_improvement": config.min_relative_improvement,
        "max_logits_relative_l2": config.max_logits_relative_l2,
        "max_logits_kl": config.max_logits_kl,
        "targets": [],
        "status": "insufficient_rows",
        "reason": None,
    }
    if getattr(replay, "coverage", None) is not None:
        comparison["coverage"] = dict(replay.coverage)
    if use_select or config.factor_mode != "continuous" or config.compare_local:
        comparison["candidate_strategy"] = config.candidate_strategy
        comparison["factor_mode"] = config.factor_mode
    if config.max_singleton_layers is not None:
        comparison["max_singleton_layers"] = config.max_singleton_layers
    if config.alpha_candidates is not None:
        comparison["alpha_candidates"] = list(config.alpha_candidates)
    if not config.include_all_fitted:
        comparison["include_all_fitted"] = False
    if config.include_fc1_fitted:
        comparison["include_fc1_fitted"] = True
    if config.candidate_projections is not None:
        comparison["candidate_projections"] = list(config.candidate_projections)
    if config.activation_quantile is not None:
        comparison["activation_quantile"] = float(config.activation_quantile)
    if config.sparse_channel_ratio is not None:
        comparison["sparse_channel_ratio"] = float(config.sparse_channel_ratio)
        comparison["quant_block_size"] = int(resolved_block_size)
    if config.min_channel_occupancy is not None:
        comparison["min_channel_occupancy"] = float(config.min_channel_occupancy)
    if config.min_select_group_improve_fraction > 0:
        comparison["min_select_group_improve_fraction"] = float(config.min_select_group_improve_fraction)
    if config.min_factor_log2_drift > 0:
        comparison["min_factor_log2_drift"] = float(config.min_factor_log2_drift)
    if config.two_stage_refine_top_layers is not None:
        comparison["two_stage_refine_top_layers"] = config.two_stage_refine_top_layers
    if config.drift_trigger_kl_ratio is not None:
        comparison["drift_trigger_kl_ratio"] = float(config.drift_trigger_kl_ratio)
    if config.max_logits_relative_l2_regression is not None:
        comparison["max_logits_relative_l2_regression"] = float(
            config.max_logits_relative_l2_regression
        )
    if use_select:
        comparison.update(
            select_rows=select_rows,
            select_current_relative_l2=None,
            select_candidate_relative_l2=None,
            select_current_kl=None,
            select_candidate_kl=None,
            selected_candidate=None,
            candidates=[],
        )

    if (
        not replay.fit_rows
        or not replay.heldout_rows
        or (use_select and not select_rows)
        or not state.observation_targets
    ):
        comparison["reason"] = "need_fitting_rows_heldout_rows_and_targets"
        return CandidatePreparation(None, [], comparison)

    precomputed_frozen_probe = None
    if (
        config.drift_trigger_kl_ratio is not None
        and not force_refresh
        and isinstance(getattr(replay, "frozen_probe", None), dict)
    ):
        last_kl = replay.frozen_probe.get("last_kl")
        if isinstance(last_kl, (int, float)) and math.isfinite(last_kl) and last_kl > 0:
            probe = _evaluate_frozen_probe(state, replay)
            if probe is not None:
                precomputed_frozen_probe = probe
                cur_probe_kl = probe.get("current_kl")
                uncal_probe_kl = probe.get("uncalibrated_kl")
                paired_regressed = bool(
                    non_unit_targets
                    and isinstance(uncal_probe_kl, (int, float))
                    and math.isfinite(uncal_probe_kl)
                    and isinstance(cur_probe_kl, (int, float))
                    and math.isfinite(cur_probe_kl)
                    and cur_probe_kl > uncal_probe_kl
                )
                if (
                    not paired_regressed
                    and isinstance(cur_probe_kl, (int, float))
                    and math.isfinite(cur_probe_kl)
                    and cur_probe_kl < last_kl * config.drift_trigger_kl_ratio
                ):
                    replay.frozen_probe["last_kl"] = min(float(last_kl), float(cur_probe_kl))
                    comparison.update(
                        status="no_gain",
                        reason="drift_below_trigger_threshold",
                        frozen_probe=probe,
                    )
                    return CandidatePreparation(None, [], comparison)

    try:
        # All low-precision projections are bypassed, including those outside the
        # editable overlay. Only authorized targets are captured and fitted.
        samples, ref_select, reference = _run_replay(
            replay,
            reference=True,
            collect_inputs=True,
            need_select=use_select,
            need_heldout=True,
        )
        reference_norm = torch.linalg.vector_norm(reference.double()).item()
        if not math.isfinite(reference_norm) or reference_norm == 0:
            comparison.update(status="insufficient_signal", reason="zero_or_nonfinite_reference_norm")
            return CandidatePreparation(None, [], comparison)
        select_norm = None
        if use_select:
            select_norm = torch.linalg.vector_norm(ref_select.double()).item()
            if not math.isfinite(select_norm) or select_norm == 0:
                comparison.update(
                    status="insufficient_signal", reason="zero_or_nonfinite_select_reference_norm"
                )
                return CandidatePreparation(None, [], comparison)

        fit_idx = getattr(replay, "fit_indices", None)
        heldout_idx = getattr(replay, "heldout_indices", None)

        # Fit candidate factors on captured BF16 activations before the current pass
        # so we know the exact bounded set of layer-boundary activations to cache.
        uses_full_mlp = bool(getattr(state.spec, "uses_full_mlp", False))
        needed_prefix_layers = set()
        stage1_pool = None
        primary_spec = None
        fc1_primary_spec = None
        two_stage = False
        if not use_select:
            power_of_two = config.factor_mode == "power_of_two"
            if fit_idx is None and not power_of_two and config.sparse_channel_ratio is None:
                factors, evidence = _fit_joint_factors(
                    samples, installation.weights, state.smoothing_factors, config
                )
            else:
                factors, evidence = _fit_joint_factors(
                    samples,
                    installation.weights,
                    state.smoothing_factors,
                    config,
                    fit_indices=fit_idx,
                    eval_indices=heldout_idx,
                    power_of_two=power_of_two,
                    precision=precision,
                )
            min_joint = _min_layer_index(factors)
            if min_joint is not None:
                needed_prefix_layers.add(min_joint)
        else:
            modes = (
                ("continuous", "power_of_two") if config.factor_mode == "both" else (config.factor_mode,)
            )
            alphas = config.alpha_candidates if config.alpha_candidates is not None else (config.alpha,)
            multi_alpha = len(alphas) > 1
            fit_specs = [(mode, alpha_val) for mode in modes for alpha_val in alphas]
            two_stage = config.two_stage_refine_top_layers is not None and len(fit_specs) > 1
            if two_stage:
                primary_spec, fc1_primary_spec = _resolve_two_stage_specs(
                    modes, alphas, config, uses_full_mlp=uses_full_mlp
                )
            mode_fits = {}
            mode_singletons = {}
            primary_evidence = None
            for mode, alpha_val in fit_specs:
                fitted, ev = _fit_joint_factors(
                    samples,
                    installation.weights,
                    state.smoothing_factors,
                    config,
                    fit_indices=fit_idx,
                    eval_indices=heldout_idx,
                    power_of_two=(mode == "power_of_two"),
                    alpha=alpha_val,
                    precision=precision,
                )
                if primary_evidence is None or (mode == modes[0] and alpha_val == config.alpha):
                    primary_evidence = ev
                mode_fits[(mode, alpha_val)] = (fitted, ev)
            evidence = primary_evidence or []
        del samples

        if config.compare_local and len(state.observation_targets) <= 16:
            for name in state.observation_targets:
                idx = _layer_index(name)
                if idx >= 0:
                    needed_prefix_layers.add(idx)

        need_live_rank = use_select and (
            config.max_singleton_layers is not None or config.min_factor_log2_drift > 0
        )
        need_live_inputs = config.compare_local or need_live_rank
        live_outliers = None
        can_split_capture = (
            need_live_rank
            and hasattr(replay, "run_selective")
            and getattr(replay, "sequences", None) == getattr(replay, "_initial_sequences", None)
        )
        if can_split_capture:
            # Capture live recipe fit activations first (zero extra forwards) so Top-M singleton
            # ranking uses min(bf16_outlier, live_outlier) before recording exact prefix caches.
            live_samples, _, _ = _run_replay(
                replay,
                collect_inputs=True,
                need_select=False,
                need_heldout=False,
            )
            live_outliers = _live_outlier_scores(
                live_samples, config, fit_indices=fit_idx, precision=precision
            )
            for mode, alpha_val in fit_specs:
                fitted, ev = mode_fits[(mode, alpha_val)]
                ordered_names = sorted(fitted, key=_layer_index)
                singletons = _select_singleton_targets(
                    ordered_names,
                    fitted,
                    ev,
                    state.smoothing_factors,
                    config.max_singleton_layers,
                    live_outliers=live_outliers,
                    min_factor_log2_drift=config.min_factor_log2_drift,
                )
                mode_singletons[(mode, alpha_val)] = singletons
                for name in singletons:
                    idx = _layer_index(name)
                    if idx >= 0:
                        needed_prefix_layers.add(idx)
                if config.include_all_fitted:
                    min_all = _min_layer_index(ordered_names)
                    if min_all is not None:
                        needed_prefix_layers.add(min_all)
                if config.include_fc1_fitted:
                    min_fc1 = _min_layer_index(
                        [n for n in ordered_names if n.endswith(".mlp.gate_up_proj.weight")]
                    )
                    if min_fc1 is not None:
                        needed_prefix_layers.add(min_fc1)
            if two_stage:
                stage1_pool = _build_two_stage_pool(
                    mode_fits,
                    state.smoothing_factors,
                    config,
                    fc1_primary_spec=fc1_primary_spec,
                    primary_spec=primary_spec,
                    live_outliers=live_outliers,
                )
                for name in stage1_pool:
                    idx = _layer_index(name)
                    if idx >= 0:
                        needed_prefix_layers.add(idx)
            _, cur_select, current = _run_replay(
                replay,
                collect_inputs=False,
                need_select=use_select,
                need_heldout=True,
                record_prefix_layers=sorted(needed_prefix_layers),
            )
        else:
            if use_select and not need_live_rank:
                for mode, alpha_val in fit_specs:
                    fitted, ev = mode_fits[(mode, alpha_val)]
                    ordered_names = sorted(fitted, key=_layer_index)
                    mode_singletons[(mode, alpha_val)] = list(ordered_names)
                    for name in ordered_names:
                        idx = _layer_index(name)
                        if idx >= 0:
                            needed_prefix_layers.add(idx)
            elif use_select:
                for mode, alpha_val in fit_specs:
                    fitted, _ = mode_fits[(mode, alpha_val)]
                    for name in fitted:
                        idx = _layer_index(name)
                        if idx >= 0:
                            needed_prefix_layers.add(idx)
            live_samples, cur_select, current = _run_replay(
                replay,
                collect_inputs=need_live_inputs,
                need_select=use_select,
                need_heldout=True,
                record_prefix_layers=sorted(needed_prefix_layers),
            )
            if need_live_rank:
                live_outliers = _live_outlier_scores(
                    live_samples, config, fit_indices=fit_idx, precision=precision
                )
                for mode, alpha_val in fit_specs:
                    fitted, ev = mode_fits[(mode, alpha_val)]
                    ordered_names = sorted(fitted, key=_layer_index)
                    mode_singletons[(mode, alpha_val)] = _select_singleton_targets(
                        ordered_names,
                        fitted,
                        ev,
                        state.smoothing_factors,
                        config.max_singleton_layers,
                        live_outliers=live_outliers,
                        min_factor_log2_drift=config.min_factor_log2_drift,
                    )
            if use_select and two_stage:
                stage1_pool = _build_two_stage_pool(
                    mode_fits,
                    state.smoothing_factors,
                    config,
                    fc1_primary_spec=fc1_primary_spec,
                    primary_spec=primary_spec,
                    live_outliers=live_outliers if need_live_rank else None,
                )
        current_relative_l2 = _logits_relative_l2(current, reference, reference_norm)
        current_kl = _logits_kl(current, reference)
        comparison["current_relative_l2"] = current_relative_l2
        comparison["current_kl"] = current_kl
        comparison["candidate_kl"] = None
        current_select_l2 = (
            _logits_relative_l2(cur_select, ref_select, select_norm) if use_select else None
        )
        current_select_kl = _logits_kl(cur_select, ref_select) if use_select else None
        select_group_ids = getattr(replay, "select_group_ids", None) if use_select else None
        current_select_group_scores = (
            _per_group_select_scores(cur_select, ref_select, select_group_ids, use_kl=use_kl)
            if use_select and select_group_ids
            else {}
        )
        if use_select:
            comparison["select_current_relative_l2"] = current_select_l2
            comparison["select_current_kl"] = current_select_kl
        del current, cur_select

        if config.compare_local:
            comparison["local_shadow"] = _evaluate_local_shadow(
                config,
                state,
                installation,
                replay,
                live_samples,
                use_select=use_select,
                ref_select=ref_select,
                select_norm=select_norm,
                reference=reference,
                reference_norm=reference_norm,
                current_select_l2=current_select_l2,
                current_select_kl=current_select_kl,
                current_heldout_l2=current_relative_l2,
                current_heldout_kl=current_kl,
            )
        del live_samples

        if not use_select:
            comparison["targets"] = sorted(factors)
            invalid_fit = any(row["status"] == "invalid_candidate" for row in evidence)
            if invalid_fit or not factors:
                comparison.update(
                    status="invalid_candidate" if invalid_fit else "no_candidate",
                    reason="invalid_fitted_factor" if invalid_fit else "no_changed_factors",
                )
            else:
                provisional_state = deepcopy(state)
                apply_smoothquant_candidate(provisional_state, factors)
                try:
                    _, _, candidate = _run_replay(
                        replay,
                        state=provisional_state,
                        need_select=False,
                        need_heldout=True,
                        start_layer=_min_layer_index(factors),
                    )
                    comparison["candidate_relative_l2"] = _logits_relative_l2(
                        candidate, reference, reference_norm
                    )
                    comparison["candidate_kl"] = _logits_kl(candidate, reference)
                    del candidate
                except NonfiniteLogits as exc:
                    comparison.update(
                        status="invalid_candidate",
                        reason=str(exc),
                        candidate_relative_l2=None,
                        candidate_kl=None,
                    )
                else:
                    candidate_relative_l2 = comparison["candidate_relative_l2"]
                    candidate_kl = comparison["candidate_kl"]
                    improvement = (
                        (current_relative_l2 - candidate_relative_l2) / current_relative_l2
                        if current_relative_l2 > 0
                        else None
                    )
                    kl_improvement = (
                        (current_kl - candidate_kl) / current_kl if current_kl > 0 else None
                    )
                    comparison["relative_improvement"] = improvement
                    comparison["kl_relative_improvement"] = kl_improvement
                    cur_gate, cand_gate, gate_gain = (
                        (current_kl, candidate_kl, kl_improvement)
                        if use_kl
                        else (current_relative_l2, candidate_relative_l2, improvement)
                    )
                    if (
                        cand_gate >= cur_gate
                        or gate_gain is None
                        or gate_gain < config.min_relative_improvement
                    ):
                        comparison.update(
                            status="no_gain",
                            reason=(
                                "joint_logits_kl_did_not_improve_enough"
                                if use_kl
                                else "joint_logits_error_did_not_improve_enough"
                            ),
                        )
                    elif config.max_logits_kl is not None and candidate_kl > config.max_logits_kl:
                        comparison.update(
                            status="error_cap_exceeded", reason="above_max_logits_kl"
                        )
                    elif (
                        config.max_logits_relative_l2 is not None
                        and candidate_relative_l2 > config.max_logits_relative_l2
                    ):
                        comparison.update(
                            status="error_cap_exceeded", reason="above_max_logits_relative_l2"
                        )
                    elif (
                        config.max_logits_relative_l2_regression is not None
                        and current_relative_l2 > 0
                        and ((candidate_relative_l2 - current_relative_l2) / current_relative_l2)
                        > config.max_logits_relative_l2_regression
                    ):
                        comparison.update(
                            status="error_cap_exceeded",
                            reason="above_max_logits_relative_l2_regression",
                        )
                    else:
                        comparison["status"] = "proposed"

            accepted = comparison["status"] == "proposed"
            for row in evidence:
                if row["status"] == "fitted":
                    row.update(
                        status="proposed" if accepted else "model_rejected",
                        reason=(
                            ("joint_logits_kl_gate_passed" if use_kl else "joint_logits_gate_passed")
                            if accepted
                            else comparison["reason"]
                        ),
                    )
            frozen_result = (
                precomputed_frozen_probe
                if (precomputed_frozen_probe is not None and not accepted)
                else _evaluate_frozen_probe(
                    state, replay, selected_factors=factors if accepted else None
                )
            )
            if frozen_result is not None:
                comparison["frozen_probe"] = frozen_result
                _update_frozen_probe_baseline(replay, frozen_result, accepted=accepted)
            artifact = (
                make_smoothing_artifact(
                    factors,
                    model=cfg.model,
                    model_revision=cfg.model_revision,
                    recipe_id=state.spec.identity,
                )
                if accepted
                else None
            )
            return CandidatePreparation(artifact, evidence, comparison)

        # Selective mode: screen candidates on select_logits only (unless evaluate_all_heldout=True),
        # then evaluate the single select winner once on the locked held-out split.
        any_invalid_fit = any(
            any(r["status"] == "invalid_candidate" for r in ev) for _, ev in mode_fits.values()
        )
        any_factors = any(
            any(n not in {r["target"] for r in ev if r["status"] == "invalid_candidate"} for n in fitted)
            for fitted, ev in mode_fits.values()
        )
        if not any_factors and not non_unit_targets:
            comparison.update(
                status="invalid_candidate" if any_invalid_fit else "no_candidate",
                reason="invalid_fitted_factor" if any_invalid_fit else "no_changed_factors",
            )
            for row in evidence:
                if row["status"] == "fitted":
                    row.update(status="model_rejected", reason=comparison["reason"])
            frozen_result = precomputed_frozen_probe or _evaluate_frozen_probe(state, replay)
            if frozen_result is not None:
                comparison["frozen_probe"] = frozen_result
                _update_frozen_probe_baseline(replay, frozen_result, accepted=False)
            return CandidatePreparation(None, evidence, comparison)

        evaluated_by_digest = {}
        candidate_records = []
        candidate_payloads = {}
        candidate_alphas = {}
        candidate_specs = {}
        evaluated_singletons = set()
        eval_all_heldout = bool(config.evaluate_all_heldout)

        def _score_candidate(label, kind, mode, alpha_val, subset_factors):
            if kind == "single_layer":
                evaluated_singletons.update(subset_factors)
            merged = state.smoothing_factors | subset_factors
            digest = smoothing_factor_digest(merged)
            if digest not in evaluated_by_digest:
                provisional = deepcopy(state)
                apply_smoothquant_candidate(provisional, subset_factors)
                try:
                    _, cand_select, cand_heldout = _run_replay(
                        replay,
                        state=provisional,
                        need_select=True,
                        need_heldout=eval_all_heldout,
                        start_layer=_min_layer_index(subset_factors),
                    )
                    sel_l2 = _logits_relative_l2(cand_select, ref_select, select_norm)
                    sel_kl = _logits_kl(cand_select, ref_select)
                    grp_frac = (
                        _group_improve_fraction(
                            _per_group_select_scores(
                                cand_select, ref_select, select_group_ids, use_kl=use_kl
                            ),
                            current_select_group_scores,
                        )
                        if current_select_group_scores
                        else None
                    )
                    if eval_all_heldout:
                        hold_l2 = _logits_relative_l2(cand_heldout, reference, reference_norm)
                        hold_kl = _logits_kl(cand_heldout, reference)
                    else:
                        hold_l2, hold_kl = None, None
                    evaluated_by_digest[digest] = (
                        "evaluated",
                        sel_l2,
                        sel_kl,
                        hold_l2,
                        hold_kl,
                        grp_frac,
                    )
                except NonfiniteLogits:
                    evaluated_by_digest[digest] = ("invalid_candidate", None, None, None, None, None)
            status_tag, sel_l2, sel_kl, hold_l2, hold_kl, grp_frac = evaluated_by_digest[digest]
            record = {
                "label": label,
                "kind": kind,
                "factor_mode": mode,
                **({"alpha": alpha_val} if multi_alpha else {}),
                **({"select_group_improve_fraction": grp_frac} if grp_frac is not None else {}),
                "targets": sorted(subset_factors),
                "status": status_tag,
                "select_relative_l2": sel_l2,
                "select_kl": sel_kl,
                "heldout_relative_l2": hold_l2,
                "heldout_kl": hold_kl,
                "selected": False,
            }
            candidate_records.append(record)
            candidate_payloads[label] = subset_factors
            candidate_alphas[label] = alpha_val
            candidate_specs[label] = (mode, alpha_val)
            return record

        select_key = "select_kl" if use_kl else "select_relative_l2"
        select_baseline = current_select_kl if use_kl else current_select_l2
        if two_stage:
            ordered_specs = [primary_spec] + [spec for spec in fit_specs if spec != primary_spec]
        else:
            ordered_specs = list(fit_specs)

        stage1_targets_by_spec = {}
        stage1_improving_by_spec = {}
        stage1_scores_by_spec = {}
        refine_targets = None
        if two_stage and stage1_pool:
            stage1_scored = []
            for name in stage1_pool:
                t_spec = fc1_primary_spec if name.endswith(".mlp.gate_up_proj.weight") else primary_spec
                t_mode, t_alpha = t_spec
                stage1_targets_by_spec.setdefault(t_spec, []).append(name)
                rec = _score_candidate(
                    _candidate_label(
                        _singleton_base_label(name, uses_full_mlp),
                        t_mode,
                        config.factor_mode,
                        alpha=t_alpha,
                        multi_alpha=multi_alpha,
                    ),
                    "single_layer",
                    t_mode,
                    t_alpha,
                    {name: mode_fits[t_spec][0][name]},
                )
                if rec["status"] == "evaluated":
                    stage1_scored.append((rec[select_key], _layer_index(name), name))
                    stage1_scores_by_spec.setdefault(t_spec, {})[name] = rec[select_key]
                    if rec[select_key] < select_baseline:
                        stage1_improving_by_spec.setdefault(t_spec, []).append(name)
            if stage1_scored:
                stage1_scored.sort(key=lambda item: (item[0], item[1], item[2]))
                refine_targets = [
                    name for _, _, name in stage1_scored[: config.two_stage_refine_top_layers]
                ]

        skipped_below_drift = False
        skipped_insufficient_aggregate = False
        for mode, alpha_val in ordered_specs:
            spec_key = (mode, alpha_val)
            raw_mode_factors, mode_ev = mode_fits[spec_key]
            spec_invalid = {r["target"] for r in mode_ev if r["status"] == "invalid_candidate"}
            mode_factors = {n: f for n, f in raw_mode_factors.items() if n not in spec_invalid}
            if not mode_factors:
                continue
            ordered = sorted(mode_factors, key=lambda n: (_layer_index(n), n))
            singleton_scores = dict(stage1_scores_by_spec.get(spec_key, {}))
            if two_stage:
                already = set(stage1_targets_by_spec.get(spec_key, ()))
                improving = [
                    n for n in stage1_improving_by_spec.get(spec_key, ()) if n in mode_factors
                ]
                if refine_targets is not None:
                    singleton_targets = [
                        name
                        for name in refine_targets
                        if name not in already
                        and _is_eligible_for_refinement(
                            name,
                            mode_factors,
                            state.smoothing_factors,
                            config.min_factor_log2_drift,
                        )
                    ]
                else:
                    singleton_targets = [
                        name
                        for name in mode_singletons[spec_key][: config.two_stage_refine_top_layers]
                        if name not in already and name in mode_factors
                    ]
            else:
                singleton_targets = [n for n in mode_singletons[spec_key] if n in mode_factors]
                improving = []
            if (
                config.min_factor_log2_drift > 0
                and config.max_singleton_layers != 0
                and ordered
                and not singleton_targets
            ):
                skipped_below_drift = True
            for name in singleton_targets:
                rec = _score_candidate(
                    _candidate_label(
                        _singleton_base_label(name, uses_full_mlp),
                        mode,
                        config.factor_mode,
                        alpha=alpha_val,
                        multi_alpha=multi_alpha,
                    ),
                    "single_layer",
                    mode,
                    alpha_val,
                    {name: mode_factors[name]},
                )
                if rec["status"] == "evaluated":
                    singleton_scores[name] = rec[select_key]
                    if rec[select_key] < select_baseline:
                        improving.append(name)
            improving = sorted(set(improving), key=lambda n: (_layer_index(n), n))
            if 2 <= len(improving) < len(ordered) or (
                not config.include_all_fitted and len(improving) >= 2
            ):
                # Bounded greedy stepwise subset evaluation on select (max 4 intermediate additions)
                # so non-additive degradation from weaker members cannot hide a strong pair/triple.
                ranked_imp = sorted(
                    improving,
                    key=lambda n: (singleton_scores.get(n, select_baseline), _layer_index(n), n),
                )
                greedy = [ranked_imp[0]]
                best_greedy_score = singleton_scores.get(ranked_imp[0], select_baseline)
                evaluated_full_improving = False
                for step_idx, nxt in enumerate(ranked_imp[1:5], start=1):
                    trial = sorted(greedy + [nxt], key=lambda n: (_layer_index(n), n))
                    is_full_imp = len(trial) == len(improving)
                    base_lbl = "positive_subset" if is_full_imp else f"positive_step{step_idx}"
                    if is_full_imp:
                        evaluated_full_improving = True
                    trial_rec = _score_candidate(
                        _candidate_label(
                            base_lbl,
                            mode,
                            config.factor_mode,
                            alpha=alpha_val,
                            multi_alpha=multi_alpha,
                        ),
                        "positive_subset",
                        mode,
                        alpha_val,
                        {name: mode_factors[name] for name in trial},
                    )
                    if trial_rec["status"] == "evaluated" and trial_rec[select_key] < best_greedy_score:
                        greedy.append(nxt)
                        best_greedy_score = trial_rec[select_key]
                if not evaluated_full_improving:
                    _score_candidate(
                        _candidate_label(
                            "positive_subset",
                            mode,
                            config.factor_mode,
                            alpha=alpha_val,
                            multi_alpha=multi_alpha,
                        ),
                        "positive_subset",
                        mode,
                        alpha_val,
                        {name: mode_factors[name] for name in improving},
                    )
            fc1_has_invalid = any(t.endswith(".mlp.gate_up_proj.weight") for t in spec_invalid)
            fc1_scored_targets = None
            if config.include_fc1_fitted and uses_full_mlp and not fc1_has_invalid:
                fc1_all = {
                    name: mode_factors[name]
                    for name in ordered
                    if name.endswith(".mlp.gate_up_proj.weight")
                }
                if len(fc1_all) < 2:
                    if fc1_all:
                        skipped_insufficient_aggregate = True
                else:
                    fc1_eligible = {
                        name: factor
                        for name, factor in fc1_all.items()
                        if _is_eligible_for_refinement(
                            name,
                            fc1_all,
                            state.smoothing_factors,
                            config.min_factor_log2_drift,
                        )
                    }
                    if len(fc1_eligible) >= 2:
                        fc1_scored_targets = set(fc1_eligible)
                        _score_candidate(
                            _candidate_label(
                                "all_fc1",
                                mode,
                                config.factor_mode,
                                alpha=alpha_val,
                                multi_alpha=multi_alpha,
                            ),
                            "projection_subset",
                            mode,
                            alpha_val,
                            fc1_eligible,
                        )
                    else:
                        skipped_below_drift = True
            if config.include_all_fitted and not spec_invalid:
                if len(ordered) < 2:
                    if ordered:
                        skipped_insufficient_aggregate = True
                else:
                    all_eligible = {
                        name: mode_factors[name]
                        for name in ordered
                        if _is_eligible_for_refinement(
                            name,
                            mode_factors,
                            state.smoothing_factors,
                            config.min_factor_log2_drift,
                        )
                    }
                    if len(all_eligible) < 2:
                        skipped_below_drift = True
                    elif fc1_scored_targets != set(all_eligible):
                        _score_candidate(
                            _candidate_label(
                                "all_fitted",
                                mode,
                                config.factor_mode,
                                alpha=alpha_val,
                                multi_alpha=multi_alpha,
                            ),
                            "all_layers",
                            mode,
                            alpha_val,
                            all_eligible,
                        )

        if non_unit_targets:
            _score_candidate(
                "reset_to_identity",
                "reset_identity",
                ordered_specs[0][0],
                None,
                non_unit_targets,
            )

        comparison["candidates"] = candidate_records
        if not candidate_records:
            if skipped_below_drift and not skipped_insufficient_aggregate:
                empty_reason = "all_candidates_below_min_factor_drift"
            elif skipped_insufficient_aggregate:
                empty_reason = "insufficient_targets_for_aggregate_candidate"
            else:
                empty_reason = "no_eligible_candidates"
            comparison.update(
                status="no_gain",
                reason=empty_reason,
                targets=[],
            )
            for row in evidence:
                if row["status"] == "fitted":
                    row.update(status="model_rejected", reason=comparison["reason"])
            frozen_result = precomputed_frozen_probe or _evaluate_frozen_probe(state, replay)
            if frozen_result is not None:
                comparison["frozen_probe"] = frozen_result
                _update_frozen_probe_baseline(replay, frozen_result, accepted=False)
            return CandidatePreparation(None, evidence, comparison)

        valid_records = [r for r in candidate_records if r["status"] == "evaluated"]
        if not valid_records:
            comparison.update(status="invalid_candidate", reason="Nonfinite full-model logits")
            for row in evidence:
                if row["status"] == "fitted":
                    row.update(status="model_rejected", reason=comparison["reason"])
            return CandidatePreparation(None, evidence, comparison)

        # Strict selection rule: rank exclusively on the configured select-split metric, never on held-out.
        min_grp_frac = float(config.min_select_group_improve_fraction)
        best_overall = min(valid_records, key=lambda r: (r[select_key], len(r["targets"])))
        overall_improving = [r for r in valid_records if r[select_key] < select_baseline]
        if not overall_improving:
            winner = best_overall
            comparison["select_candidate_relative_l2"] = winner["select_relative_l2"]
            comparison["select_candidate_kl"] = winner["select_kl"]
            comparison.update(
                status="no_gain",
                reason=(
                    "no_candidate_improved_kl_on_select"
                    if use_kl
                    else "no_candidate_improved_on_select"
                ),
                targets=[],
            )
        elif min_grp_frac > 0 and not current_select_group_scores:
            winner = best_overall
            comparison["select_candidate_relative_l2"] = winner["select_relative_l2"]
            comparison["select_candidate_kl"] = winner["select_kl"]
            comparison.update(
                status="no_gain",
                reason="insufficient_select_groups",
                targets=[],
            )
        else:
            if min_grp_frac > 0:
                consistent_records = [
                    r
                    for r in overall_improving
                    if (r.get("select_group_improve_fraction") or 0.0) >= min_grp_frac
                ]
            else:
                consistent_records = overall_improving
            if not consistent_records:
                winner = best_overall
                comparison["select_candidate_relative_l2"] = winner["select_relative_l2"]
                comparison["select_candidate_kl"] = winner["select_kl"]
                comparison.update(
                    status="no_gain",
                    reason="no_candidate_passed_select_group_consistency",
                    targets=[],
                )
            else:
                winner = min(consistent_records, key=lambda r: (r[select_key], len(r["targets"])))
                comparison["select_candidate_relative_l2"] = winner["select_relative_l2"]
                comparison["select_candidate_kl"] = winner["select_kl"]

        if comparison["reason"] in (
            "no_candidate_improved_kl_on_select",
            "no_candidate_improved_on_select",
            "insufficient_select_groups",
            "no_candidate_passed_select_group_consistency",
        ):
            pass
        else:
            winner_factors = candidate_payloads[winner["label"]]
            if winner["heldout_relative_l2"] is None:
                provisional_winner = deepcopy(state)
                apply_smoothquant_candidate(provisional_winner, winner_factors)
                try:
                    _, _, win_heldout = _run_replay(
                        replay,
                        state=provisional_winner,
                        need_select=False,
                        need_heldout=True,
                        start_layer=_min_layer_index(winner_factors),
                    )
                    hold_l2 = _logits_relative_l2(win_heldout, reference, reference_norm)
                    hold_kl = _logits_kl(win_heldout, reference)
                except NonfiniteLogits as exc:
                    winner["status"] = "invalid_candidate"
                    comparison.update(
                        status="invalid_candidate",
                        reason=str(exc),
                        candidate_relative_l2=None,
                        candidate_kl=None,
                        targets=[],
                    )
                    for row in evidence:
                        if row["status"] == "fitted":
                            row.update(status="model_rejected", reason=comparison["reason"])
                    return CandidatePreparation(None, evidence, comparison)
                winner_digest = smoothing_factor_digest(state.smoothing_factors | winner_factors)
                for rec in candidate_records:
                    cand_factors = candidate_payloads[rec["label"]]
                    if (
                        rec["status"] == "evaluated"
                        and rec["heldout_relative_l2"] is None
                        and smoothing_factor_digest(state.smoothing_factors | cand_factors) == winner_digest
                    ):
                        rec["heldout_relative_l2"] = hold_l2
                        rec["heldout_kl"] = hold_kl

            winner["selected"] = True
            comparison["selected_candidate"] = winner["label"]
            comparison["targets"] = list(winner["targets"])
            candidate_relative_l2 = winner["heldout_relative_l2"]
            candidate_kl = winner["heldout_kl"]
            comparison["candidate_relative_l2"] = candidate_relative_l2
            comparison["candidate_kl"] = candidate_kl
            improvement = (
                (current_relative_l2 - candidate_relative_l2) / current_relative_l2
                if current_relative_l2 > 0
                else None
            )
            kl_improvement = (
                (current_kl - candidate_kl) / current_kl if current_kl > 0 else None
            )
            comparison["relative_improvement"] = improvement
            comparison["kl_relative_improvement"] = kl_improvement
            cur_gate, cand_gate, gate_gain = (
                (current_kl, candidate_kl, kl_improvement)
                if use_kl
                else (current_relative_l2, candidate_relative_l2, improvement)
            )
            if (
                cand_gate >= cur_gate
                or gate_gain is None
                or gate_gain < config.min_relative_improvement
            ):
                comparison.update(
                    status="no_gain",
                    reason=(
                        "joint_logits_kl_did_not_improve_enough"
                        if use_kl
                        else "joint_logits_error_did_not_improve_enough"
                    ),
                )
            elif config.max_logits_kl is not None and candidate_kl > config.max_logits_kl:
                comparison.update(status="error_cap_exceeded", reason="above_max_logits_kl")
            elif (
                config.max_logits_relative_l2 is not None
                and candidate_relative_l2 > config.max_logits_relative_l2
            ):
                comparison.update(status="error_cap_exceeded", reason="above_max_logits_relative_l2")
            elif (
                config.max_logits_relative_l2_regression is not None
                and current_relative_l2 > 0
                and ((candidate_relative_l2 - current_relative_l2) / current_relative_l2)
                > config.max_logits_relative_l2_regression
            ):
                comparison.update(
                    status="error_cap_exceeded",
                    reason="above_max_logits_relative_l2_regression",
                )
            else:
                comparison["status"] = "proposed"

        accepted = comparison["status"] == "proposed"
        chosen_targets = set(comparison["targets"]) if accepted else set()
        selected_factors = candidate_payloads[winner["label"]] if accepted else None
        selected_alpha = candidate_alphas[winner["label"]] if accepted else None
        winner_spec = candidate_specs.get(winner["label"])
        winner_payload = candidate_payloads.get(winner["label"], {})
        winner_ev_by_target = (
            {r["target"]: r for r in mode_fits[winner_spec][1]}
            if winner_spec in mode_fits
            else {}
        )
        min_drift = float(config.min_factor_log2_drift or 0.0)
        for row in evidence:
            target = row["target"]
            spec_row = winner_ev_by_target.get(target)
            if accepted and target in chosen_targets:
                if spec_row is not None:
                    for dkey in (
                        "masked_channels",
                        "non_identity_channels",
                        "max_factor_log2_drift",
                        "block_outlier_score",
                        "max_channel_occupancy",
                    ):
                        if dkey in spec_row:
                            row[dkey] = spec_row[dkey]
                cand_s = selected_factors.get(target)
                if cand_s is not None:
                    cur_s = state.smoothing_factors.get(target, torch.ones_like(cand_s))
                    row["non_identity_channels"] = int((cand_s != 1.0).sum().item())
                    row["max_factor_log2_drift"] = float(
                        torch.log2(cand_s.double() / cur_s.double()).abs().max().item()
                    )
                row.update(
                    status="proposed",
                    reason=(
                        "rollback_to_identity_gate_passed"
                        if winner.get("kind") == "reset_identity"
                        else (
                            "selective_logits_kl_gate_passed"
                            if use_kl
                            else "selective_logits_gate_passed"
                        )
                    ),
                    **({"alpha": selected_alpha} if selected_alpha is not None else {}),
                )
            elif winner.get("selected") and target in winner_payload and not accepted:
                if spec_row is not None:
                    for dkey in (
                        "alpha",
                        "masked_channels",
                        "non_identity_channels",
                        "max_factor_log2_drift",
                        "block_outlier_score",
                        "max_channel_occupancy",
                    ):
                        if dkey in spec_row:
                            row[dkey] = spec_row[dkey]
                cand_s = winner_payload[target]
                cur_s = state.smoothing_factors.get(target, torch.ones_like(cand_s))
                row["non_identity_channels"] = int((cand_s != 1.0).sum().item())
                row["max_factor_log2_drift"] = float(
                    torch.log2(cand_s.double() / cur_s.double()).abs().max().item()
                )
                row.update(status="model_rejected", reason=comparison["reason"])
            elif accepted and row["status"] in ("fitted", "unchanged"):
                if row["status"] == "unchanged":
                    pruned_reason = "unchanged_smoothing_factor"
                elif target not in evaluated_singletons:
                    any_drifted = any(
                        _is_eligible_for_refinement(target, mf, state.smoothing_factors, min_drift)
                        for mf, _ in mode_fits.values()
                    )
                    pruned_reason = (
                        "outside_singleton_top_k" if any_drifted else "below_min_factor_log2_drift"
                    )
                else:
                    pruned_reason = "excluded_by_selective_model_search"
                row.update(status="not_selected", reason=pruned_reason)
            elif not accepted and row["status"] == "fitted":
                row.update(status="model_rejected", reason=comparison["reason"])

        frozen_result = (
            precomputed_frozen_probe
            if (precomputed_frozen_probe is not None and not accepted)
            else _evaluate_frozen_probe(
                state, replay, selected_factors=selected_factors if accepted else None
            )
        )
        if frozen_result is not None:
            comparison["frozen_probe"] = frozen_result
            _update_frozen_probe_baseline(replay, frozen_result, accepted=accepted)

        artifact = (
            make_smoothing_artifact(
                selected_factors,
                model=cfg.model,
                model_revision=cfg.model_revision,
                recipe_id=state.spec.identity,
            )
            if accepted
            else None
        )
        return CandidatePreparation(artifact, evidence, comparison)
    finally:
        if hasattr(replay, "clear_prefix_cache"):
            replay.clear_prefix_cache()
