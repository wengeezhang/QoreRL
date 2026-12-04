"""SmoothQuant fitting from full-model BF16 activations and joint/selective logits selection."""

import math
import re
from copy import deepcopy
from dataclasses import replace

import torch

from qorerl.recipes.calibration import CandidatePreparation, NonfiniteLogits, activation_windows
from qorerl.recipes.smoothquant import (
    _fit_smoothing_factor,
    apply_smoothquant_candidate,
    make_smoothing_artifact,
    prepare_smoothquant_candidate,
)
from qorerl.recipes.state import smoothing_factor_digest

_LAYER_RE = re.compile(r"model\.layers\.(\d+)\.mlp\.down_proj\.weight$")


def _layer_index(name):
    match = _LAYER_RE.fullmatch(name)
    return int(match[1]) if match else -1


def _min_layer_index(targets):
    indices = [_layer_index(t) for t in targets]
    valid = [idx for idx in indices if idx >= 0]
    return min(valid) if valid and len(valid) == len(indices) else None


def _candidate_label(base, mode, configured_mode):
    return base if configured_mode != "both" else f"{base}:{mode}"


def _select_singleton_targets(ordered, mode_factors, mode_ev, current_factors, max_singleton_layers):
    """Cap single-layer evaluations to the highest (outlier * log2-drift) layers when configured."""
    if max_singleton_layers is None or len(ordered) <= max_singleton_layers:
        return list(ordered)
    ev_by_target = {row["target"]: row for row in mode_ev}
    scored = []
    for name in ordered:
        factor = mode_factors[name]
        cur = current_factors.get(name)
        if cur is None:
            cur = torch.ones_like(factor)
        drift = torch.log2(factor.double() / cur.double()).abs().max().item()
        outlier = ev_by_target.get(name, {}).get("outlier_score")
        outlier_val = float(outlier) if outlier is not None and math.isfinite(outlier) else 1.0
        scored.append((outlier_val * drift, _layer_index(name), name))
    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = {name for _, _, name in scored[:max_singleton_layers]}
    return [name for name in ordered if name in chosen]


def _fit_joint_factors(
    samples, weights, current_factors, config, *, fit_indices=None, eval_indices=None, power_of_two=False
):
    """Fit all selected layers; no local-error filter can qualify a joint proposal."""
    factors, evidence = {}, []
    window_kwargs = (
        {"fit_indices": fit_indices, "eval_indices": eval_indices} if fit_indices is not None else {}
    )
    for name, maxima, _, event in activation_windows(
        samples, config, explicit_targets=current_factors, **window_kwargs
    ):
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
        factor = _fit_smoothing_factor(
            maxima, weight, current_factor, config.alpha, power_of_two=power_of_two
        )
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


@torch.no_grad()
def prepare_candidate(cfg, state, installation, replay):
    config = cfg.calibration
    use_select = config.candidate_strategy == "selective"
    use_kl = config.logits_metric == "kl"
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
        needed_prefix_layers = set()
        if not use_select:
            power_of_two = config.factor_mode == "power_of_two"
            if fit_idx is None and not power_of_two:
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
                )
            min_joint = _min_layer_index(factors)
            if min_joint is not None:
                needed_prefix_layers.add(min_joint)
        else:
            modes = (
                ("continuous", "power_of_two") if config.factor_mode == "both" else (config.factor_mode,)
            )
            mode_fits = {}
            mode_singletons = {}
            primary_evidence = None
            for mode in modes:
                fitted, ev = _fit_joint_factors(
                    samples,
                    installation.weights,
                    state.smoothing_factors,
                    config,
                    fit_indices=fit_idx,
                    eval_indices=heldout_idx,
                    power_of_two=(mode == "power_of_two"),
                )
                if primary_evidence is None:
                    primary_evidence = ev
                mode_fits[mode] = (fitted, ev)
                ordered_names = sorted(fitted, key=_layer_index)
                singletons = _select_singleton_targets(
                    ordered_names, fitted, ev, state.smoothing_factors, config.max_singleton_layers
                )
                mode_singletons[mode] = singletons
                for name in singletons:
                    idx = _layer_index(name)
                    if idx >= 0:
                        needed_prefix_layers.add(idx)
                min_all = _min_layer_index(ordered_names)
                if min_all is not None:
                    needed_prefix_layers.add(min_all)
            evidence = primary_evidence or []
        del samples

        if config.compare_local and len(state.observation_targets) <= 16:
            for name in state.observation_targets:
                idx = _layer_index(name)
                if idx >= 0:
                    needed_prefix_layers.add(idx)

        live_samples, cur_select, current = _run_replay(
            replay,
            collect_inputs=config.compare_local,
            need_select=use_select,
            need_heldout=True,
            record_prefix_layers=sorted(needed_prefix_layers),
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
        all_invalid = all(any(r["status"] == "invalid_candidate" for r in ev) for _, ev in mode_fits.values())
        any_factors = any(bool(fitted) for fitted, _ in mode_fits.values())
        if all_invalid or not any_factors:
            comparison.update(
                status="invalid_candidate" if all_invalid else "no_candidate",
                reason="invalid_fitted_factor" if all_invalid else "no_changed_factors",
            )
            for row in evidence:
                if row["status"] == "fitted":
                    row.update(status="model_rejected", reason=comparison["reason"])
            return CandidatePreparation(None, evidence, comparison)

        evaluated_by_digest = {}
        candidate_records = []
        candidate_payloads = {}
        eval_all_heldout = bool(config.evaluate_all_heldout)

        def _score_candidate(label, kind, mode, subset_factors):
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
                    if eval_all_heldout:
                        hold_l2 = _logits_relative_l2(cand_heldout, reference, reference_norm)
                        hold_kl = _logits_kl(cand_heldout, reference)
                    else:
                        hold_l2, hold_kl = None, None
                    evaluated_by_digest[digest] = ("evaluated", sel_l2, sel_kl, hold_l2, hold_kl)
                except NonfiniteLogits:
                    evaluated_by_digest[digest] = ("invalid_candidate", None, None, None, None)
            status_tag, sel_l2, sel_kl, hold_l2, hold_kl = evaluated_by_digest[digest]
            record = {
                "label": label,
                "kind": kind,
                "factor_mode": mode,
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
            return record

        for mode in modes:
            mode_factors, mode_ev = mode_fits[mode]
            if any(r["status"] == "invalid_candidate" for r in mode_ev) or not mode_factors:
                continue
            ordered = sorted(mode_factors, key=_layer_index)
            singleton_targets = mode_singletons[mode]
            improving = []
            for name in singleton_targets:
                rec = _score_candidate(
                    _candidate_label(f"only_L{_layer_index(name)}", mode, config.factor_mode),
                    "single_layer",
                    mode,
                    {name: mode_factors[name]},
                )
                improved_on_select = (
                    rec["select_kl"] < current_select_kl
                    if use_kl
                    else rec["select_relative_l2"] < current_select_l2
                )
                if rec["status"] == "evaluated" and improved_on_select:
                    improving.append(name)
            if 2 <= len(improving) < len(ordered):
                _score_candidate(
                    _candidate_label("positive_subset", mode, config.factor_mode),
                    "positive_subset",
                    mode,
                    {name: mode_factors[name] for name in improving},
                )
            if len(ordered) > 1:
                _score_candidate(
                    _candidate_label("all_fitted", mode, config.factor_mode),
                    "all_layers",
                    mode,
                    dict(mode_factors),
                )

        comparison["candidates"] = candidate_records
        valid_records = [r for r in candidate_records if r["status"] == "evaluated"]
        if not valid_records:
            comparison.update(status="invalid_candidate", reason="Nonfinite full-model logits")
            for row in evidence:
                if row["status"] == "fitted":
                    row.update(status="model_rejected", reason=comparison["reason"])
            return CandidatePreparation(None, evidence, comparison)

        # Strict selection rule: rank exclusively on the configured select-split metric, never on held-out.
        select_key = "select_kl" if use_kl else "select_relative_l2"
        winner = min(valid_records, key=lambda r: (r[select_key], len(r["targets"])))
        comparison["select_candidate_relative_l2"] = winner["select_relative_l2"]
        comparison["select_candidate_kl"] = winner["select_kl"]

        select_baseline = current_select_kl if use_kl else current_select_l2
        if winner[select_key] >= select_baseline:
            comparison.update(
                status="no_gain",
                reason="no_candidate_improved_kl_on_select" if use_kl else "no_candidate_improved_on_select",
                targets=[],
            )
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
            else:
                comparison["status"] = "proposed"

        accepted = comparison["status"] == "proposed"
        chosen_targets = set(comparison["targets"]) if accepted else set()
        selected_factors = candidate_payloads[winner["label"]] if accepted else None
        for row in evidence:
            target = row["target"]
            if accepted and target in chosen_targets:
                row.update(
                    status="proposed",
                    reason="selective_logits_kl_gate_passed" if use_kl else "selective_logits_gate_passed",
                )
            elif accepted and row["status"] in ("fitted", "unchanged"):
                row.update(status="not_selected", reason="excluded_by_selective_model_search")
            elif not accepted and row["status"] == "fitted":
                row.update(status="model_rejected", reason=comparison["reason"])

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
