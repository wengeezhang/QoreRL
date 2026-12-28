"""Fit, apply, and serialize SmoothQuant channel smoothing factors.

A factor S is a positive FP32 vector acting on the canonical projection as
X/S and W*S. Fitting and evaluation produce a candidate without changing the
installed factors. Only application mutates the recipe state.
"""

import math
import re
from collections.abc import Mapping
from dataclasses import replace

import torch
from torch.nn import functional as F

from qorerl.recipes.calibration import (
    activation_windows,
    block_medians,
    channel_block_occupancy,
    channel_block_ratios,
    outlier_report,
    resolve_quant_block_size,
)
from qorerl.recipes.state import (
    mlp_projection_name,
    smooth_input,
    smooth_weight,
    smoothing_factor_digest,
)

_TARGET = re.compile(r"model\.layers\.(0|[1-9][0-9]*)\.mlp\.(?:down_proj|gate_up_proj)\.weight")


def _check_names(names):
    if any(not isinstance(name, str) or not _TARGET.fullmatch(name) for name in names):
        raise ValueError("Calibration requires canonical down projection weight names")


def _artifact_context(model, model_revision, recipe_id):
    context = {"model": model, "model_revision": model_revision, "recipe_id": recipe_id}
    if any(not isinstance(value, str) or not value.strip() for value in context.values()):
        raise ValueError("Smoothing artifact requires model, model_revision, and base recipe_id")
    return context


def make_smoothing_artifact(smoothing_factors, *, model, model_revision, recipe_id):
    """Serialize the final per-channel factors and their digest in the portable v1 format."""
    context = _artifact_context(model, model_revision, recipe_id)
    if not smoothing_factors:
        raise ValueError("Smoothing artifact must contain at least one named smoothing factor vector")
    digest = smoothing_factor_digest(smoothing_factors)
    _check_names(smoothing_factors)
    return {
        "schema": 1,
        "kind": "smoothquant_scales",
        **context,
        "scales": {name: factor.tolist() for name, factor in sorted(smoothing_factors.items())},
        "scale_digest": digest,
    }


def parse_smoothing_artifact(artifact, *, model, model_revision, recipe_id, targets=None):
    """Check provenance, finite positive FP32 vectors and digest, then installed scope/width if supplied."""
    context = _artifact_context(model, model_revision, recipe_id)
    expected = {"schema", "kind", "scales", "scale_digest", *context}
    if not isinstance(artifact, dict) or set(artifact) != expected:
        raise ValueError("Invalid SmoothQuant smoothing artifact fields")
    if (
        type(artifact["schema"]) is not int
        or artifact["schema"] != 1
        or artifact["kind"] != "smoothquant_scales"
    ):
        raise ValueError("Unsupported SmoothQuant smoothing artifact schema or kind")
    for field, value in context.items():
        if artifact[field] != value:
            raise ValueError(f"Smoothing artifact {field} mismatch")
    vectors = artifact["scales"]
    if not isinstance(vectors, dict) or not vectors:
        raise ValueError("Smoothing artifact must contain at least one named smoothing factor vector")
    _check_names(vectors)
    smoothing_factors = {}
    for name, vector in vectors.items():
        if (
            not isinstance(vector, list)
            or not vector
            or any(type(value) not in (int, float) for value in vector)
        ):
            raise ValueError(f"Expected a nonempty JSON smoothing factor vector for {name}")
        if targets is not None:
            if name not in targets:
                raise ValueError(f"Smoothing artifact target outside installed recipe: {name}")
            if len(vector) != targets[name][1]:
                raise ValueError(f"Smoothing artifact width mismatch: {name}")
        try:
            smoothing_factors[name] = torch.tensor(vector, dtype=torch.float32, device="cpu")
        except (OverflowError, RuntimeError, ValueError) as exc:
            raise ValueError(f"Unrepresentable smoothing factor vector for {name}") from exc
    if smoothing_factor_digest(smoothing_factors) != artifact["scale_digest"]:
        raise ValueError("Smoothing artifact digest mismatch")
    return smoothing_factors


def _block_medians(vec: torch.Tensor, block_size: int) -> torch.Tensor:
    """Compute per-microblock channel median baseline, rejecting non-divisible widths."""
    return block_medians(vec, block_size)


def _aggregate_tile_ratios(tile_ratios: torch.Tensor, *, is_fused_gate_up: bool) -> torch.Tensor:
    """Aggregate per-row-tile relative column ratios across output tiles (preserving gate/up asymmetry)."""
    num_tiles = tile_ratios.shape[0]
    if is_fused_gate_up and num_tiles >= 2 and num_tiles % 2 == 0:
        half = num_tiles // 2
        gate_agg = _aggregate_tile_ratios(tile_ratios[:half], is_fused_gate_up=False)
        up_agg = _aggregate_tile_ratios(tile_ratios[half:], is_fused_gate_up=False)
        return torch.maximum(gate_agg, up_agg)
    if num_tiles == 1:
        return tile_ratios[0]
    return torch.quantile(tile_ratios, 0.95, dim=0)


def _weight_tile_ratios(
    weight: torch.Tensor,
    block_size: int,
    *,
    weight_2d_tiles: bool = True,
    is_fused_gate_up: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute intra-tile weight dominance ratios matching 2D [B, B] (NVFP4 16x16) or 1D [1, B] blocks.

    For 2D [B, B] tiles (A, B), max_{n in A, j in B} |W[n,j] * S[j]| = max_{j in B} (S[j] * C[A,B,j])
    where C[A,B,j] = max_{n in A} |W[n,j]|. Normalizing C[A,B,j] by median_{k in B} C[A,B,k] inside
    each tile and taking the high-quantile across row tiles (separately across gate and up halves
    for fused gate_up_proj) captures 16-row tile coupling, heavy tails, and gate/up asymmetry.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight.shape)}")
    out_rows, in_cols = weight.shape
    if type(block_size) is not int or block_size < 2 or in_cols < block_size or in_cols % block_size != 0:
        raise ValueError(
            f"Weight input width {in_cols} is not divisible by quantization block_size {block_size}"
        )
    w_abs = weight.detach().abs().double()
    col_peak = w_abs.amax(dim=0)
    if weight_2d_tiles:
        if out_rows < block_size or out_rows % block_size != 0:
            raise ValueError(
                f"Weight output height {out_rows} is not divisible by 2D tile size {block_size}"
            )
        tiles = w_abs.reshape(out_rows // block_size, block_size, in_cols // block_size, block_size)
        tile_col_max = tiles.amax(dim=1)
    else:
        tile_col_max = w_abs.reshape(out_rows, in_cols // block_size, block_size)
    tile_med = tile_col_max.median(dim=-1, keepdim=True).values.clamp_min(1e-12)
    tile_ratios = tile_col_max / tile_med
    w_ratio = _aggregate_tile_ratios(tile_ratios, is_fused_gate_up=is_fused_gate_up).reshape(in_cols)
    return w_ratio.clamp_min(1e-12), col_peak


def _fit_smoothing_factor(
    maxima,
    weight,
    current_factor,
    alpha,
    *,
    power_of_two=False,
    sparse_channel_ratio=None,
    quant_block_size=16,
    occupancy=None,
    min_channel_occupancy=None,
    weight_2d_tiles=True,
    is_fused_gate_up=False,
    return_diagnostics=False,
    x_ratios=None,
):
    if sparse_channel_ratio is not None:
        w_ratio, col_peak = _weight_tile_ratios(
            weight,
            quant_block_size,
            weight_2d_tiles=weight_2d_tiles,
            is_fused_gate_up=is_fused_gate_up,
        )
        active = (maxima > 0) & (col_peak > 0)
        # Non-selected channels keep S_j = 1.0 so their pre-quantization values are unscaled
        # (note: NVFP4 also applies a per-tensor global FP32 scale before E4M3 block scales).
        factor = torch.ones_like(current_factor, device=weight.device, dtype=torch.float32)
        masked_count = 0
        if active.any().item():
            if x_ratios is not None:
                if x_ratios.numel() != maxima.numel():
                    raise ValueError("x_ratios width must match maxima")
                _block_medians(maxima, quant_block_size)
                x_ratio = x_ratios.to(device=weight.device, dtype=torch.float64)
            else:
                x_base = _block_medians(maxima, quant_block_size).clamp_min(1e-12)
                x_ratio = maxima / x_base
            outlier_mask = active & (x_ratio >= float(sparse_channel_ratio))
            if min_channel_occupancy is not None and occupancy is not None:
                occ = occupancy.to(device=weight.device, dtype=torch.float64)
                outlier_mask = outlier_mask & (occ >= float(min_channel_occupancy))
            masked_count = int(outlier_mask.sum().item())
            if masked_count > 0:
                raw = (x_ratio[outlier_mask].pow(alpha) / w_ratio[outlier_mask].pow(1.0 - alpha)).clamp_min(
                    1.0
                )
                if power_of_two:
                    raw = torch.exp2(torch.round(torch.log2(raw)))
                factor[outlier_mask] = raw.float()
        # Channels with zero observed activation stat retain their currently installed factor.
        zero_stat = maxima == 0
        if zero_stat.any().item():
            factor[zero_stat] = current_factor.to(device=weight.device)[zero_stat]
        out = factor.cpu()
        if return_diagnostics:
            cur_cpu = current_factor.detach().cpu().double()
            drift = torch.log2(out.double() / cur_cpu).abs().max().item() if out.numel() else 0.0
            non_id = int((out != 1.0).sum().item())
            return out, {
                "masked_channels": masked_count,
                "non_identity_channels": non_id,
                "max_factor_log2_drift": float(drift),
            }
        return out

    weight_maxima = weight.abs().amax(0).double()
    active = (maxima > 0) & (weight_maxima > 0)
    # Channels unseen in the fit window retain their current smoothing factor.
    factor = current_factor.to(device=weight.device).clone()
    # Evaluate in FP64 before rounding the final S to checkpoint precision.
    raw = maxima[active].pow(alpha) / weight_maxima[active].pow(1 - alpha)
    if power_of_two:
        raw = torch.exp2(torch.round(torch.log2(raw)))
    factor[active] = raw.float()
    return factor.cpu()


class _NonfiniteProjection(ValueError):
    """An unusable transform can be rejected without masking backend exceptions."""


def _measure_output_relative_l2(fprop, x, weight, smoothing_factor, reference, reference_norm):
    """Run one projection configuration and measure relative L2 against its BF16 reference."""
    activation, transformed_weight = (
        (x, weight)
        if smoothing_factor is None
        else (smooth_input(x, smoothing_factor), smooth_weight(weight, smoothing_factor))
    )
    if not torch.isfinite(activation).all().item() or not torch.isfinite(transformed_weight).all().item():
        raise _NonfiniteProjection("SmoothQuant transformed operands exceed the BF16 range")
    output = fprop(activation, transformed_weight)
    if (
        not isinstance(output, torch.Tensor)
        or output.shape != reference.shape
        or output.dtype != torch.bfloat16
        or output.device != reference.device
    ):
        raise ValueError("Quantized FPROP must return the paired BF16 output matrix")
    relative_l2 = torch.linalg.vector_norm(output.double() - reference.double()).item() / reference_norm
    if not math.isfinite(relative_l2):
        raise _NonfiniteProjection("Nonfinite held-out quantized FPROP error")
    return relative_l2


@torch.no_grad()
def prepare_smoothquant_candidate(
    weights,
    samples,
    current_smoothing_factors,
    config,
    *,
    fprop=None,
    allow_layer_expansion=False,
    fit_indices=None,
    eval_indices=None,
    precision=None,
):
    """Measure a new overlay against direct low precision, or a refresh against the active S.

    Both comparisons use the same BF16 reference and require a strict held-out
    gain. First activation also requires an outlier in the authorized base scope.
    """
    if config.discovery_only:
        return {}, outlier_report(samples, config, precision=precision)
    if (
        not isinstance(weights, Mapping)
        or not weights
        or not isinstance(samples, Mapping)
        or (set(weights) != set(samples))
    ):
        raise ValueError("Calibration samples and weights must cover the same nonempty scope")
    _check_names(weights)
    if type(allow_layer_expansion) is not bool:
        raise ValueError("allow_layer_expansion must be boolean")
    if (
        not isinstance(current_smoothing_factors, dict)
        or not current_smoothing_factors.keys() <= weights.keys()
    ):
        raise ValueError("Active smoothing factors must name a subset of the supplied calibration scope")
    if not allow_layer_expansion and current_smoothing_factors.keys() != weights.keys():
        raise ValueError("Active smoothing factors must cover the entire supplied calibration scope")
    smoothing_factor_digest(current_smoothing_factors)
    if fprop is None:
        from qorerl.recipes.te_mxfp8 import native_mxfp8_linear

        fprop = native_mxfp8_linear
    smoothing_factors, evidence = {}, []
    power_of_two = getattr(config, "factor_mode", "continuous") == "power_of_two"
    sparse_ratio = getattr(config, "sparse_channel_ratio", None)
    min_occ = getattr(config, "min_channel_occupancy", None)
    block_size = resolve_quant_block_size(config, precision) if sparse_ratio is not None else 16
    weight_2d_tiles = precision != "mxfp8"
    for name, maxima, heldout, event in activation_windows(
        samples,
        config,
        explicit_targets=current_smoothing_factors.keys(),
        fit_indices=fit_indices,
        eval_indices=eval_indices,
        precision=precision,
    ):
        activating = name not in current_smoothing_factors
        event["action"] = "activate" if activating else "refresh"
        if activating:
            event.update(
                direct_low_precision_relative_l2=None,
                max_activation_relative_l2=config.max_activation_relative_l2,
            )
        evidence.append(event)
        if event["status"] != "discovered":
            continue
        weight = weights[name]
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2 or weight.dtype != torch.bfloat16:
            raise ValueError(f"Expected canonical BF16 weight matrix for {name}")
        weight = weight.detach()
        if not weight.numel() or heldout.shape[1] != weight.shape[1] or heldout.device != weight.device:
            raise ValueError(f"Calibration requires matching input width and device for {name}")
        current_factor = (
            torch.ones(weight.shape[1], dtype=torch.float32, device="cpu")
            if activating
            else current_smoothing_factors[name]
        )
        if current_factor.shape != (weight.shape[1],):
            raise ValueError(f"Active smoothing factor width mismatch for {name}")
        if not torch.isfinite(weight).all().item():
            raise ValueError(f"Nonfinite calibration weight for {name}")
        with torch.autocast(heldout.device.type, enabled=False):
            reference = F.linear(heldout, weight)
            norm = torch.linalg.vector_norm(reference.double()).item()
            if not math.isfinite(norm):
                raise ValueError(f"Nonfinite held-out BF16 reference on {name}")
            if norm == 0:
                event.update(status="insufficient_signal", reason="zero_heldout_reference")
                continue
            if activating:
                try:
                    current_relative_l2 = _measure_output_relative_l2(
                        fprop, heldout, weight, None, reference, norm
                    )
                except _NonfiniteProjection as exc:
                    event.update(status="invalid_candidate", reason=f"Direct low precision: {exc}")
                    continue
                event["direct_low_precision_relative_l2"] = current_relative_l2
            else:
                current_relative_l2 = _measure_output_relative_l2(
                    fprop, heldout, weight, current_factor, reference, norm
                )
            event["current_relative_l2"] = current_relative_l2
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
                config.alpha,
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
                candidate_factor, fit_diag = fit_out
                event.update(fit_diag)
            else:
                candidate_factor = fit_out
            if not torch.isfinite(candidate_factor).all().item() or not (candidate_factor > 0).all().item():
                event.update(status="invalid_candidate", reason="scale_outside_positive_fp32_range")
                continue
            try:
                candidate_relative_l2 = _measure_output_relative_l2(
                    fprop, heldout, weight, candidate_factor, reference, norm
                )
            except _NonfiniteProjection as exc:
                event.update(status="invalid_candidate", reason=str(exc))
                continue
        event["candidate_relative_l2"] = candidate_relative_l2
        improvement = (
            (current_relative_l2 - candidate_relative_l2) / current_relative_l2
            if current_relative_l2 > 0
            else None
        )
        event["relative_improvement"] = improvement
        if (
            candidate_relative_l2 >= current_relative_l2
            or improvement < config.min_relative_improvement
            or torch.equal(candidate_factor, current_factor)
        ):
            event["status"] = "no_gain"
            continue
        if (
            activating
            and config.max_activation_relative_l2 is not None
            and candidate_relative_l2 > config.max_activation_relative_l2
        ):
            event.update(status="activation_cost_exceeded", reason="above_max_activation_relative_l2")
            continue
        event["status"] = "proposed"
        smoothing_factors[name] = candidate_factor
    return smoothing_factors, evidence


def apply_smoothquant_candidate(state, smoothing_factors):
    """Merge approved factors into the active mapping after validating the complete transform."""
    if not state.spec.uses_smoothquant:
        raise ValueError("Installing smoothing factors requires the SmoothQuant recipe")
    if (
        not isinstance(smoothing_factors, dict)
        or not smoothing_factors
        or not smoothing_factors.keys() <= state.targets.keys()
    ):
        raise ValueError("A SmoothQuant candidate must name at least one eligible installed target")
    state.install_smoothing_factors(state.smoothing_factors | smoothing_factors)


def prepare_candidate(cfg, state, installation, samples):
    """Return a portable proposal and evidence for the live learner's projection kernel."""
    smoothing_factors, evidence = prepare_smoothquant_candidate(
        {name: installation.weights[name] for name in samples},
        samples,
        state.smoothing_factors,
        cfg.calibration,
        fprop=installation.linear,
        allow_layer_expansion=state.spec.allow_layer_expansion,
        precision=getattr(state.spec, "precision", None),
    )
    if not smoothing_factors:
        return None, evidence
    artifact = make_smoothing_artifact(
        smoothing_factors, model=cfg.model, model_revision=cfg.model_revision, recipe_id=state.spec.identity
    )
    return artifact, evidence


def prepare_model_candidate(cfg, state, installation, replay, *, force_refresh=False):
    """Fit from the canonical model and qualify the complete combination by logits."""
    from qorerl.recipes.smoothquant_model import prepare_candidate

    return prepare_candidate(cfg, state, installation, replay, force_refresh=force_refresh)


def apply_candidate(cfg, state, artifact, *, initial=False):
    """Check the artifact against the installed recipe and apply its per-target changes."""
    recipe = state.spec
    recipe_id = recipe.identity
    if initial and recipe.allow_layer_expansion and isinstance(artifact, dict):
        # A fixed offline fit may seed an expanding run with the same initial layers.
        fixed_recipe_id = replace(recipe, allow_layer_expansion=False).identity
        if artifact.get("recipe_id") == fixed_recipe_id:
            recipe_id = fixed_recipe_id
    smoothing_factors = parse_smoothing_artifact(
        artifact,
        model=cfg.model,
        model_revision=cfg.model_revision,
        recipe_id=recipe_id,
        targets=state.targets,
    )
    if initial:
        initial_layers = recipe.layers if recipe.smoothquant_layers is None else recipe.smoothquant_layers
        if initial_layers is not None and smoothing_factors.keys() - {
            mlp_projection_name(i, proj)
            for i in initial_layers
            for proj in recipe.projections_for_layer(i)
        }:
            raise ValueError("Startup artifact names a layer outside the initial SmoothQuant targets")
    apply_smoothquant_candidate(state, smoothing_factors)
