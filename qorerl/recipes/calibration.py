"""Configuration and activation observation for recipe calibration."""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import SimpleNamespace

import torch


class NonfiniteLogits(ValueError):
    """A numerical replay failure, distinct from an execution/backend exception."""


@dataclass
class CandidatePreparation:
    """Recipe payload and evidence, including an optional joint model comparison."""

    candidate: dict | None
    evidence: list
    comparison: dict | None = None


@dataclass(frozen=True)
class CalibrationConfig:
    refresh_every_optimizer_steps: int = 20
    first_refresh_optimizer_steps: int | None = None
    approval: str = "manual"
    discover_outliers: bool = True
    discovery_only: bool = False
    outlier_threshold: float = 4.0
    alpha: float = 0.5
    alpha_candidates: tuple[float, ...] | None = None
    max_rows: int = 128
    max_rows_per_group: int | None = None
    max_seq_len: int | None = None
    min_relative_improvement: float = 0.0
    initial_artifact: str | None = None
    max_activation_relative_l2: float | None = None
    evaluation_scope: str = "local"
    logits_metric: str = "kl"
    max_logits_relative_l2: float | None = None
    max_logits_kl: float | None = None
    max_logits_relative_l2_regression: float | None = None
    sampling_strategy: str = "prefix"
    position_sampling: str = "contiguous"
    candidate_strategy: str = "all"
    factor_mode: str = "continuous"
    compare_local: bool = False
    max_singleton_layers: int | None = None
    evaluate_all_heldout: bool = False
    cache_prefix_activations: bool = True
    frozen_probe_max_rows: int = 0
    include_all_fitted: bool = True
    include_fc1_fitted: bool = False
    min_select_group_improve_fraction: float = 0.0
    min_factor_log2_drift: float = 0.0
    two_stage_refine_top_layers: int | None = None
    drift_trigger_kl_ratio: float | None = None
    drift_trigger_metric_ratio: float | None = None
    activation_quantile: float | None = None
    sparse_channel_ratio: float | None = None
    quant_block_size: int | None = None
    min_channel_occupancy: float | None = None
    candidate_projections: tuple[str, ...] | None = None

    def __post_init__(self):
        if self.evaluation_scope not in ("local", "model_logits"):
            raise ValueError("evaluation_scope must be local or model_logits")
        if self.logits_metric not in ("kl", "relative_l2"):
            raise ValueError("logits_metric must be kl or relative_l2")
        if self.sampling_strategy not in ("prefix", "balanced"):
            raise ValueError("sampling_strategy must be prefix or balanced")
        if self.position_sampling not in ("contiguous", "strided"):
            raise ValueError("position_sampling must be contiguous or strided")
        if self.candidate_strategy not in ("all", "selective"):
            raise ValueError("candidate_strategy must be all or selective")
        if self.factor_mode not in ("continuous", "power_of_two", "both"):
            raise ValueError("factor_mode must be continuous, power_of_two, or both")
        if type(self.compare_local) is not bool:
            raise ValueError("compare_local must be boolean")
        if type(self.evaluate_all_heldout) is not bool:
            raise ValueError("evaluate_all_heldout must be boolean")
        if type(self.cache_prefix_activations) is not bool:
            raise ValueError("cache_prefix_activations must be boolean")
        if type(self.include_all_fitted) is not bool:
            raise ValueError("include_all_fitted must be boolean")
        if type(self.include_fc1_fitted) is not bool:
            raise ValueError("include_fc1_fitted must be boolean")
        if self.activation_quantile is not None and (
            type(self.activation_quantile) not in (int, float)
            or not math.isfinite(self.activation_quantile)
            or not 0.0 < self.activation_quantile <= 1.0
        ):
            raise ValueError("activation_quantile must be a finite number in (0, 1] or None")
        if self.sparse_channel_ratio is not None and (
            type(self.sparse_channel_ratio) not in (int, float)
            or not math.isfinite(self.sparse_channel_ratio)
            or self.sparse_channel_ratio < 1.0
        ):
            raise ValueError("sparse_channel_ratio must be a finite number >= 1.0 or None")
        if self.quant_block_size is not None and (
            type(self.quant_block_size) is not int or self.quant_block_size < 2
        ):
            raise ValueError("quant_block_size must be an integer >= 2 or None")
        if self.min_channel_occupancy is not None and (
            type(self.min_channel_occupancy) not in (int, float)
            or not math.isfinite(self.min_channel_occupancy)
            or not 0.0 < self.min_channel_occupancy <= 1.0
        ):
            raise ValueError("min_channel_occupancy must be a finite number in (0, 1] or None")
        if (
            type(self.min_select_group_improve_fraction) not in (int, float)
            or not math.isfinite(self.min_select_group_improve_fraction)
            or not 0 <= self.min_select_group_improve_fraction <= 1
        ):
            raise ValueError("min_select_group_improve_fraction must be a finite number in [0, 1]")
        if self.max_singleton_layers is not None and (
            type(self.max_singleton_layers) is not int or self.max_singleton_layers < 0
        ):
            raise ValueError("max_singleton_layers must be a nonnegative integer or None")
        if (
            self.max_singleton_layers == 0
            and not self.include_all_fitted
            and not self.include_fc1_fitted
        ):
            raise ValueError(
                "max_singleton_layers=0 requires include_all_fitted or include_fc1_fitted"
            )
        if self.candidate_projections is not None:
            if isinstance(self.candidate_projections, list):
                object.__setattr__(self, "candidate_projections", tuple(self.candidate_projections))
            if (
                not isinstance(self.candidate_projections, tuple)
                or not self.candidate_projections
                or any(
                    p not in ("gate_up_proj", "down_proj") for p in self.candidate_projections
                )
                or len(set(self.candidate_projections)) != len(self.candidate_projections)
            ):
                raise ValueError(
                    "candidate_projections must be a nonempty sequence of distinct projections in "
                    "('gate_up_proj', 'down_proj')"
                )
            if self.include_fc1_fitted and "gate_up_proj" not in self.candidate_projections:
                raise ValueError(
                    "include_fc1_fitted=True requires 'gate_up_proj' in candidate_projections"
                )
        if self.max_rows_per_group is not None and (
            type(self.max_rows_per_group) is not int or self.max_rows_per_group < 1
        ):
            raise ValueError("max_rows_per_group must be a positive integer or None")
        if self.max_seq_len is not None and (type(self.max_seq_len) is not int or self.max_seq_len < 2):
            raise ValueError("max_seq_len must be an integer >= 2 or None")
        if (
            type(self.min_factor_log2_drift) not in (int, float)
            or not math.isfinite(self.min_factor_log2_drift)
            or self.min_factor_log2_drift < 0
        ):
            raise ValueError("min_factor_log2_drift must be a finite nonnegative number")
        if self.two_stage_refine_top_layers is not None and (
            type(self.two_stage_refine_top_layers) is not int or self.two_stage_refine_top_layers < 1
        ):
            raise ValueError("two_stage_refine_top_layers must be a positive integer or None")
        if self.drift_trigger_kl_ratio is not None and (
            type(self.drift_trigger_kl_ratio) not in (int, float)
            or not math.isfinite(self.drift_trigger_kl_ratio)
            or self.drift_trigger_kl_ratio < 1.0
        ):
            raise ValueError("drift_trigger_kl_ratio must be a finite number >= 1.0 or None")
        if self.drift_trigger_metric_ratio is not None and (
            type(self.drift_trigger_metric_ratio) not in (int, float)
            or not math.isfinite(self.drift_trigger_metric_ratio)
            or self.drift_trigger_metric_ratio < 1.0
        ):
            raise ValueError("drift_trigger_metric_ratio must be a finite number >= 1.0 or None")
        if type(self.frozen_probe_max_rows) is not int or self.frozen_probe_max_rows < 0:
            raise ValueError("frozen_probe_max_rows must be a nonnegative integer")
        if self.alpha_candidates is not None:
            if isinstance(self.alpha_candidates, list):
                object.__setattr__(self, "alpha_candidates", tuple(self.alpha_candidates))
            if (
                not isinstance(self.alpha_candidates, tuple)
                or not self.alpha_candidates
                or any(
                    type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
                    for v in self.alpha_candidates
                )
            ):
                raise ValueError("alpha_candidates must be a nonempty sequence of numbers in [0, 1]")
            normalized = tuple(float(v) for v in self.alpha_candidates)
            if len(set(normalized)) != len(normalized):
                raise ValueError("alpha_candidates must not contain duplicate values")
            object.__setattr__(self, "alpha_candidates", normalized)
        if self.evaluation_scope == "model_logits" and self.discovery_only:
            raise ValueError("model_logits requires candidate evaluation, not discovery_only")
        if self.evaluation_scope != "model_logits":
            if self.logits_metric != "kl":
                raise ValueError("logits_metric applies to model_logits evaluation")
            if self.candidate_strategy != "all":
                raise ValueError("selective candidate_strategy requires model_logits evaluation")
            if self.factor_mode == "both":
                raise ValueError("factor_mode='both' requires model_logits evaluation")
            if self.compare_local:
                raise ValueError("compare_local requires model_logits evaluation")
            if not self.cache_prefix_activations:
                raise ValueError("cache_prefix_activations applies to model_logits evaluation")
            if self.alpha_candidates is not None:
                raise ValueError("alpha_candidates requires model_logits evaluation")
            if self.frozen_probe_max_rows > 0:
                raise ValueError("frozen_probe_max_rows requires model_logits evaluation")
            if not self.include_all_fitted:
                raise ValueError("include_all_fitted applies to selective model_logits evaluation")
            if self.include_fc1_fitted:
                raise ValueError("include_fc1_fitted requires selective model_logits evaluation")
            if self.min_select_group_improve_fraction > 0:
                raise ValueError(
                    "min_select_group_improve_fraction requires selective model_logits evaluation"
                )
            if self.min_factor_log2_drift > 0:
                raise ValueError("min_factor_log2_drift requires selective model_logits evaluation")
            if self.two_stage_refine_top_layers is not None:
                raise ValueError("two_stage_refine_top_layers requires selective model_logits evaluation")
            if self.drift_trigger_kl_ratio is not None:
                raise ValueError("drift_trigger_kl_ratio requires model_logits evaluation")
            if self.candidate_projections is not None:
                raise ValueError("candidate_projections requires model_logits evaluation")
        if self.drift_trigger_kl_ratio is not None and self.frozen_probe_max_rows == 0:
            raise ValueError("drift_trigger_kl_ratio requires frozen_probe_max_rows > 0")
        if self.factor_mode == "both" and self.candidate_strategy != "selective":
            raise ValueError("factor_mode='both' requires selective candidate_strategy")
        if self.alpha_candidates is not None and self.candidate_strategy != "selective":
            raise ValueError("alpha_candidates requires selective candidate_strategy")
        if not self.include_all_fitted and self.candidate_strategy != "selective":
            raise ValueError("include_all_fitted=False requires selective candidate_strategy")
        if self.include_fc1_fitted and self.candidate_strategy != "selective":
            raise ValueError("include_fc1_fitted=True requires selective candidate_strategy")
        if self.min_select_group_improve_fraction > 0 and self.candidate_strategy != "selective":
            raise ValueError("min_select_group_improve_fraction requires selective candidate_strategy")
        if self.min_factor_log2_drift > 0 and self.candidate_strategy != "selective":
            raise ValueError("min_factor_log2_drift requires selective candidate_strategy")
        if self.two_stage_refine_top_layers is not None and self.candidate_strategy != "selective":
            raise ValueError("two_stage_refine_top_layers requires selective candidate_strategy")
        if self.max_singleton_layers is not None and self.candidate_strategy != "selective":
            raise ValueError("max_singleton_layers requires selective candidate_strategy")
        if self.evaluate_all_heldout and self.candidate_strategy != "selective":
            raise ValueError("evaluate_all_heldout requires selective candidate_strategy")
        if self.evaluation_scope == "model_logits" and self.max_activation_relative_l2 is not None:
            raise ValueError(
                "model_logits uses max_logits_relative_l2 or max_logits_kl, not max_activation_relative_l2"
            )
        if self.evaluation_scope == "local" and self.max_logits_relative_l2 is not None:
            raise ValueError("max_logits_relative_l2 requires model_logits evaluation")
        if self.evaluation_scope == "local" and self.max_logits_kl is not None:
            raise ValueError("max_logits_kl requires model_logits evaluation")
        if self.evaluation_scope == "local" and self.max_logits_relative_l2_regression is not None:
            raise ValueError("max_logits_relative_l2_regression requires model_logits evaluation")
        if type(self.refresh_every_optimizer_steps) is not int or self.refresh_every_optimizer_steps < 0:
            raise ValueError("refresh_every_optimizer_steps must be a nonnegative integer")
        if self.first_refresh_optimizer_steps is not None:
            if (
                type(self.first_refresh_optimizer_steps) is not int
                or self.first_refresh_optimizer_steps < 1
            ):
                raise ValueError("first_refresh_optimizer_steps must be a positive integer or None")
            if not self.refresh_every_optimizer_steps:
                raise ValueError(
                    "first_refresh_optimizer_steps requires refresh_every_optimizer_steps > 0"
                )
            if self.first_refresh_optimizer_steps > self.refresh_every_optimizer_steps:
                raise ValueError(
                    "first_refresh_optimizer_steps must be <= refresh_every_optimizer_steps"
                )
        if self.initial_artifact is not None and (
            not isinstance(self.initial_artifact, str) or not self.initial_artifact.strip()
        ):
            raise ValueError("initial_artifact must be a nonempty JSON file path")
        if not self.refresh_every_optimizer_steps and self.initial_artifact is None:
            raise ValueError("A zero refresh interval requires an external initial_artifact")
        if self.approval not in ("manual", "auto"):
            raise ValueError("approval must be manual or auto")
        if type(self.discover_outliers) is not bool or type(self.discovery_only) is not bool:
            raise ValueError("discover_outliers and discovery_only must be boolean")
        if self.discovery_only and (not self.discover_outliers or self.initial_artifact is not None):
            raise ValueError("discovery_only requires outlier discovery without an external artifact")
        min_rows = 1 if self.discovery_only else (3 if self.candidate_strategy == "selective" else 2)
        if type(self.max_rows) is not int or self.max_rows < min_rows:
            raise ValueError(
                f"max_rows must be an integer >= {min_rows} for the requested calibration split"
            )
        for field in ("alpha", "min_relative_improvement", "outlier_threshold"):
            value = getattr(self, field)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{field} must be a finite number")
        if not 0 <= self.alpha <= 1 or not 0 <= self.min_relative_improvement <= 1:
            raise ValueError("alpha and min_relative_improvement must be in [0, 1]")
        if self.outlier_threshold < 1:
            raise ValueError("outlier_threshold must be >= 1 for the channel peak-to-mean ratio")
        bound = self.max_activation_relative_l2
        if bound is not None and (type(bound) not in (int, float) or not math.isfinite(bound) or bound < 0):
            raise ValueError("max_activation_relative_l2 must be a finite nonnegative number or None")
        bound = self.max_logits_relative_l2
        if bound is not None and (type(bound) not in (int, float) or not math.isfinite(bound) or bound < 0):
            raise ValueError("max_logits_relative_l2 must be a finite nonnegative number or None")
        bound = self.max_logits_kl
        if bound is not None and (type(bound) not in (int, float) or not math.isfinite(bound) or bound < 0):
            raise ValueError("max_logits_kl must be a finite nonnegative number or None")
        bound = self.max_logits_relative_l2_regression
        if bound is not None and (type(bound) not in (int, float) or not math.isfinite(bound) or bound < 0):
            raise ValueError("max_logits_relative_l2_regression must be a finite nonnegative number or None")

    @classmethod
    def from_dict(cls, options):
        if isinstance(options, dict) and "scale_artifact" in options:
            if "initial_artifact" in options:
                raise ValueError("Specify initial_artifact only once")
            options = options.copy()
            options["initial_artifact"] = options.pop("scale_artifact")
        if not isinstance(options, dict) or set(options) - set(cls.__dataclass_fields__):
            raise ValueError("Unsupported calibration configuration or fields")
        return cls(**options)


_PRECISION_BLOCK_SIZES = {"nvfp4": 16, "mxfp8": 32}


def resolve_quant_block_size(config, precision: str | None = None) -> int:
    """Resolve and validate micro-block width against the active quantization format (NVFP4=16, MXFP8=32)."""
    configured = getattr(config, "quant_block_size", None) if config is not None else None
    expected = _PRECISION_BLOCK_SIZES.get(precision) if isinstance(precision, str) else None
    if configured is not None:
        if type(configured) is not int or configured < 2:
            raise ValueError("quant_block_size must be an integer >= 2")
        if expected is not None and configured != expected:
            raise ValueError(
                f"quant_block_size={configured} does not match {precision.upper()} block size {expected}"
            )
        return configured
    return expected if expected is not None else 16


def block_medians(vec: torch.Tensor, block_size: int) -> torch.Tensor:
    """Compute per-microblock channel median baseline, rejecting non-divisible widths."""
    width = vec.numel()
    if type(block_size) is not int or block_size < 2:
        raise ValueError(f"block_size must be an integer >= 2, got {block_size!r}")
    if width < block_size or width % block_size != 0:
        raise ValueError(
            f"Channel width {width} is not divisible by quantization block_size {block_size}"
        )
    blocks = vec.reshape(-1, block_size)
    return blocks.median(dim=-1, keepdim=True).values.expand_as(blocks).reshape(width)


def channel_activation_stat(rows: torch.Tensor, quantile: float | None = None) -> torch.Tensor:
    """Compute per-channel activation amplitude across tokens (amax or tail-robust quantile)."""
    abs_rows = rows.abs().double()
    if quantile is None or quantile >= 1.0 or len(abs_rows) < 2:
        return abs_rows.amax(0)
    return torch.quantile(abs_rows, float(quantile), dim=0)


def channel_block_ratios(
    rows: torch.Tensor, block_size: int, quantile: float | None = None
) -> torch.Tensor:
    """Compute per-token 1D micro-block ratios first, then aggregate across tokens (amax or quantile)."""
    width = rows.shape[1]
    if type(block_size) is not int or block_size < 2 or width < block_size or width % block_size != 0:
        raise ValueError(
            f"Channel width {width} is not divisible by quantization block_size {block_size}"
        )
    if len(rows) == 0:
        return torch.zeros(width, dtype=torch.float64, device=rows.device)
    abs_rows = rows.abs().double().reshape(len(rows), width // block_size, block_size)
    med = abs_rows.median(dim=-1, keepdim=True).values.clamp_min(1e-12)
    token_ratios = (abs_rows / med).reshape(len(rows), width)
    if quantile is None or quantile >= 1.0 or len(token_ratios) < 2:
        return token_ratios.amax(0)
    return torch.quantile(token_ratios, float(quantile), dim=0)


def channel_block_occupancy(
    rows: torch.Tensor, block_size: int, ratio_threshold: float
) -> torch.Tensor:
    """Fraction of fit positions where each channel dominates its 1D activation micro-block median."""
    width = rows.shape[1]
    if type(block_size) is not int or block_size < 2 or width < block_size or width % block_size != 0:
        raise ValueError(
            f"Channel width {width} is not divisible by quantization block_size {block_size}"
        )
    if len(rows) == 0:
        return torch.zeros(width, dtype=torch.float64, device=rows.device)
    abs_rows = rows.abs().double().reshape(len(rows), width // block_size, block_size)
    med = abs_rows.median(dim=-1, keepdim=True).values.clamp_min(1e-12)
    dominant = (abs_rows > 0) & ((abs_rows / med) >= float(ratio_threshold))
    return dominant.double().mean(dim=0).reshape(width)


def activation_windows(
    samples,
    config,
    *,
    explicit_targets=None,
    fit_indices=None,
    eval_indices=None,
    precision: str | None = None,
):
    """Yield per-channel maxima, held-out rows, and discovery evidence for each observed module.

    With outlier screening disabled, explicit targets bypass the threshold.
    Other targets must still qualify through the observed fit rows.
    """
    if not isinstance(samples, Mapping) or not samples:
        raise ValueError("Outlier reporting requires named activation samples")
    if any(not isinstance(name, str) or not name.strip() for name in samples):
        raise ValueError("Activation samples must have nonempty module names")
    if (fit_indices is None) != (eval_indices is None):
        raise ValueError("Supply both fit_indices and eval_indices or neither")
    sparse_ratio = getattr(config, "sparse_channel_ratio", None)
    block_size = resolve_quant_block_size(config, precision) if sparse_ratio is not None else None
    for name in sorted(samples):
        x = samples[name]
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] == 0:
            raise ValueError(f"Expected BF16 activation matrix with nonempty channel dimension for {name}")
        rows = x[: config.max_rows].detach()
        if not torch.isfinite(rows).all().item():
            raise ValueError(f"Nonfinite calibration activation rows for {name}")
        if fit_indices is not None:
            fit = rows[fit_indices]
            heldout = rows[eval_indices]
            fit_rows = len(fit)
        else:
            fit_rows = len(rows) if config.discovery_only else len(rows) // 2
            fit, heldout = rows[:fit_rows], rows[fit_rows:]
        maxima = (
            channel_activation_stat(fit, getattr(config, "activation_quantile", None)) if len(fit) else None
        )
        require_outlier = config.discover_outliers or (
            explicit_targets is not None and name not in explicit_targets
        )
        score, block_score, max_occ, reason = None, None, None, None
        if maxima is None:
            status, reason = "insufficient_rows", "empty_fit_window"
        elif maxima.max().item() == 0:
            status, reason = "insufficient_signal", "all_zero_fit_window"
        else:
            if sparse_ratio is not None:
                x_ratio = channel_block_ratios(
                    fit, block_size, getattr(config, "activation_quantile", None)
                )
                occ = channel_block_occupancy(fit, block_size, sparse_ratio)
                max_occ = occ.max().item()
                min_occ = getattr(config, "min_channel_occupancy", None)
                if min_occ is not None:
                    eligible = (maxima > 0) & (occ >= float(min_occ))
                    block_score = (
                        float(x_ratio[eligible].max().item()) if eligible.any().item() else 0.0
                    )
                else:
                    block_score = float(x_ratio.max().item())
                score = block_score
            else:
                score = (maxima.max() / maxima.mean()).item()
            selected = not require_outlier or score >= config.outlier_threshold
            status = "discovered" if selected else "not_selected"
        event = {
            "target": name,
            "selection": "outlier" if require_outlier else "explicit",
            "outlier_score": score,
            "threshold": config.outlier_threshold,
            "alpha": config.alpha,
            "fit_rows": fit_rows,
            "heldout_rows": len(heldout),
            "status": status,
            "reason": reason,
            "current_relative_l2": None,
            "candidate_relative_l2": None,
            "relative_improvement": None,
        }
        if block_score is not None:
            event["block_outlier_score"] = block_score
        if max_occ is not None:
            event["max_channel_occupancy"] = max_occ
        yield (
            name,
            maxima,
            heldout,
            event,
        )


@torch.no_grad()
def outlier_report(samples, config, *, precision: str | None = None):
    """Score named BF16 [token, channel] activations without requiring model weights or a recipe.

    Discovery-only windows use all bounded rows. When a caller also plans to
    evaluate a candidate, the scorer reserves a disjoint held-out suffix.
    """
    return [event for _, _, _, event in activation_windows(samples, config, precision=precision)]


def discover(samples, config, *, precision: str | None = None):
    """Return the selected module names and scores for an activation window."""
    return {
        event["target"]: event["outlier_score"]
        for event in outlier_report(samples, config, precision=precision)
        if event["status"] == "discovered"
    }


_FC1_TARGET_RE = re.compile(r"model\.layers\.(\d+)\.mlp\.gate_up_proj\.weight$")


@torch.no_grad()
def discover_bf16_fc1_layers(
    samples,
    *,
    shield_outlier_threshold: float = 25.0,
    activation_quantile: float | None = 0.95,
    sparse_channel_ratio: float = 4.0,
    min_channel_occupancy: float = 0.5,
    precision: str | None = "nvfp4",
    quant_block_size: int | None = None,
    max_rows: int | None = None,
    max_shield_layers: int | None = None,
) -> tuple[list[int], list[dict]]:
    """Identify heavy persistent-outlier fc1 (gate_up_proj) layers for BF16 precision shielding.

    Uses the pure intra-microblock (1x16 NVFP4 / 1x32 MXFP8) per-token ratio aggregated at
    ``activation_quantile`` across tokens and filtered by ``min_channel_occupancy`` at
    ``sparse_channel_ratio``. Any ``down_proj`` samples in ``samples`` are ignored so SwiGLU
    post-gate zero-median artifacts never trigger false positives.
    """
    if not isinstance(samples, Mapping) or not samples:
        raise ValueError("BF16 fc1 discovery requires named activation samples")
    if (
        type(shield_outlier_threshold) not in (int, float)
        or not math.isfinite(shield_outlier_threshold)
        or shield_outlier_threshold < 1.0
    ):
        raise ValueError("shield_outlier_threshold must be a finite number >= 1.0")
    if activation_quantile is not None and (
        type(activation_quantile) not in (int, float)
        or not math.isfinite(activation_quantile)
        or not 0.0 < activation_quantile <= 1.0
    ):
        raise ValueError("activation_quantile must be a finite number in (0, 1] or None")
    if (
        type(sparse_channel_ratio) not in (int, float)
        or not math.isfinite(sparse_channel_ratio)
        or sparse_channel_ratio < 1.0
    ):
        raise ValueError("sparse_channel_ratio must be a finite number >= 1.0")
    if (
        type(min_channel_occupancy) not in (int, float)
        or not math.isfinite(min_channel_occupancy)
        or not 0.0 < min_channel_occupancy <= 1.0
    ):
        raise ValueError("min_channel_occupancy must be a finite number in (0, 1]")
    if max_rows is not None and (type(max_rows) is not int or max_rows < 1):
        raise ValueError("max_rows must be a positive integer or None")
    if max_shield_layers is not None and (type(max_shield_layers) is not int or max_shield_layers < 0):
        raise ValueError("max_shield_layers must be a nonnegative integer or None")

    block_cfg = SimpleNamespace(quant_block_size=quant_block_size)
    block_size = resolve_quant_block_size(block_cfg, precision)

    fc1_entries = []
    for name, tensor in samples.items():
        if not isinstance(name, str):
            raise ValueError("Activation samples must have string module names")
        match = _FC1_TARGET_RE.fullmatch(name)
        if match is not None:
            fc1_entries.append((int(match[1]), name, tensor))
    fc1_entries.sort(key=lambda item: item[0])

    diagnostics = []
    for layer_idx, name, x in fc1_entries:
        if (
            not isinstance(x, torch.Tensor)
            or x.ndim != 2
            or not x.is_floating_point()
            or x.shape[1] == 0
        ):
            raise ValueError(f"Expected 2D floating-point activation matrix for {name}")
        rows = x[:max_rows].detach() if max_rows is not None else x.detach()
        if not torch.isfinite(rows).all().item():
            raise ValueError(f"Nonfinite activation rows for {name}")
        if len(rows) == 0 or rows.abs().max().item() == 0:
            max_eligible_ratio = 0.0
            max_occ = 0.0
            persistent_count = 0
            extreme_count = 0
        else:
            maxima = channel_activation_stat(rows, activation_quantile)
            x_ratio = channel_block_ratios(rows, block_size, activation_quantile)
            occ = channel_block_occupancy(rows, block_size, sparse_channel_ratio)
            eligible = (maxima > 0) & (occ >= float(min_channel_occupancy))
            max_eligible_ratio = (
                float(x_ratio[eligible].max().item()) if eligible.any().item() else 0.0
            )
            max_occ = float(occ.max().item())
            persistent_count = int((eligible & (x_ratio >= float(sparse_channel_ratio))).sum().item())
            extreme_count = int(
                (eligible & (x_ratio >= float(shield_outlier_threshold))).sum().item()
            )
        diagnostics.append(
            {
                "layer": layer_idx,
                "target": name,
                "rows": len(rows),
                "quant_block_size": block_size,
                "max_eligible_block_ratio": max_eligible_ratio,
                "max_channel_occupancy": max_occ,
                "persistent_outlier_channels": persistent_count,
                "extreme_outlier_channels": extreme_count,
                "threshold": float(shield_outlier_threshold),
                "selected": False,
            }
        )

    qualified = [
        row for row in diagnostics if row["max_eligible_block_ratio"] >= float(shield_outlier_threshold)
    ]
    if max_shield_layers is not None and len(qualified) > max_shield_layers:
        qualified = sorted(
            qualified,
            key=lambda row: (-row["max_eligible_block_ratio"], row["layer"]),
        )[:max_shield_layers]
    selected_set = {row["layer"] for row in qualified}
    for row in diagnostics:
        row["selected"] = row["layer"] in selected_set
    return sorted(selected_set), diagnostics


def make_scale_artifact(scales, *, model, model_revision, recipe_id):
    """Compatibility entry point for offline tools using the original documented import."""
    from qorerl.recipes.smoothquant import make_smoothing_artifact

    return make_smoothing_artifact(scales, model=model, model_revision=model_revision, recipe_id=recipe_id)
