"""Read calibration evidence without replaying models or opening checkpoint payloads."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

MAX_BYTES = 16 * 1024 * 1024
_TARGET = re.compile(r"model\.layers\.(\d+)\.mlp\.(?:down_proj|gate_up_proj)(?:\.weight)?$")
_EVENTS = {"evaluated", "awaiting_review", "applied", "rejected", "imported"}


def read_json(path, warnings, *, limit=1024 * 1024):
    try:
        with Path(path).open("rb") as stream:
            raw = stream.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("file exceeds size limit")
        value = json.loads(raw)
        json.dumps(value, allow_nan=False)
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as exc:
        warnings.append(f"{path}: {type(exc).__name__}: could not read JSON object.")
        return {}


def read_events(path, warnings, *, tail=True):
    """Bound reads and defer the final uncommitted line of a live JSONL file."""
    path = Path(path)
    try:
        with path.open("rb") as stream:
            stream.seek(0, 2)
            size = stream.tell()
            if size > MAX_BYTES and not tail:
                warnings.append(f"{path}: exceeds 16 MiB; full validation requires a smaller run segment.")
                return []
            offset = max(0, size - MAX_BYTES)
            stream.seek(offset)
            if offset:
                stream.readline()
                warnings.append(f"{path}: showing recent tail; earlier evidence may be absent.")
            raw = stream.read(MAX_BYTES)
    except FileNotFoundError:
        return []
    except OSError as exc:
        warnings.append(f"{path}: {type(exc).__name__}.")
        return []
    lines = raw.split(b"\n")
    if lines[-1].strip() and not tail:
        warnings.append(f"{path}: final line is incomplete; validation requires a closed run.")
    result = []
    for index, line in enumerate(lines[:-1], 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
            json.dumps(value, allow_nan=False)
            if not isinstance(value, dict):
                raise ValueError("expected object")
            result.append(value)
        except (UnicodeError, ValueError, RecursionError):
            if len(warnings) < 50:
                warnings.append(f"{path}: invalid completed JSON at line {index}.")
    return result


def _number(value, *, integer=False):
    return (
        type(value) in ((int,) if integer else (int, float))
        and 0 <= value <= 2**53 - 1
        and math.isfinite(value)
    )


def _policy(value):
    if not isinstance(value, dict) or not _number(value.get("weight_version"), integer=True):
        raise ValueError("missing policy version")
    recipe = value.get("recipe_id")
    if not isinstance(recipe, str) or not 0 < len(recipe) <= 512:
        raise ValueError("missing recipe identity")
    return {"weight_version": value["weight_version"], "recipe_id": recipe}


def _evidence(row):
    if not isinstance(row, dict):
        raise ValueError("expected layer evidence")
    match = _TARGET.fullmatch(str(row.get("target", "")))
    if match is None or int(match[1]) >= 4096:
        raise ValueError("invalid layer target")
    result = {"target": row["target"], "layer": int(match[1])}
    for key in ("status", "reason", "action", "selection"):
        value = row.get(key)
        if value is not None and (not isinstance(value, str) or len(value) > 1000):
            raise ValueError(f"invalid {key}")
        result[key] = value
    if not result["status"]:
        raise ValueError("missing layer status")
    for key in (
        "outlier_score",
        "threshold",
        "alpha",
        "fit_rows",
        "heldout_rows",
        "current_relative_l2",
        "candidate_relative_l2",
        "direct_low_precision_relative_l2",
    ):
        value = row.get(key)
        if value is not None and not _number(value, integer=key.endswith("rows")):
            raise ValueError(f"invalid {key}")
        result[key] = value
    # Compute the comparison from the paired values; never turn missing data into zero.
    current_relative_l2, candidate_relative_l2 = (
        result["current_relative_l2"],
        result["candidate_relative_l2"],
    )
    result["relative_improvement"] = (
        (current_relative_l2 - candidate_relative_l2) / current_relative_l2
        if current_relative_l2 and candidate_relative_l2 is not None
        else None
    )
    for key in (
        "block_outlier_score",
        "max_channel_occupancy",
        "max_factor_log2_drift",
        "masked_channels",
        "non_identity_channels",
    ):
        if key in row and row[key] is not None:
            is_int = key.endswith("_channels")
            if not _number(row[key], integer=is_int):
                raise ValueError(f"invalid {key}")
            result[key] = row[key]
    return result


def _targets(targets):
    if (
        not isinstance(targets, list)
        or len(targets) > 4096
        or any(not isinstance(t, str) or not _TARGET.fullmatch(t) for t in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("invalid comparison targets")
    return list(targets)


def _coverage(value):
    if not isinstance(value, dict):
        raise ValueError("invalid coverage object")
    strategy = value.get("sampling_strategy")
    granularity = value.get("split_granularity")
    if strategy not in ("prefix", "balanced") or granularity not in (
        "prompt_group",
        "row",
        "insufficient",
    ):
        raise ValueError("invalid coverage sampling_strategy or split_granularity")
    result = {"sampling_strategy": strategy, "split_granularity": granularity}
    pos_sampling = value.get("position_sampling")
    if pos_sampling is not None:
        if pos_sampling not in ("contiguous", "strided"):
            raise ValueError("invalid coverage position_sampling")
        result["position_sampling"] = pos_sampling
    pos_span = value.get("position_span_max")
    if pos_span is not None:
        if not _number(pos_span, integer=True):
            raise ValueError("invalid coverage position_span_max")
        result["position_span_max"] = pos_span
    for key in (
        "prompt_groups",
        "fit_prompt_rows",
        "fit_response_rows",
        "select_prompt_rows",
        "select_response_rows",
        "select_rows",
        "heldout_prompt_rows",
        "heldout_response_rows",
    ):
        item = value.get(key)
        if not _number(item, integer=True):
            raise ValueError(f"invalid coverage {key}")
        result[key] = item
    return result


def _candidate_record(row, *, metric="relative_l2"):
    if not isinstance(row, dict):
        raise ValueError("invalid candidate record")
    label = row.get("label")
    kind = row.get("kind")
    mode = row.get("factor_mode")
    status = row.get("status")
    selected = row.get("selected")
    if (
        not isinstance(label, str)
        or not 0 < len(label) <= 256
        or kind not in (
            "single_layer",
            "positive_subset",
            "all_layers",
            "projection_subset",
            "reset_identity",
        )
        or mode not in ("continuous", "power_of_two")
        or status not in ("evaluated", "invalid_candidate")
        or type(selected) is not bool
    ):
        raise ValueError("invalid candidate record metadata")
    record = {
        "label": label,
        "kind": kind,
        "factor_mode": mode,
        "targets": _targets(row.get("targets")),
        "status": status,
        "select_relative_l2": None,
        "select_kl": None,
        "heldout_relative_l2": None,
        "heldout_kl": None,
        "selected": selected,
    }
    if "alpha" in row and row["alpha"] is not None:
        if not _number(row["alpha"]) or row["alpha"] > 1:
            raise ValueError("invalid candidate alpha")
        record["alpha"] = float(row["alpha"])
    if "select_group_improve_fraction" in row and row["select_group_improve_fraction"] is not None:
        if not _number(row["select_group_improve_fraction"]) or row["select_group_improve_fraction"] > 1:
            raise ValueError("invalid candidate select_group_improve_fraction")
        record["select_group_improve_fraction"] = float(row["select_group_improve_fraction"])
    if not record["targets"]:
        raise ValueError("candidate record requires nonempty targets")
    for key in ("select_relative_l2", "select_kl", "heldout_relative_l2", "heldout_kl"):
        item = row.get(key)
        if item is not None and not _number(item):
            raise ValueError(f"invalid candidate {key}")
        record[key] = item
    select_key = "select_kl" if metric == "kl" else "select_relative_l2"
    heldout_key = "heldout_kl" if metric == "kl" else "heldout_relative_l2"
    if status == "evaluated" and (
        record[select_key] is None
        or (selected and record[heldout_key] is None)
    ):
        raise ValueError("evaluated candidate record requires select score (and held-out when selected)")
    return record


def _local_shadow(value, current_heldout, current_kl=None):
    if not isinstance(value, dict) or value.get("activation_source") != "live_recipe":
        raise ValueError("invalid local_shadow activation_source")
    status = value.get("status")
    if status not in ("proposed", "no_gain", "invalid_candidate"):
        raise ValueError("invalid local_shadow status")
    layers = value.get("layers")
    if not isinstance(layers, list) or len(layers) > 4096:
        raise ValueError("invalid local_shadow layers")
    parsed_layers = [_evidence(item) for item in layers]
    if len({item["target"] for item in parsed_layers}) != len(parsed_layers):
        raise ValueError("duplicate local_shadow layer evidence")
    result = {
        "activation_source": "live_recipe",
        "status": status,
        "targets": _targets(value.get("targets")),
        "select_relative_l2": None,
        "select_kl": None,
        "heldout_relative_l2": None,
        "heldout_kl": None,
        "relative_improvement": None,
        "kl_relative_improvement": None,
        "layers": parsed_layers,
    }
    for key in ("select_relative_l2", "select_kl", "heldout_relative_l2", "heldout_kl"):
        item = value.get(key)
        if item is not None and not _number(item):
            raise ValueError(f"invalid local_shadow {key}")
        result[key] = item
    heldout = result["heldout_relative_l2"]
    result["relative_improvement"] = (
        (current_heldout - heldout) / current_heldout
        if current_heldout and heldout is not None
        else None
    )
    heldout_kl = result["heldout_kl"]
    result["kl_relative_improvement"] = (
        (current_kl - heldout_kl) / current_kl
        if current_kl and heldout_kl is not None
        else None
    )
    if status == "proposed" and (not result["targets"] or heldout is None):
        raise ValueError("proposed local_shadow requires targets and heldout_relative_l2")
    return result


def _frozen_probe(value):
    if not isinstance(value, dict):
        raise ValueError("invalid frozen_probe object")
    status = value.get("status")
    digest = value.get("digest")
    if (
        status not in ("evaluated", "invalid_candidate", "insufficient_rows", "insufficient_signal")
        or not isinstance(digest, str)
        or not 0 < len(digest) <= 64
    ):
        raise ValueError("invalid frozen_probe metadata")
    result = {"status": status, "digest": digest}
    for key in ("rows", "sequences"):
        item = value.get(key)
        if not _number(item, integer=True):
            raise ValueError(f"invalid frozen_probe {key}")
        result[key] = item
    for key in (
        "uncalibrated_relative_l2",
        "uncalibrated_kl",
        "current_relative_l2",
        "current_kl",
        "candidate_relative_l2",
        "candidate_kl",
    ):
        item = value.get(key)
        if item is not None and not _number(item):
            raise ValueError(f"invalid frozen_probe {key}")
        result[key] = item
    cur_kl, cand_kl = result["current_kl"], result["candidate_kl"]
    uncal_kl = result["uncalibrated_kl"]
    if "paired_kl_delta" in value and value["paired_kl_delta"] is not None:
        delta = value["paired_kl_delta"]
        if type(delta) not in (int, float) or not math.isfinite(delta):
            raise ValueError("invalid frozen_probe paired_kl_delta")
    if "paired_kl_ratio" in value and value["paired_kl_ratio"] is not None:
        if not _number(value["paired_kl_ratio"]):
            raise ValueError("invalid frozen_probe paired_kl_ratio")
    if cur_kl is not None and uncal_kl is not None:
        result["paired_kl_delta"] = float(cur_kl - uncal_kl)
        result["paired_kl_ratio"] = float(cur_kl / uncal_kl) if uncal_kl > 0 else None
    result["kl_relative_improvement"] = (
        (cur_kl - cand_kl) / cur_kl if cur_kl and cand_kl is not None else None
    )
    return result


def _comparison(value):
    if value is None:
        return None
    if (
        not isinstance(value, dict)
        or value.get("scope") != "model_logits"
        or value.get("reference") != "full_model_bf16"
        or value.get("activation_source") != "full_model_bf16"
        or value.get("reference_execution") not in ("bf16", "cpu_fixture")
    ):
        raise ValueError("invalid full-model comparison scope or reference")
    result = {key: value[key] for key in ("scope", "reference", "activation_source", "reference_execution")}
    metric = value.get("logits_metric", "relative_l2")
    if metric not in ("kl", "relative_l2"):
        raise ValueError("invalid comparison logits_metric")
    if "logits_metric" in value:
        result["logits_metric"] = metric
    for key in ("status", "reason"):
        item = value.get(key)
        if item is not None and (not isinstance(item, str) or len(item) > 1000):
            raise ValueError(f"invalid comparison {key}")
        result[key] = item
    if not result["status"]:
        raise ValueError("missing comparison status")
    for key in (
        "fit_rows",
        "heldout_rows",
        "current_relative_l2",
        "candidate_relative_l2",
        "min_relative_improvement",
        "max_logits_relative_l2",
        "max_logits_kl",
        "max_logits_relative_l2_regression",
    ):
        if key in ("max_logits_kl", "max_logits_relative_l2_regression") and key not in value:
            continue
        item = value.get(key)
        if item is not None and not _number(item, integer=key.endswith("rows")):
            raise ValueError(f"invalid comparison {key}")
        result[key] = item
    result["targets"] = _targets(value.get("targets"))
    current, candidate = result["current_relative_l2"], result["candidate_relative_l2"]
    result["relative_improvement"] = (
        (current - candidate) / current if current and candidate is not None else None
    )
    for key in ("current_kl", "candidate_kl"):
        if key in value:
            item = value[key]
            if item is not None and not _number(item):
                raise ValueError(f"invalid comparison {key}")
            result[key] = item
    cur_kl, cand_kl = result.get("current_kl"), result.get("candidate_kl")
    if "current_kl" in result or "candidate_kl" in result or "kl_relative_improvement" in value:
        result["kl_relative_improvement"] = (
            (cur_kl - cand_kl) / cur_kl if cur_kl and cand_kl is not None else None
        )
    if "coverage" in value and value["coverage"] is not None:
        result["coverage"] = _coverage(value["coverage"])
    if "candidate_strategy" in value:
        if value["candidate_strategy"] not in ("all", "selective"):
            raise ValueError("invalid candidate_strategy")
        result["candidate_strategy"] = value["candidate_strategy"]
    if "factor_mode" in value:
        if value["factor_mode"] not in ("continuous", "power_of_two", "both"):
            raise ValueError("invalid factor_mode")
        result["factor_mode"] = value["factor_mode"]
    if "max_singleton_layers" in value:
        max_single = value["max_singleton_layers"]
        if max_single is not None and not _number(max_single, integer=True):
            raise ValueError("invalid max_singleton_layers")
        result["max_singleton_layers"] = max_single
    if "candidate_projections" in value and value["candidate_projections"] is not None:
        raw_projs = value["candidate_projections"]
        if (
            not isinstance(raw_projs, list)
            or not raw_projs
            or any(p not in ("gate_up_proj", "down_proj") for p in raw_projs)
            or len(set(raw_projs)) != len(raw_projs)
        ):
            raise ValueError("invalid comparison candidate_projections")
        result["candidate_projections"] = list(raw_projs)
    if "alpha_candidates" in value:
        raw_alphas = value["alpha_candidates"]
        if (
            not isinstance(raw_alphas, list)
            or not raw_alphas
            or len(raw_alphas) > 32
            or any(not _number(a) or a > 1 for a in raw_alphas)
        ):
            raise ValueError("invalid comparison alpha_candidates")
        result["alpha_candidates"] = [float(a) for a in raw_alphas]
    if "include_all_fitted" in value:
        if type(value["include_all_fitted"]) is not bool:
            raise ValueError("invalid comparison include_all_fitted")
        result["include_all_fitted"] = value["include_all_fitted"]
    if "include_fc1_fitted" in value:
        if type(value["include_fc1_fitted"]) is not bool:
            raise ValueError("invalid comparison include_fc1_fitted")
        result["include_fc1_fitted"] = value["include_fc1_fitted"]
    if "activation_quantile" in value and value["activation_quantile"] is not None:
        aq = value["activation_quantile"]
        if not _number(aq) or not 0 < aq <= 1:
            raise ValueError("invalid comparison activation_quantile")
        result["activation_quantile"] = float(aq)
    if "sparse_channel_ratio" in value and value["sparse_channel_ratio"] is not None:
        scr = value["sparse_channel_ratio"]
        if not _number(scr) or scr < 1:
            raise ValueError("invalid comparison sparse_channel_ratio")
        result["sparse_channel_ratio"] = float(scr)
    if "quant_block_size" in value and value["quant_block_size"] is not None:
        qbs = value["quant_block_size"]
        if not _number(qbs, integer=True) or qbs < 2:
            raise ValueError("invalid comparison quant_block_size")
        result["quant_block_size"] = int(qbs)
    if "min_channel_occupancy" in value and value["min_channel_occupancy"] is not None:
        occ = value["min_channel_occupancy"]
        if not _number(occ) or not 0 < occ <= 1:
            raise ValueError("invalid comparison min_channel_occupancy")
        result["min_channel_occupancy"] = float(occ)
    if "min_select_group_improve_fraction" in value:
        frac = value["min_select_group_improve_fraction"]
        if not _number(frac) or frac > 1:
            raise ValueError("invalid comparison min_select_group_improve_fraction")
        result["min_select_group_improve_fraction"] = float(frac)
    if "select_rows" in value:
        if not _number(value["select_rows"], integer=True):
            raise ValueError("invalid comparison select_rows")
        result["select_rows"] = value["select_rows"]
    for key in (
        "select_current_relative_l2",
        "select_candidate_relative_l2",
        "select_current_kl",
        "select_candidate_kl",
    ):
        if key in value:
            item = value[key]
            if item is not None and not _number(item):
                raise ValueError(f"invalid comparison {key}")
            result[key] = item
    if "selected_candidate" in value:
        sel_name = value["selected_candidate"]
        if sel_name is not None and (not isinstance(sel_name, str) or not 0 < len(sel_name) <= 256):
            raise ValueError("invalid selected_candidate")
        result["selected_candidate"] = sel_name
    if "candidates" in value:
        raw_candidates = value["candidates"]
        if not isinstance(raw_candidates, list) or len(raw_candidates) > 1024:
            raise ValueError("invalid comparison candidates")
        parsed_candidates = [_candidate_record(item, metric=metric) for item in raw_candidates]
        if sum(1 for item in parsed_candidates if item["selected"]) > 1:
            raise ValueError("multiple selected candidates")
        if result.get("max_singleton_layers") == 0 and any(
            item["kind"] == "single_layer" for item in parsed_candidates
        ):
            raise ValueError("single_layer candidate conflicts with max_singleton_layers=0")
        result["candidates"] = parsed_candidates
    if "candidate_projections" in result:
        allowed_suffixes = tuple(f".mlp.{p}.weight" for p in result["candidate_projections"])
        non_reset_selected = any(
            c["selected"] and c["kind"] != "reset_identity" for c in result.get("candidates", [])
        )
        reset_selected = any(
            c["selected"] and c["kind"] == "reset_identity" for c in result.get("candidates", [])
        )
        if result["targets"] and (non_reset_selected or not reset_selected):
            if any(not t.endswith(allowed_suffixes) for t in result["targets"]):
                raise ValueError("comparison targets conflict with candidate_projections")
        for item in result.get("candidates", []):
            if item["kind"] != "reset_identity" and any(
                not t.endswith(allowed_suffixes) for t in item["targets"]
            ):
                raise ValueError("candidate targets conflict with candidate_projections")
    if "local_shadow" in value and value["local_shadow"] is not None:
        result["local_shadow"] = _local_shadow(value["local_shadow"], current, cur_kl)
    if "frozen_probe" in value and value["frozen_probe"] is not None:
        result["frozen_probe"] = _frozen_probe(value["frozen_probe"])

    if result["status"] == "proposed":
        max_l2 = result.get("max_logits_relative_l2")
        max_kl = result.get("max_logits_kl")
        max_l2_reg = result.get("max_logits_relative_l2_regression")
        l2_reg_ok = (
            max_l2_reg is None
            or current is None
            or current <= 0
            or (candidate is not None and ((candidate - current) / current) <= max_l2_reg)
        )
        if metric == "kl":
            kl_gain = result.get("kl_relative_improvement")
            valid = bool(
                result["targets"]
                and cur_kl is not None
                and cand_kl is not None
                and cand_kl < cur_kl
                and result["fit_rows"]
                and result["heldout_rows"]
                and result["min_relative_improvement"] is not None
                and kl_gain is not None
                and kl_gain >= result["min_relative_improvement"]
                and (max_kl is None or cand_kl <= max_kl)
                and (max_l2 is None or (candidate is not None and candidate <= max_l2))
                and l2_reg_ok
            )
            if result.get("candidate_strategy") == "selective":
                chosen = [c for c in result.get("candidates", []) if c["selected"]]
                sel_cur = result.get("select_current_kl")
                sel_cand = result.get("select_candidate_kl")
                valid &= bool(
                    result.get("select_rows")
                    and len(chosen) == 1
                    and chosen[0]["targets"] == result["targets"]
                    and sel_cur is not None
                    and sel_cand is not None
                    and sel_cand < sel_cur
                )
        else:
            valid = bool(
                result["targets"]
                and current is not None
                and candidate is not None
                and candidate < current
                and result["fit_rows"]
                and result["heldout_rows"]
                and result["min_relative_improvement"] is not None
                and result["relative_improvement"] >= result["min_relative_improvement"]
                and (max_l2 is None or candidate <= max_l2)
                and (max_kl is None or (cand_kl is not None and cand_kl <= max_kl))
                and l2_reg_ok
            )
            if result.get("candidate_strategy") == "selective":
                chosen = [c for c in result.get("candidates", []) if c["selected"]]
                sel_cur = result.get("select_current_relative_l2")
                sel_cand = result.get("select_candidate_relative_l2")
                valid &= bool(
                    result.get("select_rows")
                    and len(chosen) == 1
                    and chosen[0]["targets"] == result["targets"]
                    and sel_cur is not None
                    and sel_cand is not None
                    and sel_cand < sel_cur
                )
        if not valid:
            raise ValueError("proposed comparison did not pass the joint logits gate")
    return result


def load_calibration(run_dirs, warnings, *, tail=True):
    """Join only explicitly supplied runs. Never follow paths from their logs."""
    evaluations, events = [], []
    for directory in dict.fromkeys(str(Path(p).resolve()) for p in run_dirs):
        config = read_json(Path(directory) / "config.json", warnings)
        backend = (config.get("learner_backend"), config.get("rollout_backend"))
        source = (
            "cpu_simulation"
            if backend == ("torch_test", "torch_test")
            else "native_gpu"
            if backend == ("megatron", "vllm")
            else "unknown"
        )
        local = []
        for index, raw in enumerate(read_events(Path(directory) / "calibration.jsonl", warnings, tail=tail)):
            try:
                kind = raw.get("event")
                if kind not in _EVENTS or not _number(raw.get("step"), integer=True):
                    raise ValueError("invalid event or step")
                event = {
                    "event": kind,
                    "step": raw["step"],
                    "policy": (
                        None
                        if kind == "awaiting_review" and raw.get("policy") is None
                        else _policy(raw.get("policy"))
                    ),
                    "run": directory,
                    "source": source,
                }
                for key in ("evaluation_id", "candidate_id"):
                    value = raw.get(key)
                    if value is not None:
                        if not isinstance(value, str) or not 0 < len(value) <= 512:
                            raise ValueError(f"invalid {key}")
                        event[key] = value
                duration = raw.get("apply_publish_seconds")
                if duration is not None:
                    if not _number(duration):
                        raise ValueError("invalid apply_publish_seconds")
                    event["apply_publish_seconds"] = duration
                if kind == "evaluated":
                    if not _number(raw.get("optimizer_steps"), integer=True):
                        raise ValueError("invalid optimizer_steps")
                    seconds = raw.get("evaluation_seconds")
                    if seconds is not None and not _number(seconds):
                        raise ValueError("invalid evaluation_seconds")
                    rows = raw.get("evidence")
                    if not isinstance(rows, list) or len(rows) > 4096:
                        raise ValueError("invalid evidence list")
                    rows = [_evidence(row) for row in rows]
                    if len({row["target"] for row in rows}) != len(rows):
                        raise ValueError("duplicate layer evidence")
                    event.update(
                        id=event.get("evaluation_id", f"{directory}:{index}"),
                        optimizer_steps=raw["optimizer_steps"],
                        evaluation_seconds=seconds,
                        sample_policy=_policy(raw["sample_policy"]) if "sample_policy" in raw else None,
                        evidence=rows,
                        comparison=_comparison(raw.get("comparison")),
                        decisions=[],
                    )
                    evaluations.append(event)
                    local.append(event)
                else:
                    # Old logs lack evaluation_id. A decision in the same run and at
                    # the same boundary identifies the preceding evaluation only.
                    candidates = [item for item in local if item["step"] == event["step"]]
                    if "evaluation_id" not in event and candidates:
                        event["evaluation_id"] = candidates[-1]["id"]
                    events.append(event)
            except (ValueError, TypeError, OverflowError) as exc:
                warnings.append(f"{directory}/calibration.jsonl event {index + 1}: {exc}.")
    for evaluation in evaluations:
        direct = [e for e in events if e.get("evaluation_id") == evaluation["id"]]
        ids = {e["candidate_id"] for e in direct if e.get("candidate_id")}
        related = [e for e in events if e in direct or e.get("candidate_id") in ids]
        evaluation["decisions"] = related
        terminal = [e for e in related if e["event"] in ("applied", "rejected")]
        # Explicitly supplied branches must not be flattened into a single decision.
        outcomes = {(e["run"], e["event"]) for e in terminal}
        evaluation["decision"] = (
            "multiple_branches"
            if len(outcomes) > 1
            else terminal[-1]["event"]
            if terminal
            else "awaiting_review"
            if any(e["event"] == "awaiting_review" for e in related)
            else "evaluated"
        )
    return {"evaluations": evaluations, "events": events}
