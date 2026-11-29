"""Frozen/replayed SmoothQuant diagnostics; never publish or approve a candidate.

Reproduce the saved window first. Counterfactual alpha and power-of-two factors
are exploratory ablations on the same held-out rows, not independent acceptance.
"""

import argparse
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch
from torch.nn import functional as F

from qorerl.engines.calibration_replay import CalibrationReplay
from qorerl.recipes.smoothquant import apply_smoothquant_candidate
from qorerl.recipes.smoothquant_model import _fit_joint_factors
from qorerl.recipes.state import smooth_input, smooth_weight
from qorerl.recipes.te_block_linear import _load_backend, _pad_rows
from qorerl.training.config import TrainConfig
from qorerl.training.contracts import PolicyVersion, TrainingBatch, Trajectory


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def relative_l2(value, reference):
    return (
        torch.linalg.vector_norm(value.double() - reference.double())
        / torch.linalg.vector_norm(reference.double())
    ).item()


def batch_from_record(record):
    trajectories = []
    for item in record["trajectories"]:
        data = dict(item)
        data["policy_version"] = PolicyVersion.from_dict(data["policy_version"])
        for key in ("prompt_ids", "response_ids", "behavior_log_probs"):
            data[key] = tuple(data[key])
        trajectories.append(Trajectory(**data))
    return TrainingBatch(
        trajectories,
        torch.tensor(record["rewards"]),
        torch.tensor(record["advantages"]),
        trajectories[0].policy_version,
    )


def coverage(replay, trajectories):
    result, offset = [], 0
    for tokens, shared in replay.sequences:
        item = next(
            t
            for t in trajectories
            if tuple((t.prompt_ids + t.response_ids[:-1])[: len(tokens)]) == tuple(tokens)
        )
        split = shared + max(0, min(len(tokens) - shared, replay.fit_rows - offset))
        prompt = len(item.prompt_ids)
        result.append(
            {
                "group_id": item.group_id,
                "sample_id": item.sample_id,
                "prompt_tokens": prompt,
                "sequence_tokens": len(tokens),
                "shared_rows": shared,
                "fit_prompt_rows": max(0, min(split, prompt) - min(shared, prompt)),
                "fit_response_rows": max(0, split - max(shared, prompt)),
                "heldout_prompt_rows": max(0, min(len(tokens), prompt) - min(split, prompt)),
                "heldout_response_rows": max(0, len(tokens) - max(split, prompt)),
            }
        )
        offset += len(tokens) - shared
    return result


def block_stats(x):
    blocks = x.float().abs().reshape(-1, x.shape[-1] // 32, 32)
    peak, mean = blocks.amax(-1), blocks.mean(-1)
    ratios = peak / mean.clamp_min(torch.finfo(torch.float32).tiny)
    return {
        "block_peak_mean_median": ratios.median().item(),
        "block_peak_mean_p99": torch.quantile(ratios.flatten(), 0.99).item(),
        "abs_max": x.abs().max().item(),
        "zero_fraction": (x == 0).float().mean().item(),
    }


@torch.no_grad()
def response_only_control(engine, batch):
    """Exploratory equal response-row budgets, different fit/evaluation prompt groups."""
    groups = {}
    for trajectory in batch.trajectories:
        groups.setdefault(trajectory.group_id, trajectory)
    selected = list(groups.values())
    if len(selected) != 4:
        raise ValueError("This control requires four distinct prompt groups")
    rows = min(64, min(len(t.response_ids) - 1 for t in selected))
    if rows < 1:
        return {"status": "insufficient_response_rows"}
    replay = CalibrationReplay(engine, selected, rows * 4)
    replay.sequences = [(t.prompt_ids + t.response_ids[:rows], len(t.prompt_ids)) for t in selected]
    replay.total_rows, replay.fit_rows, replay.heldout_rows = rows * 4, rows * 2, rows * 2
    config = replace(engine.cfg.calibration, max_rows=rows * 4)
    samples, reference = replay.run(reference=True, collect_inputs=True)
    factors, evidence = _fit_joint_factors(
        samples, engine.recipe_installation.weights, engine.recipe_state.smoothing_factors, config
    )
    _, current = replay.run()
    state = deepcopy(engine.recipe_state)
    if factors:
        apply_smoothquant_candidate(state, factors)
    _, candidate = replay.run(state=state)
    return {
        "status": "exploratory_not_acceptance",
        "coverage": coverage(replay, selected),
        "current_relative_l2": relative_l2(current, reference),
        "candidate_relative_l2": relative_l2(candidate, reference),
        "fit_evidence": evidence,
    }


@torch.no_grad()
def local_evidence(x, weight, factor, linear):
    """Fixed identical inputs: distinguish transform rounding from native quantization."""
    transformed_x, transformed_w = smooth_input(x, factor), smooth_weight(weight, factor)
    reference = F.linear(x, weight)
    plain = linear(x, weight)
    smoothed = linear(transformed_x, transformed_w)
    bf16_smoothed = F.linear(transformed_x, transformed_w)
    s = factor.to(x.device).double()
    fp64_reference = F.linear(x.double(), weight.double())
    fp64_smoothed = F.linear(x.double() / s, weight.double() * s)
    result = {
        "factor_min": factor.min().item(),
        "factor_median": factor.median().item(),
        "factor_max": factor.max().item(),
        "fp64_algebra_relative_l2": relative_l2(fp64_smoothed, fp64_reference),
        "current_mxfp8_relative_l2": relative_l2(plain, reference),
        "candidate_mxfp8_relative_l2": relative_l2(smoothed, reference),
        "bf16_transform_only_relative_l2": relative_l2(bf16_smoothed, reference),
        "current_input": block_stats(x),
        "transformed_input": block_stats(transformed_x),
        "current_weight": block_stats(weight),
        "transformed_weight": block_stats(transformed_w),
    }
    backend = _load_backend("mxfp8")
    for name, value, is_weight in [
        ("input", x, False),
        ("weight", weight, True),
        ("transformed_input", transformed_x, False),
        ("transformed_weight", transformed_w, True),
    ]:
        padded = value if is_weight else _pad_rows(value)
        decoded = backend.pack(padded, weight=is_weight, columnwise=False).dequantize(dtype=torch.float32)
        result[name + "_quant_relative_l2"] = relative_l2(decoded, padded)
    return result


@torch.no_grad()
def diagnose_window(engine, batch, out):
    config, installation = engine.cfg.calibration, engine.recipe_installation
    replay = CalibrationReplay(engine, batch.trajectories, config.max_rows)
    samples, reference = replay.run(reference=True, collect_inputs=True)
    factors, evidence = _fit_joint_factors(
        samples, installation.weights, engine.recipe_state.smoothing_factors, config
    )
    result = {
        "policy": vars(engine.policy_version),
        "optimizer_steps": engine.optimizer_steps,
        "coverage": coverage(replay, batch.trajectories),
        "fit_evidence": evidence,
        "reference_execution": replay.reference_execution,
        "local": {},
        "joint": {},
    }
    original_state = engine.recipe_state.to_dict()
    canonical_copies = {name: w.detach().cpu().clone() for name, w in installation.weights.items()}
    torch.save(
        {
            "inputs": {k: v.cpu() for k, v in samples.items()},
            "weights": canonical_copies,
            "factors": factors,
            "state": original_state,
            "sequences": replay.sequences,
        },
        out / "captured-operands.pt",
    )
    _, current = replay.run()
    _, repeat = replay.run()
    result["joint"]["current"] = relative_l2(current, reference)
    result["repeat_current_max_abs"] = (repeat - current).abs().max().item()

    def measure(label, fitted, *, bf16=False):
        state = deepcopy(engine.recipe_state)
        apply_smoothquant_candidate(state, fitted)
        original = installation.linear
        try:
            if bf16:
                installation.linear = F.linear
            _, logits = replay.run(state=state)
        finally:
            installation.linear = original
        result["joint"][label] = relative_l2(logits, reference)
        write(out / "result.json", result)

    measure("candidate_alpha_0.5", factors)
    # Native TE BF16 reference vs torch BF16 GEMM control: isolate backend changes.
    measure("identity_factors_bf16_linear", {k: torch.ones_like(v) for k, v in factors.items()}, bf16=True)
    measure("candidate_bf16_transform_only", factors, bf16=True)
    for name, factor in factors.items():
        x = samples[name][replay.fit_rows :]
        result["local"][name] = local_evidence(x, installation.weights[name], factor, installation.linear)
        measure("only_" + name, {name: factor})
    for alpha in [0.0, 0.25, 0.75, 1.0]:
        fitted, _ = _fit_joint_factors(
            samples, installation.weights, engine.recipe_state.smoothing_factors, replace(config, alpha=alpha)
        )
        measure(f"candidate_alpha_{alpha}", fitted)
    # Powers of two preserve mantissas during scaling when in normal range.
    measure("candidate_power_of_two", {k: 2.0 ** torch.round(torch.log2(v)) for k, v in factors.items()})
    result["canonical_weights_unchanged"] = all(
        torch.equal(w.cpu(), canonical_copies[k]) for k, w in installation.weights.items()
    )
    result["recipe_identity_unchanged"] = (
        engine.recipe_state.active_identity == engine.policy_version.recipe_id
    )
    result["interpretation"] = (
        "Exploratory fixed-window diagnosis; no acceptance, publication or factor update"
    )
    result["response_only_different_prompt_control"] = response_only_control(engine, batch)
    write(out / "result.json", result)
    return result


@torch.no_grad()
def sampling_controls(engine, batch, out):
    """Hold evaluation contexts fixed while changing only fitting coverage."""
    config, installation = engine.cfg.calibration, engine.recipe_installation
    original = CalibrationReplay(engine, batch.trajectories, config.max_rows)
    samples, original_reference = original.run(reference=True, collect_inputs=True)
    original_factors, _ = _fit_joint_factors(
        samples, installation.weights, engine.recipe_state.smoothing_factors, config
    )
    groups = {}
    for trajectory in batch.trajectories:
        groups.setdefault(trajectory.group_id, trajectory)
    selected = list(groups.values())
    if len(selected) != 4 or min(len(t.response_ids) for t in selected) < 33:
        raise ValueError("Matched sampling control requires four groups with 33 response tokens")
    variants = {"original_prompt_64": original_factors}
    coverages = {}
    for mode in ["balanced_prompt", "balanced_response"]:
        replay = CalibrationReplay(engine, selected, 128)
        replay.sequences = [
            (t.prompt_ids[:32], 0)
            if mode == "balanced_prompt"
            else (t.prompt_ids + t.response_ids[:32], len(t.prompt_ids))
            for t in selected
        ]
        replay.total_rows, replay.fit_rows, replay.heldout_rows = 128, 64, 64
        sampled, reference = replay.run(reference=True, collect_inputs=True)
        factors, _ = _fit_joint_factors(
            sampled, installation.weights, engine.recipe_state.smoothing_factors, config
        )
        variants[mode] = factors
        coverages[mode] = coverage(replay, selected)
        if mode == "balanced_response":
            common_replay, common_reference = replay, reference
    # All variants fit groups 0/1 (or only group 0); evaluation uses groups 2/3.
    _, current = common_replay.run()
    result = {
        "evaluation": "Same 64 response-input rows from the third and fourth prompt groups",
        "fit_rows_per_variant": 64,
        "alpha": config.alpha,
        "coverage": coverages,
        "current_relative_l2": relative_l2(current, common_reference),
        "candidates": {},
    }
    for name, factors in variants.items():
        state = deepcopy(engine.recipe_state)
        apply_smoothquant_candidate(state, factors)
        _, logits = common_replay.run(state=state)
        result["candidates"][name] = relative_l2(logits, common_reference)
    state = deepcopy(engine.recipe_state)
    apply_smoothquant_candidate(
        state, {k: 2.0 ** torch.round(torch.log2(v)) for k, v in original_factors.items()}
    )
    native = installation.linear
    try:
        installation.linear = F.linear
        _, logits = original.run(state=state)
    finally:
        installation.linear = native
    result["original_rows_power_of_two_bf16_only"] = relative_l2(logits, original_reference)
    torch.save(
        {"factors": variants, "evaluation_sequences": common_replay.sequences}, out / "sampling-factors.pt"
    )
    write(out / "sampling-controls.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--related-run", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sampling-controls", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = TrainConfig.load(args.run / "config.json")
    from qorerl.engines.megatron import MegatronLearner

    engine = MegatronLearner(cfg)
    try:
        engine.restore((args.checkpoint / "learner.pt").read_bytes())
        records, expected = {}, {}
        for run in [args.related_run, args.run]:
            for line in (run / "trajectories.jsonl").read_text().splitlines():
                row = json.loads(line)
                records[row["step"]] = row
            for line in (run / "metrics.jsonl").read_text().splitlines():
                row = json.loads(line)
                expected[row["step"]] = row
        updates = []
        for step in range(5, 11):
            batch = batch_from_record(records[step])
            if step > 5:
                stats = engine.update(batch)
                updates.append(
                    {
                        "step": step,
                        "measured": stats,
                        "differences": {
                            key: stats[key] - expected[step][key]
                            for key in ["loss", "gradient_norm", "pre_update_abs_log_ratio_max"]
                        },
                    }
                )
                write(args.out / "update-replay.json", updates)
            if step in [5, 7, 9]:
                dest = args.out / f"step-{step:06d}"
                dest.mkdir()
                result = (sampling_controls if args.sampling_controls else diagnose_window)(
                    engine, batch, dest
                )
                print(json.dumps({"step": step, "result": result.get("joint", result)}), flush=True)
        # A frozen final checkpoint independently checks the replayed parameter trajectory.
        final = torch.load(
            args.run / "checkpoints/step-000010/learner.pt", map_location="cpu", weights_only=True
        )
        current = engine.model.state_dict()
        mismatch = [
            name
            for name, value in final["model"].items()
            if (
                not torch.equal(value, current[name].cpu())
                if isinstance(value, torch.Tensor)
                else value != current[name]
            )
        ]
        write(
            args.out / "final-replay-check.json",
            {
                "model_tensors": sum(isinstance(v, torch.Tensor) for v in current.values()),
                "model_state_entries": len(current),
                "mismatched_tensors": mismatch,
                "optimizer_steps": engine.optimizer_steps,
                "expected_optimizer_steps": final["optimizer_steps"],
            },
        )
        write(args.out / "environment.json", engine.execution_report())
    finally:
        engine.close()


if __name__ == "__main__":
    main()
