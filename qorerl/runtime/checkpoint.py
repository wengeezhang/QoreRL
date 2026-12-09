"""Atomic checkpoint publication and same-configuration recovery validation."""

import hashlib
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import ray

from qorerl.runtime.calibration import review_id
from qorerl.training.config import TrainConfig
from qorerl.training.contracts import PolicyVersion


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _prune_old_checkpoints(root, keep_count):
    if keep_count is None:
        return
    dirs = sorted(
        p for p in root.iterdir() if p.is_dir() and p.name.startswith("step-") and not p.name.startswith(".")
    )
    if len(dirs) <= keep_count:
        return
    # Retain the earliest checkpoint (for initial-vs-final comparisons when keep_count >= 2)
    # and the most recent checkpoints.
    protected = {dirs[0], *dirs[-(keep_count - 1) :]} if keep_count >= 2 else {dirs[-1]}
    for item in dirs:
        if item not in protected:
            shutil.rmtree(item, ignore_errors=True)


def save_checkpoint(directory, learner, cfg, step, policy_version, *, review=None):
    """Expose the recovery directory only after its payload and metadata exist."""
    root = directory / "checkpoints"
    root.mkdir(exist_ok=True)
    name = f"step-{step:06d}" + ("-before-calibration" if review is not None else "")
    pending = root / f".{name}.pending"
    target = root / name
    pending.mkdir()
    pt_path = pending / "learner.pt"
    save_weights = getattr(cfg, "save_learner_weights", True) or (
        review is not None and cfg.calibration.approval == "manual"
    )
    if save_weights:
        if hasattr(learner, "save_checkpoint_file"):
            digest = ray.get(
                learner.save_checkpoint_file.remote(str(pt_path), compute_sha256=(review is not None)),
                timeout=cfg.rpc_timeout,
            )
        else:
            payload = ray.get(learner.checkpoint.remote(), timeout=cfg.rpc_timeout)
            pt_path.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest() if review is not None else None
    else:
        digest = None
    pending_metadata = {}
    if review is not None:
        review["checkpoint_sha256"] = digest
        write_json(pending / "candidate.json", review)
        pending_metadata["pending_candidate"] = review_id(review)
    write_json(
        pending / "metadata.json",
        {
            **pending_metadata,
            "schema": 2,
            "step": step,
            "policy_version": asdict(policy_version),
            "config": cfg.to_dict(),
            "boundary": "all_rollouts_acknowledged_no_inflight_samples",
        },
    )
    pending.rename(target)
    _prune_old_checkpoints(root, getattr(cfg, "keep_checkpoints", None))
    return str(target.resolve())


def resume_metadata(path, cfg):
    """Read schema 1/2 metadata; normalize names without changing training semantics."""
    metadata = json.loads((Path(path) / "metadata.json").read_text())
    schema = metadata.get("schema")
    if schema not in (1, 2):
        raise ValueError("Unsupported checkpoint schema")
    previous = TrainConfig(**{"recipe_id": "bf16-baseline-v1", **metadata["config"]})
    allowed = {
        "steps",
        "checkpoint_every",
        "keep_checkpoints",
        "eval_every",
        "eval_options",
        "rpc_timeout",
        "learner_runtime_env",
        "rollout_runtime_env",
        "recipe_observation",  # Diagnostics neither change the recipe nor its learned state.
        "worker_placement",  # Deployment layout does not change the saved training state.
        "collocate_offload",  # Bidirectional GPU sleep/offload preserves training math.
        "gpu_memory_utilization",  # vLLM budget; all models are loaded again on resume.
        "recompute_granularity",  # Activation memory budget; forward/backward math is unchanged.
        "loss_chunk_tokens",  # Vocab cross-entropy chunk budget; forward/backward math is unchanged.
    }
    previous_config = previous.to_dict()
    changed = [
        key
        for key, value in cfg.to_dict().items()
        if key not in allowed | {"recipe_id", "recipe_options"} and previous_config[key] != value
    ]
    if previous.policy_recipe_id != cfg.policy_recipe_id:
        changed.append("recipe_id" if previous.recipe.name != cfg.recipe.name else "recipe_options")
    if changed:
        raise ValueError(f"Resume currently requires identical training semantics; changed: {changed}")
    key = "policy" if schema == 1 else "policy_version"
    policy_version = PolicyVersion.from_dict(metadata[key])
    if not cfg.recipe.accepts_policy_identity(policy_version.recipe_id):
        raise ValueError(
            "Checkpoint policy recipe differs from the configured recipe or uses an incompatible scope"
        )
    step = metadata["step"]
    if (
        type(step) is not int
        or step < 0
        or cfg.steps < step
        or (cfg.steps == step and not metadata.get("pending_candidate"))
        or policy_version.weight_version != step
    ):
        raise ValueError(
            "Resume requires a consistent checkpoint and remaining steps or a final pending review"
        )
    return {**metadata, "policy_version": asdict(policy_version)}
