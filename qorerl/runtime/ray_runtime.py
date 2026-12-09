"""Synchronous GRPO over isolated Ray actors and versioned weight publication."""

import json
import os
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path

import ray
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from qorerl.runtime.calibration import (
    crosses_interval,
    prepare_review,
    read_payload,
    read_review,
    review_candidate,
    review_id,
)
from qorerl.runtime.checkpoint import resume_metadata, save_checkpoint, write_json
from qorerl.runtime.placement import WorkerPlacement
from qorerl.runtime.ray_workers import RayLearnerWorker, RayRolloutWorker
from qorerl.training.contracts import PolicyVersion, TrainingBatch, validate_and_order_trajectories
from qorerl.training.objective import apply_overlong_reward_shaping, compute_group_advantages
from qorerl.training.tasks import make_eval_suite, make_task


def append_json(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")


def run_sync_grpo(cfg, output, *, address=None, resume=None, accept_candidate=None, reject_candidate=None):
    """One learner rank with separate or single-GPU collocated rollout.

    State machine: publish/ack -> sample -> assemble -> update -> publish/ack.
    No actor method is retried after a failure: update/refit are mutations.
    """
    if not cfg.is_cpu_test:
        from transformers import AutoConfig

        # Resolve a mutable HF revision once, before either engine starts.
        if resume and cfg.model_revision == "main":
            saved = json.loads((Path(resume) / "metadata.json").read_text())
            cfg = replace(cfg, model_revision=saved["config"]["model_revision"])
        hf = AutoConfig.from_pretrained(cfg.model, revision=cfg.model_revision)
        if getattr(hf, "_commit_hash", None):
            cfg = replace(cfg, model_revision=hf._commit_hash)
    metadata = resume_metadata(resume, cfg) if resume else None
    if accept_candidate is not None and reject_candidate is not None:
        raise ValueError("Choose one calibration decision")
    decision, candidate_id = None, None
    if accept_candidate is not None:
        decision, candidate_id = "accept", accept_candidate
    if reject_candidate is not None:
        decision, candidate_id = "reject", reject_candidate
    if decision and not resume:
        raise ValueError("Calibration decisions require --resume")
    review = read_review(resume, metadata, cfg, decision, candidate_id) if resume else None
    calibration = cfg.active_calibration
    offline_calibration_result = None
    if not resume and calibration and calibration.initial_artifact:
        offline_calibration_result = json.loads(Path(calibration.initial_artifact).read_text())
        if not isinstance(offline_calibration_result, dict):
            raise ValueError("An initial recipe artifact must be a JSON object")
    directory = Path(output).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "config.json", cfg.to_dict())
    write_json(directory / "recipe.json", {**cfg.recipe.to_dict(), "identity": cfg.policy_recipe_id})
    task = make_task(cfg)
    eval_suite = make_eval_suite(cfg, task)
    owned_ray = not ray.is_initialized()
    worker_handles, resource_group = [], None
    last_checkpoint = str(Path(resume).resolve()) if resume else None
    started = time.perf_counter()
    try:
        if owned_ray:
            options = {"address": address} if address else {"num_cpus": cfg.rollout_workers + 1}
            ray.init(**options, include_dashboard=False, log_to_driver=False)
        placement = WorkerPlacement.from_config(cfg)
        placement.check_resources(ray.cluster_resources())
        resource_group = placement_group(placement.bundles, strategy="PACK")
        ray.get(resource_group.ready(), timeout=cfg.rpc_timeout)

        def actor_options(index, env):
            return dict(
                num_cpus=1,
                num_gpus=placement.gpus_per_worker,
                runtime_env=env,
                scheduling_strategy=PlacementGroupSchedulingStrategy(
                    placement_group=resource_group,
                    placement_group_bundle_index=placement.bundle_index(index),
                    placement_group_capture_child_tasks=False,
                ),
            )

        offload = placement.collocate and cfg.collocate_offload
        learner = RayLearnerWorker.options(**actor_options(0, cfg.learner_runtime_env)).remote(cfg)
        worker_handles.append(learner)
        learner_info = None
        if placement.collocate:
            # vLLM profiles free memory during startup. Finish learner loading
            # (including restored Adam states) before that profile can begin.
            learner_info = ray.get(learner.ready.remote(), timeout=cfg.rpc_timeout)
            if resume:
                ray.get(learner.restore.remote(read_payload(resume, review)), timeout=cfg.rpc_timeout)

        event_log = directory / "calibration.jsonl"
        first_step = metadata["step"] if metadata else 0
        expected = None
        initial_snapshot = None
        initial_apply_started = None
        if offload:
            expected = (
                ray.get(learner.current_policy.remote(), timeout=cfg.rpc_timeout)
                if calibration
                else None
            )
            if offline_calibration_result is not None:
                expected = ray.get(
                    learner.apply_candidate.remote(offline_calibration_result, initial=True),
                    timeout=cfg.rpc_timeout,
                )
            if expected is not None and (
                expected.weight_version != first_step
                or (metadata and expected != PolicyVersion.from_dict(metadata["policy_version"]))
            ):
                raise RuntimeError("Published policy and coordinator progress disagree")
            if review is not None and decision != "reject":
                initial_apply_started = time.perf_counter()
                expected = ray.get(
                    learner.apply_candidate.remote(review_candidate(review)),
                    timeout=cfg.rpc_timeout,
                )
            initial_snapshot = learner.export_weights.remote()
            ray.get(learner.sleep.remote(), timeout=cfg.rpc_timeout)

        rollout_workers = []
        for i in range(cfg.rollout_workers):
            worker = RayRolloutWorker.options(**actor_options(i + 1, cfg.rollout_runtime_env)).remote(cfg)
            rollout_workers.append(worker)
            worker_handles.append(worker)
        ready_workers = rollout_workers if placement.collocate else worker_handles
        info = ray.get([worker.ready.remote() for worker in ready_workers], timeout=cfg.rpc_timeout)
        if placement.collocate:
            info.insert(0, learner_info)
        placement.check_workers(info)
        write_json(
            directory / "workers.json",
            {"driver_pid": os.getpid(), "placement": cfg.worker_placement, "workers": info},
        )
        if resume and not placement.collocate:
            ray.get(learner.restore.remote(read_payload(resume, review)), timeout=cfg.rpc_timeout)

        def publish(expected=None, *, snapshot=None):
            # Ray passes this object reference directly to actors. The driver
            # never fetches full weights. Sharded/GPU transports will need a new
            # payload interface; the current snapshot is a full CPU tensor mapping.
            if snapshot is None:
                snapshot = learner.export_weights.remote()
            versions = ray.get(
                [worker.install_weights.remote(snapshot) for worker in rollout_workers],
                timeout=cfg.rpc_timeout,
            )
            del snapshot
            expected = versions[0] if expected is None else expected
            if any(v != expected for v in versions):
                raise RuntimeError("Rollout acknowledgment does not match the expected policy")
            append_json(
                directory / "publications.jsonl",
                {"policy": asdict(expected), "acknowledged": [asdict(v) for v in versions]},
            )
            return versions[0]

        def acknowledge_unchanged(previous, expected):
            versions = ray.get(
                [
                    worker.acknowledge_unchanged_policy.remote(previous, expected)
                    for worker in rollout_workers
                ],
                timeout=cfg.rpc_timeout,
            )
            if any(v != expected for v in versions):
                raise RuntimeError("Rollout acknowledgment does not match the expected policy")
            append_json(
                directory / "publications.jsonl",
                {
                    "policy": asdict(expected),
                    "acknowledged": [asdict(v) for v in versions],
                    "unchanged_weights": True,
                },
            )
            return versions[0]

        def apply_and_publish(candidate):
            expected = ray.get(learner.apply_candidate.remote(candidate), timeout=cfg.rpc_timeout)
            return policy_version if expected == policy_version else publish(expected)

        if offload:
            policy_version = publish(expected, snapshot=initial_snapshot)
            del initial_snapshot
        else:
            expected = (
                ray.get(learner.current_policy.remote(), timeout=cfg.rpc_timeout)
                if calibration
                else None
            )
            if offline_calibration_result is not None:
                expected = ray.get(
                    learner.apply_candidate.remote(offline_calibration_result, initial=True),
                    timeout=cfg.rpc_timeout,
                )
            policy_version = publish(expected)
        if policy_version.weight_version != first_step or (
            metadata
            and not (offload and review is not None and decision != "reject")
            and policy_version != PolicyVersion.from_dict(metadata["policy_version"])
        ):
            raise RuntimeError("Published policy and coordinator progress disagree")
        if review is not None:
            apply_started = (
                initial_apply_started if initial_apply_started is not None else time.perf_counter()
            )
            if decision != "reject" and not offload:
                policy_version = apply_and_publish(review_candidate(review))
            append_json(
                event_log,
                {
                    "event": "rejected" if decision == "reject" else "applied",
                    "candidate_id": review_id(review),
                    "evaluation_id": review.get("evaluation_id"),
                    "source_checkpoint": str(resume),
                    "step": first_step,
                    "policy": asdict(policy_version),
                    "apply_publish_seconds": (
                        time.perf_counter() - apply_started if decision != "reject" else None
                    ),
                },
            )
        elif offline_calibration_result is not None:
            append_json(
                event_log,
                {
                    "event": "imported",
                    "source": calibration.initial_artifact,
                    "step": first_step,
                    "policy": asdict(policy_version),
                },
            )
        last_checkpoint = save_checkpoint(directory, learner, cfg, first_step, policy_version)
        completed_updates = (
            ray.get(learner.completed_updates.remote(), timeout=cfg.rpc_timeout) if calibration else 0
        )

        def run_eval(current_step, opt_steps):
            if eval_suite is None:
                return None
            eval_prompts, eval_limit = eval_suite
            eval_start = time.perf_counter()
            shards = [eval_prompts[i :: cfg.rollout_workers] for i in range(cfg.rollout_workers)]
            replies = ray.get(
                [
                    worker.generate_eval.remote(shard, policy_version, max_new_tokens=eval_limit)
                    for worker, shard in zip(rollout_workers, shards, strict=True)
                    if shard
                ],
                timeout=cfg.rpc_timeout,
            )
            eval_trajs = validate_and_order_trajectories(
                eval_prompts, [t for reply in replies for t in reply], 1, policy_version
            )
            eval_rewards = task.rewards(eval_prompts, eval_trajs)
            record = {
                "step": current_step,
                "optimizer_steps": opt_steps,
                "policy": asdict(policy_version),
                "total": len(eval_prompts),
                "correct": int(eval_rewards.sum().item()),
                "accuracy": eval_rewards.mean().item(),
                "response_length_mean": sum(len(t.response_ids) for t in eval_trajs) / len(eval_trajs),
                "truncated_fraction": sum(t.finish_reason == "length" for t in eval_trajs)
                / len(eval_trajs),
                "eval_seconds": time.perf_counter() - eval_start,
                **(task.metrics(eval_trajs) if hasattr(task, "metrics") else {}),
            }
            append_json(directory / "eval.jsonl", record)
            print(
                f"eval step={current_step} accuracy={record['accuracy']:.4f} "
                f"({record['correct']}/{record['total']}) sec={record['eval_seconds']:.2f}",
                flush=True,
            )
            return record

        if not resume:
            run_eval(first_step, completed_updates)
        pending_id = None
        calibrations_run = 0
        recent_abs_lr, recent_clip = [], []
        baseline_abs_lr, baseline_clip = None, None
        step, metrics = first_step, None
        def maybe_evaluate_calibration(step_num, batch_ref, batch, opt_steps, eval_policy):
            nonlocal calibrations_run, baseline_abs_lr, baseline_clip
            if not (
                calibration
                and crosses_interval(
                    completed_updates,
                    opt_steps,
                    calibration.refresh_every_optimizer_steps,
                    first=calibration.first_refresh_optimizer_steps,
                )
            ):
                return None
            cur_abs_lr = sum(recent_abs_lr) / len(recent_abs_lr) if recent_abs_lr else None
            cur_clip = sum(recent_clip) / len(recent_clip) if recent_clip else None
            recent_abs_lr.clear()
            recent_clip.clear()
            metric_ratio = calibration.drift_trigger_metric_ratio
            kl_ratio = calibration.drift_trigger_kl_ratio
            metric_spiked = False
            if calibrations_run > 0 and metric_ratio is not None:
                abs_spiked = (
                    baseline_abs_lr is not None
                    and cur_abs_lr is not None
                    and baseline_abs_lr > 0
                    and cur_abs_lr >= baseline_abs_lr * metric_ratio
                )
                clip_spiked = (
                    baseline_clip is not None
                    and cur_clip is not None
                    and baseline_clip > 0
                    and cur_clip >= baseline_clip * metric_ratio
                )
                metric_spiked = abs_spiked or clip_spiked
            skip_metric_only = (
                calibrations_run > 0
                and metric_ratio is not None
                and kl_ratio is None
                and not metric_spiked
            )
            if skip_metric_only:
                if cur_abs_lr is not None:
                    baseline_abs_lr = (
                        min(baseline_abs_lr, cur_abs_lr)
                        if baseline_abs_lr is not None
                        else cur_abs_lr
                    )
                if cur_clip is not None:
                    baseline_clip = (
                        min(baseline_clip, cur_clip)
                        if baseline_clip is not None
                        else cur_clip
                    )
                return None
            evaluation_start = time.perf_counter()
            if metric_spiked:
                preparation = ray.get(
                    learner.prepare_candidate.remote(batch_ref, force_refresh=True),
                    timeout=cfg.rpc_timeout,
                )
            else:
                preparation = ray.get(
                    learner.prepare_candidate.remote(batch_ref),
                    timeout=cfg.rpc_timeout,
                )
            calibrations_run += 1
            skipped_by_kl = (
                isinstance(preparation.comparison, dict)
                and preparation.comparison.get("reason") == "drift_below_trigger_threshold"
            )
            if cur_abs_lr is not None:
                baseline_abs_lr = (
                    min(baseline_abs_lr, cur_abs_lr)
                    if skipped_by_kl and baseline_abs_lr is not None
                    else cur_abs_lr
                )
            if cur_clip is not None:
                baseline_clip = (
                    min(baseline_clip, cur_clip)
                    if skipped_by_kl and baseline_clip is not None
                    else cur_clip
                )
            candidate, evidence = preparation.candidate, preparation.evidence
            evaluation_id = uuid.uuid4().hex
            append_json(
                event_log,
                {
                    "event": "evaluated",
                    "evaluation_id": evaluation_id,
                    "step": step_num,
                    "policy": asdict(eval_policy),
                    "optimizer_steps": opt_steps,
                    "sample_policy": asdict(batch.policy_version),
                    "evaluation_seconds": time.perf_counter() - evaluation_start,
                    "evidence": evidence,
                    **(
                        {"comparison": preparation.comparison}
                        if preparation.comparison is not None
                        else {}
                    ),
                },
            )
            if candidate is None:
                return None
            step_review = prepare_review(
                eval_policy,
                opt_steps,
                candidate,
                evidence,
                comparison=preparation.comparison,
            )
            step_review["evaluation_id"] = evaluation_id
            ckpt_path = save_checkpoint(directory, learner, cfg, step_num, eval_policy, review=step_review)
            return candidate, review_id(step_review), evaluation_id, ckpt_path

        for step in range(first_step + 1, cfg.steps + 1):
            tick = time.perf_counter()
            prompts = task.batch(step, cfg.prompts_per_step, cfg.seed)
            # Every group stays intact on one rollout replica; arrival order is irrelevant.
            prompt_batches = [prompts[i :: cfg.rollout_workers] for i in range(cfg.rollout_workers)]
            replies = ray.get(
                [
                    worker.generate.remote(prompt_batch, policy_version, cfg.seed + step * 1000003)
                    for worker, prompt_batch in zip(rollout_workers, prompt_batches, strict=True)
                ],
                timeout=cfg.rpc_timeout,
            )
            rollout_seconds = time.perf_counter() - tick
            trajectories = validate_and_order_trajectories(
                prompts, [t for reply in replies for t in reply], cfg.group_size, policy_version
            )
            raw_rewards = task.rewards(prompts, trajectories)
            rewards, overlong_penalties = apply_overlong_reward_shaping(
                raw_rewards,
                trajectories,
                max_new_tokens=cfg.max_new_tokens,
                buffer_tokens=cfg.overlong_buffer_tokens,
                penalty=cfg.overlong_penalty,
            )
            advantages = compute_group_advantages(rewards, cfg.group_size)
            batch = TrainingBatch(trajectories, rewards, advantages, policy_version)
            has_updates = bool(advantages.count_nonzero())
            if offload:
                ray.get(
                    [worker.sleep.remote(level=2 if has_updates else 1) for worker in rollout_workers],
                    timeout=cfg.rpc_timeout,
                )
            update_start = time.perf_counter()
            if offload:
                ray.get(learner.wake_up.remote(), timeout=cfg.rpc_timeout)
            batch_ref = ray.put(batch)
            metrics = ray.get(learner.update.remote(batch_ref), timeout=cfg.rpc_timeout)
            observations = metrics.pop("recipe_observations", [])
            for observation in observations:
                append_json(directory / "recipe_metrics.jsonl", observation)
            train_seconds = time.perf_counter() - update_start

            abs_lr_val = metrics.get("abs_log_ratio_mean")
            if isinstance(abs_lr_val, (int, float)) and abs_lr_val >= 0:
                recent_abs_lr.append(float(abs_lr_val))
            clip_val = metrics.get("clip_fraction")
            if isinstance(clip_val, (int, float)) and clip_val >= 0:
                recent_clip.append(float(clip_val))

            expected = PolicyVersion(step, policy_version.recipe_id)
            applied = False
            cal_proposal = None
            pre_cal_policy = expected
            manual_pause_event = None
            applied_event = None

            if offload:
                cal_proposal = maybe_evaluate_calibration(
                    step, batch_ref, batch, metrics["optimizer_steps"], pre_cal_policy
                )
                if cal_proposal is not None:
                    cand, cid, eid, ckpt_path = cal_proposal
                    last_checkpoint = ckpt_path
                    if calibration.approval == "manual":
                        manual_pause_event = {
                            "event": "awaiting_review",
                            "evaluation_id": eid,
                            "policy": asdict(pre_cal_policy),
                            "step": step,
                            "candidate_id": cid,
                            "checkpoint": ckpt_path,
                        }
                    else:
                        apply_started = time.perf_counter()
                        expected = ray.get(learner.apply_candidate.remote(cand), timeout=cfg.rpc_timeout)
                        applied = expected != pre_cal_policy
                        applied_event = (apply_started, eid, cid, ckpt_path)

            sync_start = time.perf_counter()
            if metrics["skipped_zero_advantage"]:
                if offload:
                    ray.get(learner.sleep.remote(), timeout=cfg.rpc_timeout)
                policy_version = acknowledge_unchanged(policy_version, expected)
            else:
                if offload:
                    snapshot = learner.export_weights.remote()
                    ray.get(learner.sleep.remote(), timeout=cfg.rpc_timeout)
                    policy_version = publish(expected, snapshot=snapshot)
                    del snapshot
                else:
                    policy_version = publish(expected)
            if policy_version.weight_version != step or metrics["weight_version"] != step:
                raise RuntimeError("Publication did not commit the expected training version")
            metrics.update(
                step=step,
                reward_mean=batch.rewards.mean().item(),
                task_reward_mean=raw_rewards.mean().item(),
                overlong_penalty_mean=overlong_penalties.mean().item(),
                nonzero_advantage_fraction=(batch.advantages != 0).float().mean().item(),
                response_length_mean=sum(len(t.response_ids) for t in batch.trajectories)
                / len(batch.trajectories),
                truncated_fraction=sum(t.finish_reason == "length" for t in batch.trajectories)
                / len(batch.trajectories),
                rollout_seconds=rollout_seconds,
                train_seconds=train_seconds,
                sync_seconds=time.perf_counter() - sync_start,
            )
            if hasattr(task, "metrics"):
                metrics.update(task.metrics(trajectories))
            append_json(directory / "metrics.jsonl", metrics)
            append_json(
                directory / "trajectories.jsonl",
                {
                    "schema": 2,
                    "step": step,
                    "trajectories": [asdict(t) for t in batch.trajectories],
                    "rewards": batch.rewards.tolist(),
                    "advantages": batch.advantages.tolist(),
                },
            )
            if offload:
                if manual_pause_event is not None:
                    pending_id = manual_pause_event["candidate_id"]
                    append_json(event_log, manual_pause_event)
                    break
                if applied_event is not None:
                    apply_started, eid, cid, ckpt_path = applied_event
                    append_json(
                        event_log,
                        {
                            "event": "applied",
                            "evaluation_id": eid,
                            "apply_publish_seconds": time.perf_counter() - apply_started,
                            "step": step,
                            "candidate_id": cid,
                            "policy": asdict(policy_version),
                            "source_checkpoint": ckpt_path,
                        },
                    )
            else:
                cal_proposal = maybe_evaluate_calibration(
                    step, batch_ref, batch, metrics["optimizer_steps"], policy_version
                )
                if cal_proposal is not None:
                    cand, cid, eid, ckpt_path = cal_proposal
                    last_checkpoint = ckpt_path
                    if calibration.approval == "manual":
                        pending_id = cid
                        append_json(
                            event_log,
                            {
                                "event": "awaiting_review",
                                "evaluation_id": eid,
                                "policy": asdict(policy_version),
                                "step": step,
                                "candidate_id": pending_id,
                                "checkpoint": last_checkpoint,
                            },
                        )
                        break
                    apply_started = time.perf_counter()
                    policy_version = apply_and_publish(cand)
                    applied = True
                    append_json(
                        event_log,
                        {
                            "event": "applied",
                            "evaluation_id": eid,
                            "apply_publish_seconds": time.perf_counter() - apply_started,
                            "step": step,
                            "candidate_id": cid,
                            "policy": asdict(policy_version),
                            "source_checkpoint": last_checkpoint,
                        },
                    )
            completed_updates = metrics["optimizer_steps"]
            if eval_suite is not None and (step % cfg.eval_every == 0 or step == cfg.steps):
                run_eval(step, completed_updates)
            if applied or step % cfg.checkpoint_every == 0 or step == cfg.steps:
                last_checkpoint = save_checkpoint(directory, learner, cfg, step, policy_version)
            print(
                f"step={step} reward={metrics['reward_mean']:.3f} "
                f"ratio={metrics['ratio_mean']:.4f} version={policy_version.weight_version}",
                flush=True,
            )
        summary = {
            "schema": 2,
            "status": "awaiting_review" if pending_id else "completed",
            **({"candidate_id": pending_id} if pending_id else {}),
            "backend": f"{cfg.learner_backend}/{cfg.rollout_backend}",
            "worker_placement": cfg.worker_placement,
            "first_step": first_step,
            "last_step": step,
            "final_metrics": metrics,
            "policy_version": asdict(policy_version),
            "checkpoint": last_checkpoint,
            "seconds": time.perf_counter() - started,
            "native_gpu_executed": not cfg.is_cpu_test,
            "native_gpu_acceptance": "not_evaluated" if not cfg.is_cpu_test else "not_applicable",
            "execution": ray.get(
                [worker.execution_report.remote() for worker in worker_handles], timeout=cfg.rpc_timeout
            ),
        }
        write_json(directory / "summary.json", summary)
        return summary
    except BaseException as exc:
        write_json(
            directory / "incident.json",
            {
                "type": type(exc).__name__,
                "message": str(exc),
                "last_recovery_checkpoint": last_checkpoint,
                "action": "stop; no automatic retry of optimizer updates or partial weight publication",
            },
        )
        raise
    finally:
        for worker in worker_handles:
            try:
                ray.get(worker.close.remote(), timeout=10)
            except Exception:
                pass
            finally:
                ray.kill(worker, no_restart=True)
        if resource_group is not None:
            remove_placement_group(resource_group)
        if owned_ray:
            ray.shutdown()
