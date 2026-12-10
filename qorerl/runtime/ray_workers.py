"""Stateful Ray workers. Algorithms and model execution belong to the engines."""

import os

import ray

from qorerl.engines.base import LearnerEngine, RolloutEngine
from qorerl.engines.factory import make_learner_engine, make_rollout_engine


@ray.remote(max_restarts=0, max_task_retries=0)
class RayLearnerWorker:
    def __init__(self, cfg):
        self.engine: LearnerEngine = make_learner_engine(cfg)

    def ready(self):
        return {
            "role": "learner",
            "pid": os.getpid(),
            "node": ray.get_runtime_context().get_node_id(),
            "gpu_ids": ray.get_runtime_context().get_accelerator_ids().get("GPU", []),
            "execution": self.execution_report(),
        }

    def execution_report(self):
        report = getattr(self.engine, "execution_report", None)
        return report() if report is not None else {"backend": "torch_test"}

    def update(self, batch):
        return self.engine.update(batch)

    def current_policy(self):
        return self.engine.policy_version

    def completed_updates(self):
        return self.engine.optimizer_steps

    def prepare_candidate(self, batch, *, force_refresh=False):
        if force_refresh:
            return self.engine.prepare_candidate(batch, force_refresh=True)
        return self.engine.prepare_candidate(batch)

    def apply_candidate(self, artifact, *, initial=False):
        return self.engine.apply_candidate(artifact, initial=initial)

    def export_weights(self):
        return self.engine.export_weights()

    def sleep(self):
        return self.engine.sleep()

    def wake_up(self):
        return self.engine.wake_up()

    def checkpoint(self):
        return self.engine.checkpoint()

    def save_checkpoint_file(self, path, *, compute_sha256=False):
        if hasattr(self.engine, "save_checkpoint_file"):
            return self.engine.save_checkpoint_file(path, compute_sha256=compute_sha256)
        import hashlib

        payload = self.engine.checkpoint()
        with open(path, "wb") as handle:
            handle.write(payload)
        return hashlib.sha256(payload).hexdigest() if compute_sha256 else None

    def restore(self, payload):
        self.engine.restore(payload)

    def close(self):
        self.engine.close()


@ray.remote(max_restarts=0, max_task_retries=0)
class RayRolloutWorker:
    def __init__(self, cfg):
        self.engine: RolloutEngine = make_rollout_engine(cfg)

    def ready(self):
        return {
            "role": "rollout",
            "pid": os.getpid(),
            "node": ray.get_runtime_context().get_node_id(),
            "gpu_ids": ray.get_runtime_context().get_accelerator_ids().get("GPU", []),
            "execution": self.execution_report(),
        }

    def execution_report(self):
        report = getattr(self.engine, "execution_report", None)
        return report() if report is not None else {"backend": "torch_test"}

    def install_weights(self, snapshot):
        return self.engine.install_weights(snapshot)

    def acknowledge_unchanged_policy(self, previous, target):
        return self.engine.acknowledge_unchanged_policy(previous, target)

    def sleep(self, level=2):
        return self.engine.sleep(level=level)

    def generate(self, prompts, policy_version, seed):
        return self.engine.generate(prompts, policy_version, seed)

    def generate_eval(self, prompts, policy_version, *, max_new_tokens=None):
        return self.engine.generate_eval(prompts, policy_version, max_new_tokens=max_new_tokens)

    def close(self):
        self.engine.close()
