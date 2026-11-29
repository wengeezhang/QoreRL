"""Instrumentation-only subclasses of the original imported verl rollout server."""

from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

from scripts.b200.compare_rollout_paths import CaptureMixin
from scripts.b200.diagnose_logprobs import DiagnosticWorker


class ReferenceExtension(CaptureMixin, DiagnosticWorker, vLLMColocateWorkerExtension):
    pass


class ReferenceServer(vLLMHttpServer):
    def _get_worker_extension_cls(self):
        return "scripts.b200.verl_rollout_reference.ReferenceExtension"
