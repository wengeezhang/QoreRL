"""CPU contract tests for adapter glue; these do not validate native GPU execution."""

import pickle
import sys
from types import SimpleNamespace

import pytest
import torch

from qorerl.engines.megatron import MegatronLearner, _load_bridge_from_snapshot
from qorerl.engines.vllm import VLLMRollout, WeightLoaderExtension
from qorerl.training.config import TrainConfig
from qorerl.training.contracts import PolicyVersion, Prompt, WeightSnapshot, encode_weight_tensors


def test_snapshot_transport_does_not_depend_on_backend_pickle_loader(monkeypatch):
    def backend_only_loader(_payload):
        raise AssertionError("The rollout must not need the learner's backend storage loader")

    monkeypatch.setattr(torch.storage, "_load_from_bytes", backend_only_loader)
    snapshot = WeightSnapshot(
        PolicyVersion(2, "bf16-baseline-v1"),
        "test-model",
        {"w": torch.arange(12, dtype=torch.bfloat16).reshape(3, 4)},
        {
            "identity": "test-recipe",
            "scales": {"w": torch.tensor([0.5, 1.0, 2.0, 4.0])},
            "signs": {"w": torch.tensor([1.0, -1.0, 1.0, -1.0])},
        },
    )
    # Raw tensor pickling tries to serialize the backend-only local function.
    with pytest.raises(AttributeError, match="local object"):
        pickle.dumps(snapshot.tensors)
    restored = pickle.loads(pickle.dumps(snapshot))
    assert restored.policy_version == snapshot.policy_version
    assert restored.model_id == snapshot.model_id
    assert restored.recipe_state["identity"] == snapshot.recipe_state["identity"]
    for key in ("scales", "signs"):
        tensor = restored.recipe_state[key]["w"]
        assert tensor.device.type == "cpu" and tensor.dtype == torch.float32
        torch.testing.assert_close(tensor, snapshot.recipe_state[key]["w"])
    assert restored.tensors["w"].dtype == torch.bfloat16
    assert restored.tensors["w"].device.type == "cpu"
    torch.testing.assert_close(restored.tensors["w"], snapshot.tensors["w"])


@pytest.mark.parametrize("local_model", [False, True])
def test_bridge_lazy_weights_use_the_pinned_snapshot(monkeypatch, tmp_path, local_model):
    snapshot = str(tmp_path)
    downloads, loads = [], []

    def download(model, *, revision):
        downloads.append((model, revision))
        return snapshot

    bridge = object()

    def load(path, **kwargs):
        loads.append((path, kwargs))
        return bridge

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))
    monkeypatch.setitem(
        sys.modules, "megatron.bridge", SimpleNamespace(AutoBridge=SimpleNamespace(from_hf_pretrained=load))
    )
    model = snapshot if local_model else "Qwen/Qwen3-1.7B"
    assert _load_bridge_from_snapshot(model, "pinned-commit") is bridge
    assert downloads == ([] if local_model else [(model, "pinned-commit")])
    assert loads == [(snapshot, {"trust_remote_code": False})]


@pytest.mark.parametrize("placement,budget", [("separate", 0.7), ("collocate", 0.2)])
def test_vllm_receives_resolved_memory_budget(monkeypatch, placement, budget):
    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=lambda **kw: calls.append(kw)))
    VLLMRollout(TrainConfig(recipe_id="bf16-baseline-v1", worker_placement=placement))
    assert calls[0]["gpu_memory_utilization"] == budget
    assert calls[0]["distributed_executor_backend"] == "uni"
    assert calls[0]["enforce_eager"] is True


def test_megatron_output_keeps_batch_sequence_and_removes_vocab_padding():
    learner = MegatronLearner.__new__(MegatronLearner)
    learner.vocab_size = 10
    expected = torch.randn(2, 5, 16)

    def model(**kwargs):
        assert kwargs["runtime_gather_output"]
        assert kwargs["attention_mask"] is None
        assert kwargs["position_ids"].tolist() == [[0, 1, 2, 3, 4]] * 2
        return expected

    learner.model = model
    torch.testing.assert_close(learner.logits(torch.ones(2, 5, dtype=torch.long)), expected[..., :10])


def test_vllm_publication_failure_does_not_acknowledge_version():
    rollout = VLLMRollout.__new__(VLLMRollout)
    rollout.cfg = TrainConfig(recipe_id="bf16-baseline-v1")
    rollout.policy_version = PolicyVersion(0, rollout.cfg.recipe_id)

    def fail(*args, **kwargs):
        raise RuntimeError("injected incomplete refit")

    rollout.llm = SimpleNamespace(collective_rpc=fail)
    snapshot = WeightSnapshot(
        PolicyVersion(1, rollout.cfg.recipe_id), rollout.cfg.model, {"w": torch.ones(2)}
    )
    with pytest.raises(RuntimeError, match="incomplete"):
        rollout.install_weights(snapshot)
    assert rollout.policy_version is None


def test_vllm_worker_checks_fused_model_parameter_coverage(monkeypatch):
    extension = WeightLoaderExtension()
    model = torch.nn.Linear(2, 2, bias=False)
    # No real CUDA transfer here: test the coverage check after a loader returns.
    model.load_weights = lambda stream: {"other.weight"}
    extension.model_runner = SimpleNamespace(model=model)
    with pytest.raises(RuntimeError, match="Incomplete"):
        extension.qorerl_load_weights(encode_weight_tensors({"hf.weight": torch.ones(2, 2)}))
    model.load_weights = lambda stream: {"weight"}
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    assert extension.qorerl_load_weights(encode_weight_tensors({"hf.weight": torch.ones(2, 2)})) == 1


def test_vllm_uses_selected_token_logprob_and_stores_eos(monkeypatch):
    rollout = VLLMRollout.__new__(VLLMRollout)
    rollout.cfg = TrainConfig(group_size=2)
    rollout.policy_version = PolicyVersion(0, rollout.cfg.recipe_id)
    prompt = Prompt(4, (1, 3), "2")

    def generate(prompts, params, **kwargs):
        assert params[0].temperature == 1 and params[0].top_p == 1 and params[0].top_k == -1
        assert params[0].n == 2 and params[0].logprobs == 0
        return [
            SimpleNamespace(
                prompt_token_ids=[1, 3],
                outputs=[
                    SimpleNamespace(
                        index=i,
                        token_ids=[6, 2],
                        text="2",
                        finish_reason="stop",
                        logprobs=[{6: SimpleNamespace(logprob=-0.2)}, {2: SimpleNamespace(logprob=-0.3)}],
                    )
                    for i in range(2)
                ],
            )
        ]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    rollout.llm = SimpleNamespace(generate=generate)
    results = rollout.generate([prompt], rollout.policy_version, 42)
    assert [r.sample_id for r in results] == [0, 1]
    assert results[0].response_ids == (6, 2) and results[0].behavior_log_probs == (-0.2, -0.3)
