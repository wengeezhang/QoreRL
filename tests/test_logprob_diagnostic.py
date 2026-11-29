"""Protect the measurement path from silently changing token contexts/probabilities."""

import json
from types import SimpleNamespace

import pytest
import torch

from scripts.b200.diagnose_logprobs import DiagnosticWorker, records, score
from scripts.b200.operator_replay import canonical_qkv, tensors
from scripts.b200.summarize_logprob_diagnostic import compare


def test_capture_records_unmodified_logits_and_removes_hook(tmp_path):
    class Head(torch.nn.Module):
        def forward(self, weight, hidden):
            return hidden.clone()

    head = Head()
    worker = DiagnosticWorker()
    worker.model_runner = SimpleNamespace(
        model=SimpleNamespace(logits_processor=head, model=SimpleNamespace(layers=[]))
    )
    path = tmp_path / "raw.pt"
    worker.diagnostic_capture(str(path))
    raw = torch.tensor([[0.0, 1.0, 2.0], [2.0, 1.0, 0.0]])
    for i in range(2):
        output = head(None, raw[i : i + 1])
        output.fill_(-100)  # Sampling can mutate logits after the capture hook.
    assert worker.diagnostic_finish() == 2
    assert not head._forward_hooks
    saved = torch.load(path, weights_only=True)
    assert torch.equal(saved, raw)
    assert score(saved, [2, 1]) == pytest.approx([-0.40760595, -1.40760595])


def test_comparison_rejects_different_contexts():
    item = dict(
        step=6, group_id=24, sample_id=0, prompt_ids=[1], response_ids=[2], logprobs=[-0.5], text="test"
    )
    with pytest.raises(ValueError, match="different contexts"):
        compare([item], [{**item, "prompt_ids": [3]}], "logprobs", "logprobs")


def test_capture_rejects_multiple_requests(tmp_path):
    worker = DiagnosticWorker()
    head = torch.nn.Identity()
    worker.model_runner = SimpleNamespace(
        model=SimpleNamespace(logits_processor=head, model=SimpleNamespace(layers=[]))
    )
    worker.diagnostic_capture(str(tmp_path / "raw.pt"))
    with pytest.raises(ValueError, match="one active request"):
        head(torch.zeros(2, 3))


def test_initial_checkpoint_replay_rejects_post_update_trajectories(tmp_path):
    (tmp_path / "metrics.jsonl").write_text(
        json.dumps({"step": 5, "optimizer_steps": 0})
        + "\n"
        + json.dumps({"step": 6, "optimizer_steps": 1})
        + "\n"
    )
    (tmp_path / "trajectories.jsonl").write_text(
        json.dumps({"step": 6, "trajectories": [{"sample_id": 0}]}) + "\n"
    )
    # Step 6's rollout preceded the first optimizer update in that batch.
    assert records(tmp_path, [6]) == [{"step": 6, "sample_id": 0}]
    with pytest.raises(ValueError, match="follows an optimizer update"):
        records(tmp_path, [7])
    with pytest.raises(ValueError, match="no saved trajectories"):
        records(tmp_path, [2])


def test_qkv_comparison_undoes_group_interleaving():
    # Two KV groups, each holding two Q heads followed by one K and one V.
    config = SimpleNamespace(num_attention_heads=4, num_query_groups=2, kv_channels=1)
    interleaved = torch.tensor([[[10, 11, 20, 30, 12, 13, 21, 31]]])
    assert canonical_qkv(interleaved, config).tolist() == [[10, 11, 12, 13, 20, 21, 30, 31]]


def test_operator_capture_owns_storage():
    value = torch.tensor([1.0], requires_grad=True)
    captured = tensors({"input": (value,)})
    with torch.no_grad():
        value.fill_(9)
    assert captured["input"][0].item() == 1
    assert not captured["input"][0].requires_grad
