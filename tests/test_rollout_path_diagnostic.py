import json
from types import SimpleNamespace

import pytest
import torch

from scripts.b200.compare_rollout_paths import CaptureMixin, summarize
from scripts.b200.diagnose_logprobs import DiagnosticWorker


def test_capture_uses_executed_logits_and_restores_callable():
    logits = torch.tensor([[1.0, 2.0, -float("inf")]])

    def original():
        return logits

    model = SimpleNamespace(compute_logits=original)
    worker = CaptureMixin()
    worker.model_runner = SimpleNamespace(model=model)
    worker.path_capture_start([1])
    assert model.compute_logits() is logits
    rows = worker.path_capture_finish()
    assert model.compute_logits is original
    assert rows[0]["masked_logits"] == 1
    assert rows[0]["logprob"] == pytest.approx(logits.log_softmax(-1)[0, 1].item())
    worker.path_capture_start([1, 0])
    model.compute_logits()
    with pytest.raises(ValueError, match="Expected 2"):
        worker.path_capture_finish()
    assert model.compute_logits is original


def test_readback_detects_refit_failure_without_overwriting_weights(tmp_path):
    model = torch.nn.Linear(2, 1, bias=False)
    canonical = {"weight": model.weight.detach().clone() + 1}
    path = tmp_path / "weights.pt"
    torch.save(canonical, path)
    worker = DiagnosticWorker()
    worker.model_runner = SimpleNamespace(model=model)
    before = model.weight.detach().clone()
    with pytest.raises(ValueError, match="Weight readback failed"):
        worker.diagnostic_load(path, reload_weights=False)
    assert torch.equal(model.weight, before)
    torch.save({"weight": before}, path)
    assert worker.diagnostic_load(path, reload_weights=False)[0]["equal"]


def test_summary_rejects_missing_scores_and_preserves_failure_threshold(tmp_path):
    items = [
        {
            "step": i,
            "group_id": 0,
            "sample_id": 0,
            "dataset": dataset,
            "prompt_ids": [1],
            "response_ids": [2],
            "text": "fixed",
        }
        for i, dataset in enumerate(("arithmetic", "gsm8k"))
    ]
    q = [{**x, "logprobs": [-1.0], "raw_logprobs": [-1.0], "capture": [{}]} for x in items]
    v = [{**x, "logprobs": [-1.125], "raw_logprobs": [-1.125], "capture": [{}]} for x in items]
    for name, records in (("qorerl-original", q), ("qorerl-masked", q), ("verl", v)):
        (tmp_path / f"{name}.json").write_text(json.dumps(records))
    summarize(None, items, tmp_path)
    result = json.loads((tmp_path / "comparison.json").read_text())
    assert result["arithmetic"]["qorerl_vs_verl"]["above_0_1"] == 1
    assert result["gsm8k"]["verl_reported_vs_logits"]["max"] == 0
    v[0]["logprobs"] = []
    (tmp_path / "verl.json").write_text(json.dumps(v))
    with pytest.raises(ValueError, match="Incomplete per-token"):
        summarize(None, items, tmp_path)
