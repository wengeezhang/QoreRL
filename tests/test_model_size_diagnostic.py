from scripts.b200.compare_model_size import select_records


def test_cross_model_selection_preserves_failures_without_reusing_behavior_scores():
    arithmetic = [
        {
            "step": 6,
            "group_id": 24,
            "sample_id": 2,
            "prompt_ids": [1, 2],
            "response_ids": [3, 4],
            "behavior_log_probs": [-1.0, -2.0],
            "logprobs": [-3.0, -4.0],
        }
    ]
    gsm8k = [
        {
            "step": 1,
            "group_id": 4,
            "sample_id": i,
            "prompt_ids": [5, 6],
            "response_ids": list(range(200)),
            "behavior_log_probs": [-1.0] * 200,
        }
        for i in range(2)
    ]
    selected = select_records(arithmetic, gsm8k)
    assert len(selected) == 2
    assert selected[0]["response_ids"] == [3, 4]
    assert selected[0]["step"] == 6
    assert selected[1]["step"] == 1001
    assert selected[1]["sample_id"] == 0
    assert len(selected[1]["response_ids"]) == 128
    assert all("behavior_log_probs" not in row and "logprobs" not in row for row in selected)
    assert len(gsm8k[0]["response_ids"]) == 200
    assert "behavior_log_probs" in arithmetic[0]


def test_summary_checks_reported_scores_and_decomposes_logit_gap(tmp_path):
    import json

    import torch

    from scripts.b200.compare_model_size import summarize

    base = tmp_path / "8b"
    rollout = base / "batch-invariant"
    rollout.mkdir(parents=True)
    learner_rows, rollout_rows = [], []
    for i, dataset in enumerate(("arithmetic", "gsm8k")):
        row = {
            "step": i,
            "group_id": 0,
            "sample_id": 0,
            "dataset": dataset,
            "prompt_ids": [1],
            "response_ids": [0],
            "text": "fixed context",
        }
        left = torch.tensor([[1.0, 2.0]])
        right = torch.tensor([[1.25, 2.0]])
        left_lp = left.log_softmax(-1)[0, 0].item()
        right_lp = right.log_softmax(-1)[0, 0].item()
        learner_rows.append({**row, "logprobs": [left_lp]})
        rollout_rows.append(
            {
                **row,
                "decode_logprobs": [right_lp],
                "prompt_logprobs": [right_lp],
                "reported_decode_logprobs": [right_lp + 0.125],
            }
        )
        name = f"{i}-0-0"
        torch.save({"logits": left}, base / f"learner-False-{name}.pt")
        torch.save(right, rollout / f"rollout-decode-default-{name}.pt")
        torch.save({0: torch.tensor([1.0])}, base / f"learner-layers-False-{name}.pt")
        torch.save({0: torch.tensor([1.25])}, rollout / f"rollout-decode-default-{name}.pt.layers.pt")
    (base / "learner-head-default.json").write_text(json.dumps(learner_rows))
    (rollout / "rollout-head-default.json").write_text(json.dumps(rollout_rows))
    summarize(tmp_path, "8b")
    result = json.loads((base / "comparison.json").read_text())["batch-invariant"]["arithmetic"]
    assert result["rollout_reported_vs_recomputed"]["above_0_1"] == 1
    assert result["rollout_prefill_vs_decode"]["max"] == 0
    decomposition = result["worst_logprob_decomposition"]
    assert (
        abs(
            decomposition["target_logit_delta"]
            - decomposition["logsumexp_delta"]
            - decomposition["logprob_delta"]
        )
        < 1e-6
    )
    assert result["logits_per_sequence"][0]["max_abs"] == 0.25


def test_reference_loader_executes_helpers_without_trainer_imports(tmp_path):
    import hashlib

    from scripts.b200.compare_verl_forward import reference_functions

    util = "from verl.utils.device import is_npu_available\nVALUE = 3\ndef helper(x):\n    return x + VALUE\n"
    forward = (
        "from .util import helper\ndef gptmodel_forward_model_engine(x):\n"
        "    return helper(x), is_npu_available, __file__\n"
    )
    (tmp_path / "util.py").write_text(util)
    (tmp_path / "model_forward.py").write_text(forward)
    fn, hashes = reference_functions(tmp_path)
    value, npu, path = fn(4)
    assert value == 7 and npu is False
    assert path == str(tmp_path / "model_forward.py")
    assert hashes["util.py"] == hashlib.sha256(util.encode()).hexdigest()
