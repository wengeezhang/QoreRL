"""Calibration presentation reuses persisted evidence, with no model replay."""

import json

import pytest

from qorerl.observability.viewer import _html, export_report, load_report


def log(path, *events):
    path.write_text("".join(json.dumps(event) + "\n" for event in events))


def evaluation(*, identifier="eval-1", step=1):
    return {
        "event": "evaluated",
        "evaluation_id": identifier,
        "step": step,
        "policy": {"weight_version": step, "recipe_id": "before"},
        "sample_policy": {"weight_version": step - 1, "recipe_id": "before"},
        "optimizer_steps": step,
        "evaluation_seconds": 0.25,
        "evidence": [
            {
                "target": "model.layers.7.mlp.down_proj.weight",
                "action": "refresh",
                "status": "proposed",
                "current_relative_l2": 0.08,
                "candidate_relative_l2": 0.04,
                "outlier_score": 20,
                "threshold": 8,
                "fit_rows": 100,
                "heldout_rows": 20,
            },
            {
                "target": "model.layers.15.mlp.down_proj.weight",
                "status": "not_selected",
                "outlier_score": 2,
                "threshold": 8,
            },
        ],
    }


def decision(kind, *, candidate="candidate-1", identifier="eval-1"):
    return {
        "event": kind,
        "evaluation_id": identifier,
        "candidate_id": candidate,
        "step": 1,
        "policy": {"weight_version": 1, "recipe_id": "after" if kind == "applied" else "before"},
    }


def make_run(root, name):
    path = root / name
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps(
            {
                "learner_backend": "torch_test",
                "rollout_backend": "torch_test",
                "recipe_id": "smoothquant-mlp-down-v1",
            }
        )
    )
    return path


def model_evaluation():
    event = evaluation()
    event["evidence"][0].update(current_relative_l2=None, candidate_relative_l2=None)
    event["comparison"] = {
        "scope": "model_logits",
        "reference": "full_model_bf16",
        "activation_source": "full_model_bf16",
        "reference_execution": "cpu_fixture",
        "status": "proposed",
        "reason": None,
        "fit_rows": 100,
        "heldout_rows": 20,
        "current_relative_l2": 0.08,
        "candidate_relative_l2": 0.04,
        "min_relative_improvement": 0.1,
        "max_logits_relative_l2": None,
        "targets": [event["evidence"][0]["target"]],
    }
    return event


def test_model_comparison_has_one_logits_pair_and_separate_layer_discovery(tmp_path):
    run = make_run(tmp_path, "model")
    log(run / "calibration.jsonl", model_evaluation())
    report = load_report(run)
    [window] = report["calibration"]["evaluations"]
    assert not report["warnings"]
    assert window["comparison"]["relative_improvement"] == 0.5
    assert all(row["relative_improvement"] is None for row in window["evidence"])
    html = _html(report, live=False)
    assert "Final-logits error change" in html
    assert "model_logits" in html and "cpu_fixture" in html


@pytest.mark.parametrize(
    "updates",
    [
        {"candidate_relative_l2": 0.09},
        {"candidate_relative_l2": float("nan")},
        {"max_logits_relative_l2": 0.01},
        {"reference_execution": "unknown"},
        {"heldout_rows": 0},
        {"targets": []},
    ],
)
def test_malformed_or_unqualified_model_evidence_cannot_claim_success(tmp_path, updates):
    run = make_run(tmp_path, "model")
    event = model_evaluation()
    event["comparison"].update(updates)
    log(run / "calibration.jsonl", event)
    report = load_report(run)
    assert report["warnings"]
    assert not report["calibration"]["evaluations"]


def test_manual_resume_links_explicit_prior_runs_and_preserves_pairs(tmp_path):
    paused, accepted = [make_run(tmp_path, name) for name in ("paused", "accepted")]
    log(paused / "calibration.jsonl", evaluation(), decision("awaiting_review"))
    log(accepted / "calibration.jsonl", {**decision("applied"), "apply_publish_seconds": 0.12})
    assert not load_report(accepted)["calibration"]["evaluations"]
    report = load_report(accepted, related_runs=[paused])
    [window] = report["calibration"]["evaluations"]
    assert window["decision"] == "applied"
    assert window["source"] == "cpu_simulation"
    assert window["evidence"][0]["relative_improvement"] == 0.5
    assert window["evidence"][1]["current_relative_l2"] is None
    assert window["decisions"][-1]["apply_publish_seconds"] == 0.12
    assert not report["warnings"]
    # An untrusted checkpoint path in an event is never opened automatically.
    log(accepted / "calibration.jsonl", {**decision("applied"), "source_checkpoint": str(paused)})
    assert not load_report(accepted)["calibration"]["evaluations"]


def test_distinct_windows_and_explicit_resume_branches_are_not_merged(tmp_path):
    paused, accepted, rejected = [make_run(tmp_path, n) for n in ("paused", "accepted", "rejected")]
    log(
        paused / "calibration.jsonl",
        evaluation(),
        decision("awaiting_review"),
        evaluation(identifier="eval-2", step=2),
    )
    log(accepted / "calibration.jsonl", decision("applied"))
    log(rejected / "calibration.jsonl", decision("rejected"))
    windows = load_report(accepted, related_runs=[paused, rejected])["calibration"]["evaluations"]
    assert [w["decision"] for w in windows] == ["multiple_branches", "evaluated"]
    assert windows[0]["policy"]["weight_version"] != windows[1]["policy"]["weight_version"]


def test_old_logs_join_by_candidate_id_without_guessing_across_runs(tmp_path):
    paused, accepted = [make_run(tmp_path, n) for n in ("paused", "accepted")]
    e, awaiting, applied = evaluation(), decision("awaiting_review"), decision("applied")
    awaiting.pop("policy")  # Older awaiting_review events contained no policy.
    for event in (e, awaiting, applied):
        event.pop("evaluation_id")
    log(paused / "calibration.jsonl", e, awaiting)
    log(accepted / "calibration.jsonl", applied)
    assert (
        load_report(accepted, related_runs=[paused])["calibration"]["evaluations"][0]["decision"] == "applied"
    )
    applied["candidate_id"] = "unrelated"
    log(accepted / "calibration.jsonl", applied)
    assert (
        load_report(accepted, related_runs=[paused])["calibration"]["evaluations"][0]["decision"]
        == "awaiting_review"
    )


def test_partial_lines_invalid_values_and_incident_remain_visible(tmp_path):
    run = make_run(tmp_path, "paused")
    bad = evaluation(identifier="bad")
    bad["evidence"][0]["candidate_relative_l2"] = -1
    log(run / "calibration.jsonl", evaluation(), bad)
    with (run / "calibration.jsonl").open("a") as stream:
        stream.write('{"event":')
    (run / "incident.json").write_text("{}")
    report = load_report(run)
    assert len(report["calibration"]["evaluations"]) == 1
    assert any("invalid candidate_relative_l2" in w for w in report["warnings"])
    assert any("incident.json" in w for w in report["warnings"])


def test_export_is_standalone_and_escapes_evidence(tmp_path):
    run = make_run(tmp_path, "paused")
    event = evaluation()
    event["evidence"][0]["reason"] = "</script><script>alert(1)</script>"
    log(run / "calibration.jsonl", event)
    output = tmp_path / "report.html"
    export_report(run, output)
    html = output.read_text()
    assert "Calibration evidence" in html
    assert 'data-live="false"' in html
    assert "CPU SIMULATION · NOT GPU VALIDATION" in html
    assert "\\u003c/script>" in html
    assert "<script>alert(1)</script>" not in html
    assert 'src="data:image/png;base64,' in html
    assert "__QORERL_" not in html


def test_empty_smoothquant_run_uses_calibration_view(tmp_path):
    run = make_run(tmp_path, "starting")
    assert load_report(run)["calibration"] == {"events": [], "evaluations": []}


def test_existing_probe_view_remains_accessible_when_discovery_is_also_enabled():
    report = {
        "metadata": {"recipe_id": "mxfp8-hadamard-mlp-down-v1"},
        "records": [{}],
        "calibration": {"evaluations": [], "events": []},
        "warnings": [],
    }
    assert "Recipe Insights" in _html(report, live=False)
    assert "Calibration evidence" in _html(report, live=False, view="calibration")
    report["metadata"]["recipe_id"] = "smoothquant-mlp-down-v1"
    assert "Calibration evidence" in _html(report, live=False)
    assert "Recipe Insights" in _html(report, live=False, view="probes")


def test_head_to_head_selective_and_local_shadow_report_validates_and_renders(tmp_path):
    from pathlib import Path

    run = make_run(tmp_path, "selective")
    event = model_evaluation()
    l7 = "model.layers.7.mlp.down_proj.weight"
    l15 = "model.layers.15.mlp.down_proj.weight"
    event["comparison"].update(
        candidate_strategy="selective",
        factor_mode="both",
        current_kl=0.0042,
        candidate_kl=0.0031,
        select_rows=32,
        select_current_relative_l2=0.075,
        select_candidate_relative_l2=0.042,
        selected_candidate="only_L7:power_of_two",
        coverage={
            "sampling_strategy": "balanced",
            "split_granularity": "prompt_group",
            "prompt_groups": 4,
            "fit_prompt_rows": 0,
            "fit_response_rows": 64,
            "select_prompt_rows": 0,
            "select_response_rows": 32,
            "select_rows": 32,
            "heldout_prompt_rows": 0,
            "heldout_response_rows": 32,
        },
        candidates=[
            {
                "label": "only_L7:power_of_two",
                "kind": "single_layer",
                "factor_mode": "power_of_two",
                "targets": [l7],
                "status": "evaluated",
                "select_relative_l2": 0.042,
                "heldout_relative_l2": 0.04,
                "heldout_kl": 0.0031,
                "selected": True,
            },
            {
                "label": "all_fitted:continuous",
                "kind": "all_layers",
                "factor_mode": "continuous",
                "targets": [l7, l15],
                "status": "evaluated",
                "select_relative_l2": 0.088,
                "heldout_relative_l2": 0.091,
                "heldout_kl": 0.0055,
                "selected": False,
            },
        ],
        local_shadow={
            "activation_source": "live_recipe",
            "status": "no_gain",
            "targets": [],
            "select_relative_l2": 0.075,
            "heldout_relative_l2": 0.08,
            "heldout_kl": 0.0042,
            "relative_improvement": 0.0,
            "layers": [
                {
                    "target": l7,
                    "layer": 7,
                    "action": "refresh",
                    "selection": "outlier",
                    "outlier_score": 19.5,
                    "threshold": 8.0,
                    "alpha": 0.5,
                    "fit_rows": 64,
                    "heldout_rows": 32,
                    "status": "no_gain",
                    "reason": None,
                    "current_relative_l2": 0.031,
                    "candidate_relative_l2": 0.0312,
                    "direct_low_precision_relative_l2": None,
                    "relative_improvement": -0.0064516129032258064,
                }
            ],
        },
    )
    log(run / "calibration.jsonl", event)
    report = load_report(run)
    assert not report["warnings"]
    [window] = report["calibration"]["evaluations"]
    assert window["comparison"]["selected_candidate"] == "only_L7:power_of_two"
    assert window["comparison"]["local_shadow"]["status"] == "no_gain"
    html = _html(report, live=False)
    assert "Held-out full-model logits: local vs model candidates" in html
    assert "Method &amp; candidate comparison on held-out model reference" in html
    assert "Method / candidate (select rank)" in html
    assert "④ In selected candidate?" in html
    assert "Bundle gate outcome" in html
    assert "layers-window-badge" in html and "candidates-window-badge" in html
    assert "Calibration window" in html and "Run segment" in html
    assert "only_L7:power_of_two" in html

    # Select-only non-selected candidates (heldout=None) and max_singleton_layers validate cleanly.
    fast_event = json.loads(json.dumps(event))
    fast_event["comparison"]["max_singleton_layers"] = 1
    fast_event["comparison"]["candidates"][1]["heldout_relative_l2"] = None
    fast_event["comparison"]["candidates"][1]["heldout_kl"] = None
    log(run / "calibration.jsonl", fast_event)
    fast_report = load_report(run)
    assert not fast_report["warnings"]
    assert fast_report["calibration"]["evaluations"][0]["comparison"]["max_singleton_layers"] == 1
    fast_html = _html(fast_report, live=False)
    assert "Skipped (select-only)" in fast_html

    # Selected winner missing heldout_relative_l2 must still be rejected as malformed.
    missing_winner_hold = json.loads(json.dumps(fast_event))
    missing_winner_hold["comparison"]["candidates"][0]["heldout_relative_l2"] = None
    log(run / "calibration.jsonl", missing_winner_hold)
    assert load_report(run)["warnings"]

    # Reject spoofed selective proposal that did not beat current on select split.
    spoofed = json.loads(json.dumps(event))
    spoofed["comparison"]["select_candidate_relative_l2"] = 0.076
    log(run / "calibration.jsonl", spoofed)
    bad_report = load_report(run)
    assert bad_report["warnings"] and not bad_report["calibration"]["evaluations"]

    # Historical B200 evidence continues to load cleanly with zero warnings.
    b200_root = Path(__file__).resolve().parents[1] / "docs/experiments/2026-11-29-b200-calibration/evidence"
    b200_report = load_report(
        b200_root / "04-smoothquant-resume",
        related_runs=[b200_root / "03-smoothquant-r2"],
    )
    assert not b200_report["warnings"]
    assert len(b200_report["calibration"]["evaluations"]) == 3

    # Historical 2026-12-03 Qwen3-8B 4-arm selective evidence (legacy relative_l2) also loads cleanly.
    b200_8b_run = (
        Path(__file__).resolve().parents[1]
        / "docs/experiments/2026-12-03-b200-qwen3-8b-4arms/evidence/04-selective-sq/run"
    )
    b200_8b_report = load_report(b200_8b_run)
    assert not b200_8b_report["warnings"]
    assert len(b200_8b_report["calibration"]["evaluations"]) == 4

    # Native 2026-12-04 Qwen3-8B KL-gated selective B200 evidence also loads cleanly.
    b200_8b_kl_run = (
        Path(__file__).resolve().parents[1]
        / "docs/experiments/2026-12-04-b200-qwen3-8b-kl-gate/evidence/04-selective-sq/run"
    )
    b200_8b_kl_report = load_report(b200_8b_kl_run)
    assert not b200_8b_kl_report["warnings"]
    assert len(b200_8b_kl_report["calibration"]["evaluations"]) == 4
    assert all(
        ev["comparison"]["logits_metric"] == "kl"
        for ev in b200_8b_kl_report["calibration"]["evaluations"]
    )

    # Native 2026-12-05 Qwen3-8B NVFP4 KL-gated + frozen-probe B200 evidence also loads cleanly.
    b200_8b_nvfp4_run = (
        Path(__file__).resolve().parents[1]
        / "docs/experiments/2026-12-05-b200-qwen3-8b-nvfp4/evidence/03-nvfp4-selective-sq/run"
    )
    b200_8b_nvfp4_report = load_report(b200_8b_nvfp4_run)
    assert not b200_8b_nvfp4_report["warnings"]
    assert len(b200_8b_nvfp4_report["calibration"]["evaluations"]) == 5
    assert all(
        ev["comparison"]["frozen_probe"]["digest"] == "d3ea736bd9df5023"
        for ev in b200_8b_nvfp4_report["calibration"]["evaluations"]
    )

    # KL-gated selective comparison validates KL improvement (even if L2 rises) and rejects KL regressions.
    kl_event = json.loads(json.dumps(event))
    kl_event["comparison"].update(
        logits_metric="kl",
        max_logits_kl=0.01,
        current_relative_l2=0.040,
        candidate_relative_l2=0.045,  # L2 slightly worse, allowed under KL gate
        current_kl=0.0042,
        candidate_kl=0.0021,
        select_current_kl=0.0040,
        select_candidate_kl=0.0020,
    )
    kl_event["comparison"]["candidates"][0].update(
        select_kl=0.0020, heldout_relative_l2=0.045, heldout_kl=0.0021
    )
    kl_event["comparison"]["candidates"][1].update(select_kl=0.0060)
    log(run / "calibration.jsonl", kl_event)
    kl_report = load_report(run)
    assert not kl_report["warnings"]
    [kl_win] = kl_report["calibration"]["evaluations"]
    assert kl_win["comparison"]["logits_metric"] == "kl"
    assert kl_win["comparison"]["kl_relative_improvement"] == pytest.approx(0.5)
    kl_html = _html(kl_report, live=False)
    assert "Final-logits KL change" in kl_html

    bad_kl_event = json.loads(json.dumps(kl_event))
    bad_kl_event["comparison"].update(
        current_relative_l2=0.080,
        candidate_relative_l2=0.040,  # L2 improved, but KL regressed!
        current_kl=0.0021,
        candidate_kl=0.0042,
    )
    bad_kl_event["comparison"]["candidates"][0]["heldout_kl"] = 0.0042
    log(run / "calibration.jsonl", bad_kl_event)
    bad_kl_report = load_report(run)
    assert bad_kl_report["warnings"] and not bad_kl_report["calibration"]["evaluations"]

    # Multi-alpha candidates and frozen_probe metadata pass strict schema validation cleanly.
    fp_event = json.loads(json.dumps(kl_event))
    fp_event["comparison"]["alpha_candidates"] = [0.25, 0.5]
    fp_event["comparison"]["candidates"][0]["alpha"] = 0.25
    fp_event["comparison"]["candidates"][1]["alpha"] = 0.5
    fp_event["comparison"]["frozen_probe"] = {
        "rows": 64,
        "sequences": 4,
        "digest": "0123456789abcdef",
        "status": "evaluated",
        "uncalibrated_relative_l2": 0.050,
        "uncalibrated_kl": 0.0060,
        "current_relative_l2": 0.042,
        "current_kl": 0.0040,
        "candidate_relative_l2": 0.045,
        "candidate_kl": 0.0020,
        "kl_relative_improvement": 0.5,
    }
    log(run / "calibration.jsonl", fp_event)
    fp_report = load_report(run)
    assert not fp_report["warnings"]
    [fp_win] = fp_report["calibration"]["evaluations"]
    assert fp_win["comparison"]["alpha_candidates"] == [0.25, 0.5]
    assert fp_win["comparison"]["frozen_probe"]["digest"] == "0123456789abcdef"
    assert fp_win["comparison"]["frozen_probe"]["kl_relative_improvement"] == pytest.approx(0.5)
