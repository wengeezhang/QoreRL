"""Joint model selection, reference execution, and provisional-state isolation on CPU."""

import io
from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from qorerl.engines.calibration_replay import CalibrationReplay
from qorerl.engines.factory import make_learner_engine, make_rollout_engine
from qorerl.recipes.calibration import CalibrationConfig
from qorerl.recipes.smoothquant import apply_candidate, prepare_smoothquant_candidate
from qorerl.recipes.state import down_proj_name
from qorerl.training.config import TrainConfig
from qorerl.training.contracts import TrainingBatch
from qorerl.training.objective import compute_group_advantages
from qorerl.training.tasks import CopyTask, exact_match_rewards


def setup(*, recipe_options=None, **calibration):
    cfg = TrainConfig(
        learner_backend="torch_test",
        rollout_backend="torch_test",
        model="cpu-fixture",
        recipe_id="mxfp8-smoothquant-mlp-down-v1",
        group_size=8,
        max_new_tokens=1,
        recipe_options=recipe_options or {},
        recipe_calibration={"evaluation_scope": "model_logits", **calibration},
    )
    learner, rollout = make_learner_engine(cfg), make_rollout_engine(cfg)
    policy = rollout.install_weights(learner.export_weights())
    prompts = CopyTask().batch(1, cfg.prompts_per_step, cfg.seed)
    trajectories = rollout.generate(prompts, policy, cfg.seed + 1000003)
    rewards = exact_match_rewards(prompts, trajectories)
    batch = TrainingBatch(trajectories, rewards, compute_group_advantages(rewards, cfg.group_size), policy)
    learner.update(batch)
    return cfg, learner, batch


def snapshot(learner):
    return torch.load(io.BytesIO(learner.checkpoint()), weights_only=True)


def assert_unchanged(actual, expected):
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            assert_unchanged(actual[key], expected[key])
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected, strict=True):
            assert_unchanged(a, b)
    else:
        assert actual == expected


def test_joint_comparison_uses_bf16_capture_and_actual_model_logits():
    cfg, learner, batch = setup()
    before = snapshot(learner)
    installed = learner.recipe_installation
    replay = CalibrationReplay(learner, batch.trajectories, cfg.calibration.max_rows)
    reference_inputs, reference = replay.run(reference=True, collect_inputs=True)
    current_inputs, current = replay.run(collect_inputs=True)
    # The downstream input changes when the upstream low-precision projection is bypassed.
    assert not torch.equal(reference_inputs[down_proj_name(1)], current_inputs[down_proj_name(1)])
    result = learner.prepare_candidate(batch)
    assert result.candidate is not None and result.comparison["status"] == "proposed"
    assert result.comparison["reference_execution"] == "cpu_fixture"
    assert all(row["current_relative_l2"] is None for row in result.evidence)
    assert len(result.candidate["scales"]) == 2  # Complete fitted combination, no local-error filter.
    proposal_state = deepcopy(learner.recipe_state)
    apply_candidate(cfg, proposal_state, result.candidate)
    candidate_inputs, candidate = replay.run(state=proposal_state, collect_inputs=True)
    assert not torch.equal(candidate_inputs[down_proj_name(1)], current_inputs[down_proj_name(1)])
    norm = reference.double().norm()
    for name, logits in (("current_relative_l2", current), ("candidate_relative_l2", candidate)):
        expected = ((logits.double() - reference.double()).norm() / norm).item()
        assert result.comparison[name] == pytest.approx(expected)
    assert current.shape[0] == result.comparison["heldout_rows"] == replay.heldout_rows
    assert result.comparison["candidate_relative_l2"] < result.comparison["current_relative_l2"]
    assert_unchanged(snapshot(learner), before)
    assert installed.state is learner.recipe_state and installed.calibrator is None
    assert not installed.reference_mode


@pytest.mark.parametrize(
    "overrides,status",
    [
        ({"min_relative_improvement": 1.0}, "no_gain"),
        ({"max_logits_relative_l2": 0.0}, "error_cap_exceeded"),
    ],
)
def test_joint_threshold_rejection_does_not_change_live_state(overrides, status):
    _, learner, batch = setup(**overrides)
    before = snapshot(learner)
    result = learner.prepare_candidate(batch)
    assert result.candidate is None and result.comparison["status"] == status
    assert any(row["status"] == "model_rejected" for row in result.evidence)
    assert_unchanged(snapshot(learner), before)


@pytest.mark.parametrize("failure", ["nan", "backend"])
def test_failed_candidate_replay_restores_state_rng_modes_and_observers(monkeypatch, failure):
    _, learner, batch = setup()
    installation = learner.recipe_installation
    active = learner.recipe_state.active_identity
    before = snapshot(learner)
    original_logits = learner.logits
    sentinel = object()
    installation.observer = sentinel
    learner.model.train()  # Replay must restore each module's incoming mode.
    learner.model.head.eval()
    modes = [m.training for m in learner.model.modules()]

    def logits(ids):
        torch.rand(1)  # Even a failing provisional run must preserve the caller's RNG.
        if installation.state.active_identity != active:
            if failure == "backend":
                raise RuntimeError("backend failure during candidate replay")
            return torch.full((1, ids.shape[1], 14), float("nan"))
        return original_logits(ids)

    monkeypatch.setattr(learner, "logits", logits)
    if failure == "backend":
        with pytest.raises(RuntimeError, match="backend failure"):
            learner.prepare_candidate(batch)
    else:
        result = learner.prepare_candidate(batch)
        assert result.candidate is None and result.comparison["status"] == "invalid_candidate"
        assert result.comparison["candidate_relative_l2"] is None
    assert installation.state is learner.recipe_state
    assert installation.observer is sentinel and installation.calibrator is None
    assert not installation.reference_mode
    assert [m.training for m in learner.model.modules()] == modes
    assert_unchanged(snapshot(learner), before)


def test_reference_bypasses_every_low_precision_target_including_noneditable_layers(monkeypatch):
    cfg, _, batch = setup()
    cfg = replace(cfg, recipe_options={"layers": [0, 1], "smoothquant_layers": [1]})
    learner = make_learner_engine(cfg)
    replay = CalibrationReplay(learner, batch.trajectories, 5)

    def fail(*args):
        raise RuntimeError("low precision was executed")

    monkeypatch.setattr(learner.recipe_installation, "linear", fail)
    samples, logits = replay.run(reference=True, collect_inputs=True)
    assert set(samples) == {down_proj_name(1)}
    assert samples[down_proj_name(1)].shape[0] == 5
    assert logits.shape[0] == 3
    with pytest.raises(RuntimeError, match="low precision was executed"):
        replay.run()
    assert not learner.recipe_installation.reference_mode


def test_joint_fit_can_activate_smoothing_only_inside_low_precision_scope():
    cfg, learner, batch = setup(
        recipe_options={"layers": [0, 1], "smoothquant_layers": [1], "allow_layer_expansion": True}
    )
    result = learner.prepare_candidate(batch)
    assert result.candidate is not None
    assert set(result.comparison["targets"]) == {down_proj_name(0), down_proj_name(1)}
    assert {row["target"]: row["action"] for row in result.evidence} == {
        down_proj_name(0): "activate",
        down_proj_name(1): "refresh",
    }
    assert set(learner.recipe_state.smoothing_factors) == {down_proj_name(1)}
    learner.apply_candidate(result.candidate)
    assert set(learner.recipe_state.smoothing_factors) == {down_proj_name(0), down_proj_name(1)}
    assert down_proj_name(2) not in learner.recipe_state.targets


def test_individually_better_projections_can_fail_the_joint_gate(monkeypatch):
    """Controlled cancellation: +1/-1 local errors cancel; +0.5/-0.25 do not."""
    from qorerl.recipes import smoothquant_model

    cfg, learner, batch = setup(discover_outliers=False)
    names = [down_proj_name(i) for i in (0, 1)]
    x = torch.full((4, 32), 4, dtype=torch.bfloat16)
    w = torch.eye(32, dtype=torch.bfloat16)
    # Each synthetic projection improves locally under its fitted factor S=2.
    for offset in (1.0, -1.0):

        def kernel(a, b):
            scaled = float(b[0, 0]) > 1
            error = (0.5 if offset > 0 else -0.25) if scaled else offset
            return torch.nn.functional.linear(a, b) + error

        factors, [row] = prepare_smoothquant_candidate(
            {names[0]: w},
            {names[0]: x},
            {names[0]: torch.ones(32)},
            CalibrationConfig(discover_outliers=False),
            fprop=kernel,
        )
        assert factors and row["candidate_relative_l2"] < row["current_relative_l2"]

    def fit(*args):
        return {n: torch.full((32,), 2.0) for n in names}, [
            {"target": n, "status": "fitted", "current_relative_l2": None, "candidate_relative_l2": None}
            for n in names
        ]

    class Replay:
        fit_rows, heldout_rows, reference_execution = 2, 2, "cpu_fixture"

        def run(self, *, reference=False, state=None, collect_inputs=False):
            base = torch.full((2, 32), 4.0)
            # Two identity layers: current +1 then -1; candidate +0.5 then -0.25.
            output = base if reference else (base + 0.5 - 0.25 if state else base + 1 - 1)
            return {n: x for n in names}, output

    monkeypatch.setattr(smoothquant_model, "_fit_joint_factors", fit)
    result = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, Replay()
    )
    assert result.candidate is None and result.comparison["status"] == "no_gain"
    assert result.comparison["current_relative_l2"] == 0
    assert result.comparison["candidate_relative_l2"] > 0
    assert all(row["status"] == "model_rejected" for row in result.evidence)


@pytest.mark.parametrize(
    "options",
    [
        {"evaluation_scope": "unknown"},
        {"evaluation_scope": "model_logits", "discovery_only": True},
        {"evaluation_scope": "model_logits", "max_activation_relative_l2": 0.1},
        {"max_logits_relative_l2": 0.1},
        {"evaluation_scope": "model_logits", "max_logits_relative_l2": float("nan")},
        {"sampling_strategy": "random"},
        {"candidate_strategy": "selective"},
        {"factor_mode": "both"},
        {"evaluation_scope": "model_logits", "factor_mode": "both"},
        {"compare_local": True},
        {"evaluation_scope": "model_logits", "candidate_strategy": "selective", "max_rows": 2},
    ],
)
def test_invalid_scope_and_threshold_combinations(options):
    with pytest.raises(ValueError):
        CalibrationConfig(**options)


def test_balanced_sampling_covers_all_prompt_groups_and_prioritizes_responses():
    from types import SimpleNamespace

    cfg, learner, _ = setup(
        sampling_strategy="balanced", candidate_strategy="selective", max_rows=128
    )
    trajectories = [
        SimpleNamespace(
            group_id=gid,
            sample_id=sid,
            prompt_ids=tuple([1 + (gid % 4)] * 110),
            response_ids=tuple([4 + ((gid + sid + pos) % 8) for pos in range(48)] + [2]),
        )
        for gid in range(4)
        for sid in range(2)
    ]
    prefix_replay = CalibrationReplay(
        learner, trajectories, 128, sampling_strategy="prefix", use_select=True
    )
    assert prefix_replay.coverage["prompt_groups"] == 1
    assert prefix_replay.coverage["fit_response_rows"] == 0

    balanced = CalibrationReplay(learner, trajectories, 128)
    cov = balanced.coverage
    assert cov["sampling_strategy"] == "balanced"
    assert cov["split_granularity"] == "prompt_group"
    assert cov["prompt_groups"] == 4
    assert cov["fit_prompt_rows"] == 0 and cov["fit_response_rows"] == 64
    assert cov["select_prompt_rows"] == 0 and cov["select_response_rows"] == 32
    assert cov["heldout_prompt_rows"] == 0 and cov["heldout_response_rows"] == 32
    assert set(balanced.fit_indices).isdisjoint(balanced.select_indices)
    assert set(balanced.fit_indices).isdisjoint(balanced.heldout_indices)
    assert set(balanced.select_indices).isdisjoint(balanced.heldout_indices)


def test_selective_model_search_rescues_single_layer_and_records_true_local_shadow(monkeypatch):
    """Mirror the B200 failure mode: 4-layer/2-layer bundle regresses, single layer wins."""
    from qorerl.recipes import smoothquant_model

    cfg, learner, _ = setup(
        recipe_options={"layers": [0, 1], "smoothquant_layers": [1], "allow_layer_expansion": True},
        sampling_strategy="balanced",
        candidate_strategy="selective",
        factor_mode="both",
        compare_local=True,
        min_relative_improvement=0.05,
    )
    l0, l1 = down_proj_name(0), down_proj_name(1)
    # 4 groups x 4 response rows = 16 rows -> fit=8 (groups 0,1), select=4 (group 2), heldout=4 (group 3).
    from types import SimpleNamespace

    trajectories = [
        SimpleNamespace(
            group_id=g,
            sample_id=0,
            prompt_ids=(1, 4 + g),
            response_ids=(5, 6, 7, 8, 2),
        )
        for g in range(4)
    ]
    replay = CalibrationReplay(learner, trajectories, 16)
    assert replay.coverage["split_granularity"] == "prompt_group"
    assert (replay.fit_rows, replay.select_rows, replay.heldout_rows) == (8, 4, 4)

    ref_sel = torch.tensor([[4.0, 0.0, 0.0, 0.0]] * 4)
    ref_hold = torch.tensor([[4.0, 0.0, 0.0, 0.0]] * 4)

    def fake_run_splits(*, reference=False, state=None, collect_inputs=False):
        inputs = {}
        if collect_inputs:
            x = torch.ones((16, 32), dtype=torch.bfloat16)
            x[:, 0] = 32.0 if reference else 24.0
            inputs = {l0: x.clone(), l1: x.clone()}
        if reference:
            return inputs, ref_sel.clone(), ref_hold.clone()
        active = set(state.smoothing_factors) if state is not None else {l1}
        changed_l0 = l0 in active
        changed_l1 = l1 in active and state is not None and not torch.all(state.smoothing_factors[l1] == 1)
        if not changed_l0 and not changed_l1:
            # Current baseline error = 1.0 on each coordinate 1.
            offset = 1.0
        elif changed_l0 and not changed_l1:
            # Single-layer L0 activation sharply reduces full-model error!
            offset = 0.4
        elif not changed_l0 and changed_l1:
            # Refreshing L1 alone worsens full-model error.
            offset = 1.3
        else:
            # Jointly modifying both L0 and L1 regresses worse than baseline (+20%).
            offset = 1.2
        sel = ref_sel.clone()
        hold = ref_hold.clone()
        sel[:, 1] = offset
        hold[:, 1] = offset
        return inputs, sel, hold

    monkeypatch.setattr(replay, "run_splits", fake_run_splits)
    # Local operator FPROP: make L0 look slightly worse locally while L1 looks slightly better locally!
    def misleading_local_fprop(x, w):
        out = torch.nn.functional.linear(x.float(), w.float())
        scaled = float(w.abs().max()) > 1.5
        # Current unscaled w (<= 1.5) has smaller local error 0.1 than scaled candidate 0.2 (no_gain).
        return (out + (0.2 if scaled else 0.1)).bfloat16()

    monkeypatch.setattr(learner.recipe_installation, "linear", misleading_local_fprop)

    # Under all-layers mode, the bundle is rejected.
    all_cfg = replace(
        cfg,
        recipe_calibration={
            **cfg.recipe_calibration,
            "candidate_strategy": "all",
            "factor_mode": "continuous",
        },
    )
    rejected = smoothquant_model.prepare_candidate(
        all_cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    assert rejected.candidate is None and rejected.comparison["status"] == "no_gain"

    # Under selective mode, only_L0 wins on select and passes held-out, while local_shadow fails to find L0.
    result = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    assert result.candidate is not None
    comp = result.comparison
    assert comp["status"] == "proposed"
    assert comp["targets"] == [l0]
    assert set(result.candidate["scales"]) == {l0}
    assert comp["candidate_relative_l2"] < comp["current_relative_l2"]
    assert comp["candidate_kl"] < comp["current_kl"]
    by_target = {row["target"]: row for row in result.evidence}
    assert by_target[l0]["status"] == "proposed"
    assert by_target[l1]["status"] == "not_selected"
    shadow = comp["local_shadow"]
    assert shadow["activation_source"] == "live_recipe"
    assert l0 not in shadow["targets"]
    assert comp["candidate_relative_l2"] < shadow["heldout_relative_l2"]


def test_selective_gate_never_peeks_at_heldout_to_override_select_winner(monkeypatch):
    from types import SimpleNamespace

    from qorerl.recipes import smoothquant_model

    cfg, learner, _ = setup(
        recipe_options={"layers": [0, 1]},
        sampling_strategy="balanced",
        candidate_strategy="selective",
        min_relative_improvement=0.05,
    )
    l0, l1 = down_proj_name(0), down_proj_name(1)
    trajectories = [
        SimpleNamespace(group_id=g, sample_id=0, prompt_ids=(1, 4 + g), response_ids=(5, 6, 7, 8, 2))
        for g in range(4)
    ]
    replay = CalibrationReplay(learner, trajectories, 16)
    base = torch.tensor([[4.0, 0.0, 0.0, 0.0]] * 4)

    def fake_run_splits(*, reference=False, state=None, collect_inputs=False):
        inputs = {}
        if collect_inputs:
            x = torch.ones((16, 32), dtype=torch.bfloat16)
            x[:, 0] = 32.0
            inputs = {l0: x.clone(), l1: x.clone()}
        if reference:
            return inputs, base.clone(), base.clone()
        changed0 = state is not None and not torch.all(state.smoothing_factors[l0] == 1)
        changed1 = state is not None and not torch.all(state.smoothing_factors[l1] == 1)
        sel, hold = base.clone(), base.clone()
        if not changed0 and not changed1:
            sel[:, 1], hold[:, 1] = 1.0, 1.0
        elif changed0 and not changed1:
            # Candidate A (only_L0) wins on select (0.3 < 1.0), but regresses on held-out (1.4 > 1.0)!
            sel[:, 1], hold[:, 1] = 0.3, 1.4
        else:
            # Candidate B / all_fitted loses to A on select (0.8 > 0.3), even though held-out is 0.2!
            sel[:, 1], hold[:, 1] = 0.8, 0.2
        return inputs, sel, hold

    monkeypatch.setattr(replay, "run_splits", fake_run_splits)
    result = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    # Must reject because the select winner (only_L0) failed held-out; never switch to only_L1!
    assert result.candidate is None
    assert result.comparison["selected_candidate"] == "only_L0"
    assert result.comparison["status"] == "no_gain"
    assert all(row["status"] == "model_rejected" for row in result.evidence)


def test_power_of_two_factor_mode_produces_exact_dyadic_scales():
    cfg, learner, batch = setup(factor_mode="power_of_two")
    result = learner.prepare_candidate(batch)
    assert result.candidate is not None
    for values in result.candidate["scales"].values():
        t = torch.tensor(values, dtype=torch.float64)
        exponents = torch.log2(t)
        torch.testing.assert_close(exponents, torch.round(exponents), rtol=0, atol=0)
