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


def setup(*, recipe_id="mxfp8-smoothquant-mlp-down-v1", recipe_options=None, **calibration):
    cfg = TrainConfig(
        learner_backend="torch_test",
        rollout_backend="torch_test",
        model="cpu-fixture",
        recipe_id=recipe_id,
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
        ({"max_logits_kl": 0.0}, "error_cap_exceeded"),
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
        {"evaluation_scope": "model_logits", "max_singleton_layers": 2},
        {
            "evaluation_scope": "model_logits",
            "candidate_strategy": "selective",
            "max_singleton_layers": -1,
        },
        {
            "evaluation_scope": "model_logits",
            "candidate_strategy": "selective",
            "max_singleton_layers": 0,
            "include_all_fitted": False,
        },
        {
            "evaluation_scope": "model_logits",
            "candidate_strategy": "selective",
            "max_singleton_layers": True,
        },
        {"evaluation_scope": "model_logits", "evaluate_all_heldout": True},
        {"cache_prefix_activations": False},
        {"evaluation_scope": "model_logits", "logits_metric": "unknown"},
        {"logits_metric": "relative_l2"},
        {"max_logits_kl": 0.01},
        {"evaluation_scope": "model_logits", "max_logits_kl": float("nan")},
        {"evaluation_scope": "model_logits", "max_logits_kl": -0.01},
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


def test_select_only_screening_and_batched_replay_match_full_evaluation(monkeypatch):
    """Proposals 1 & 2: select-only screening + batched forwards preserve exact decisions with less work."""
    from types import SimpleNamespace

    cfg_fast, learner_fast, _ = setup(
        recipe_options={"layers": [0, 1, 2], "smoothquant_layers": [0, 1], "allow_layer_expansion": True},
        sampling_strategy="balanced",
        candidate_strategy="selective",
        factor_mode="both",
        evaluate_all_heldout=False,
        cache_prefix_activations=True,
    )
    trajectories = [
        SimpleNamespace(
            group_id=gid,
            sample_id=sid,
            prompt_ids=(1, 4 + (gid % 6), 5 + (gid % 3)),
            response_ids=tuple([4 + ((gid + sid + p) % 8) for p in range(4 + (gid % 3))] + [2]),
            policy_version=learner_fast.policy_version,
        )
        for gid in range(8)
        for sid in range(2)
    ]
    batch = TrainingBatch(
        trajectories,
        torch.ones(len(trajectories)),
        torch.zeros(len(trajectories)),
        learner_fast.policy_version,
    )

    # Verify Proposal 2: variable-length multi-sequence select/heldout splits run as batched 2D forwards
    # and match 1-by-1 unpadded sequence forwards.
    replay = CalibrationReplay(learner_fast, trajectories, 64)
    assert len(replay._select_plan) >= 2 and len(replay._heldout_plan) >= 2
    batch_shapes = []
    orig_logits = learner_fast.logits

    def tracked_logits(ids):
        batch_shapes.append(tuple(ids.shape))
        return orig_logits(ids)

    monkeypatch.setattr(learner_fast, "logits", tracked_logits)
    _, sel_batched, hold_batched = replay.run_selective(need_select=True, need_heldout=True)
    assert any(b > 1 for b, _ in batch_shapes)

    sel_serial = torch.cat(
        [orig_logits(torch.tensor([toks]))[0, pos].float() for _, toks, pos in replay._select_plan]
    )
    hold_serial = torch.cat(
        [orig_logits(torch.tensor([toks]))[0, pos].float() for _, toks, pos in replay._heldout_plan]
    )
    torch.testing.assert_close(sel_batched, sel_serial, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(hold_batched, hold_serial, rtol=1e-5, atol=1e-5)

    # Verify Proposal 1: evaluate_all_heldout=False produces the exact same winner and held-out scores
    # as evaluate_all_heldout=True while skipping held-out forwards on non-winning candidates.
    fast_tokens = [0]

    def count_fast(ids):
        fast_tokens[0] += ids.numel()
        return orig_logits(ids)

    monkeypatch.setattr(learner_fast, "logits", count_fast)
    res_fast = learner_fast.prepare_candidate(batch)

    learner_full = deepcopy(learner_fast)
    learner_full.cfg = replace(
        cfg_fast,
        recipe_calibration={**cfg_fast.recipe_calibration, "evaluate_all_heldout": True},
    )
    full_tokens = [0]
    orig_full_logits = learner_full.model.forward

    def count_full(ids):
        full_tokens[0] += ids.numel()
        return orig_full_logits(ids)

    monkeypatch.setattr(learner_full, "logits", count_full)
    res_full = learner_full.prepare_candidate(batch)

    assert fast_tokens[0] < full_tokens[0]
    assert res_fast.comparison["selected_candidate"] == res_full.comparison["selected_candidate"]
    assert res_fast.comparison["targets"] == res_full.comparison["targets"]
    assert res_fast.comparison["select_candidate_relative_l2"] == pytest.approx(
        res_full.comparison["select_candidate_relative_l2"]
    )
    assert res_fast.comparison["candidate_relative_l2"] == pytest.approx(
        res_full.comparison["candidate_relative_l2"]
    )
    assert res_fast.comparison["candidate_kl"] == pytest.approx(res_full.comparison["candidate_kl"])
    non_selected = [c for c in res_fast.comparison["candidates"] if not c["selected"]]
    assert non_selected and all(c["heldout_relative_l2"] is None for c in non_selected)
    chosen = [c for c in res_fast.comparison["candidates"] if c["selected"]]
    assert len(chosen) == 1 and chosen[0]["heldout_relative_l2"] is not None


def test_prefix_activation_cache_skips_unmodified_layers_on_60_layer_decoder():
    """Proposal 3: prefix hidden-state caching skips layers 0..start-1 with bit-identical logits."""
    from types import SimpleNamespace

    from qorerl.recipes.spec import MXFP8_SMOOTHQUANT, resolve_recipe
    from qorerl.recipes.state import RecipeState

    class BlockLayer(torch.nn.Module):
        def __init__(self, idx, state, executed):
            super().__init__()
            self.idx = idx
            self.state = state
            self.executed = executed
            self.down_proj = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)

        def forward(self, *, hidden_states, rotary_pos_emb=None):
            self.executed[self.idx] += 1
            name = down_proj_name(self.idx)
            x = hidden_states
            if name in self.state.targets:
                x_in = self.state.transform_input(x, name)
                w = self.state.transform_weight(self.down_proj.weight, name)
                out = torch.nn.functional.linear(x_in, w)
            else:
                out = self.down_proj(x)
            return hidden_states + out * 0.05, None

    class Deep60Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            recipe = resolve_recipe(MXFP8_SMOOTHQUANT, {"layers": [10, 30, 55]})
            self.state = RecipeState(recipe)
            self.executed = [0] * 60
            self.emb = torch.nn.Embedding(16, 32, dtype=torch.bfloat16)
            self.decoder = torch.nn.Module()
            self.decoder.layers = torch.nn.ModuleList(
                [BlockLayer(i, self.state, self.executed) for i in range(60)]
            )
            self.head = torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
            weights = {}
            for idx in (10, 30, 55):
                w = self.decoder.layers[idx].down_proj.weight
                weights[self.state.add_target(idx, w)] = w
            self.installation = SimpleNamespace(
                state=self.state,
                weights=weights,
                calibrator=None,
                observer=None,
                reference_mode=False,
            )

        def forward(self, ids):
            # Mirror Megatron Core's [S, B, H] layout and keyword-argument TransformerLayer calls.
            h = self.emb(ids).transpose(0, 1)
            for layer in self.decoder.layers:
                h, _ = layer(hidden_states=h, rotary_pos_emb="rope")
            return self.head(h.transpose(0, 1)).float()

    torch.manual_seed(7)
    model = Deep60Model().eval()
    learner = SimpleNamespace(
        cfg=SimpleNamespace(
            is_cpu_test=True,
            calibration=CalibrationConfig(
                evaluation_scope="model_logits",
                sampling_strategy="balanced",
                candidate_strategy="selective",
                cache_prefix_activations=True,
            ),
        ),
        model=model,
        pad_id=0,
        device="cpu",
        recipe_installation=model.installation,
        recipe_state=model.state,
        logits=model.forward,
    )
    trajectories = [
        SimpleNamespace(group_id=g, sample_id=0, prompt_ids=(1, 2), response_ids=(3 + g, 4 + g, 5, 2))
        for g in range(4)
    ]
    replay = CalibrationReplay(learner, trajectories, 12)
    # Record prefix boundary for layer 55 during Current pass on select split.
    replay.run_selective(need_select=True, need_heldout=False, record_prefix_layers=(10, 30, 55))

    candidate_state = deepcopy(model.state)
    candidate_state.smoothing_factors[down_proj_name(55)] = torch.full((32,), 2.0)

    model.executed[:] = [0] * 60
    _, cached_select, _ = replay.run_selective(
        state=candidate_state, need_select=True, need_heldout=False, start_layer=55
    )
    assert sum(model.executed[:55]) == 0
    assert all(count == 1 for count in model.executed[55:])
    assert all("forward" not in layer.__dict__ for layer in model.decoder.layers)

    replay.cache_prefix_activations = False
    _, full_select, _ = replay.run_selective(
        state=candidate_state, need_select=True, need_heldout=False, start_layer=55
    )
    assert torch.equal(cached_select, full_select)
    replay.clear_prefix_cache()
    assert replay._prefix_caches == {"select": {}, "heldout": {}}


def test_max_singleton_layers_ranks_by_outlier_times_drift_and_keeps_all_fitted(monkeypatch):
    """Proposal 4: cap singleton search to Top-M (outlier * log2-drift) layers while keeping all_fitted."""
    from types import SimpleNamespace

    from qorerl.recipes import smoothquant_model

    cfg, learner, _ = setup(
        recipe_options={"layers": [0, 1, 2], "smoothquant_layers": [0, 1, 2]},
        sampling_strategy="balanced",
        candidate_strategy="selective",
        factor_mode="continuous",
        max_singleton_layers=2,
        min_relative_improvement=0.01,
    )
    names = [down_proj_name(i) for i in (0, 1, 2)]
    trajectories = [
        SimpleNamespace(group_id=g, sample_id=0, prompt_ids=(1, 4 + g), response_ids=(5, 6, 7, 8, 2))
        for g in range(4)
    ]
    replay = CalibrationReplay(learner, trajectories, 16)

    # Give L2 and L0 much higher (outlier * log2-drift) priority than L1 so only_L1 is pruned.
    def fake_fit(*args, **kwargs):
        factors = {
            names[0]: torch.full((32,), 4.0),
            names[1]: torch.full((32,), 1.2),
            names[2]: torch.full((32,), 8.0),
        }
        ev = [
            {"target": names[0], "status": "fitted", "outlier_score": 20.0, "action": "refresh"},
            {"target": names[1], "status": "fitted", "outlier_score": 5.0, "action": "refresh"},
            {"target": names[2], "status": "fitted", "outlier_score": 40.0, "action": "refresh"},
        ]
        return factors, ev

    monkeypatch.setattr(smoothquant_model, "_fit_joint_factors", fake_fit)
    result = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    comp = result.comparison
    assert comp["max_singleton_layers"] == 2
    labels = [c["label"] for c in comp["candidates"]]
    assert "only_L0" in labels and "only_L2" in labels
    assert "only_L1" not in labels
    assert "all_fitted" in labels
    all_rec = next(c for c in comp["candidates"] if c["label"] == "all_fitted")
    assert set(all_rec["targets"]) == set(names)


def test_kl_metric_blocks_l2_trap_and_selects_true_policy_kl_winner(monkeypatch):
    """Default logits_metric='kl' rejects L2-improving/KL-worsening updates and ranks by select_kl."""
    from types import SimpleNamespace

    from qorerl.recipes import smoothquant_model

    l0, l1 = down_proj_name(0), down_proj_name(1)
    trajectories = [
        SimpleNamespace(group_id=g, sample_id=0, prompt_ids=(1, 4 + g), response_ids=(5, 6, 7, 8, 2))
        for g in range(4)
    ]

    # Vocab=16: top-2 active tokens [10.0, 8.0], 14 low-probability background tokens at -12.0.
    ref_row = torch.tensor([10.0, 8.0] + [-12.0] * 14)
    cur_row = torch.tensor([9.95, 8.05] + [-10.0] * 14)  # Small KL, large Euclidean tail offset (+2.0).
    l2_trap_row = torch.tensor([9.0, 9.0] + [-12.0] * 14)  # Cuts L2 sharply, but ruins top-2 KL!
    kl_win_row = torch.tensor([10.0, 8.0] + [-9.9] * 14)  # Slightly worse tail L2, near-zero KL!

    def run_scenario(metric, *, include_kl_winner):
        cfg, learner, _ = setup(
            recipe_options={"layers": [0, 1], "smoothquant_layers": [0, 1]},
            logits_metric=metric,
            sampling_strategy="balanced",
            candidate_strategy="selective",
            factor_mode="continuous",
            min_relative_improvement=0.05,
        )
        replay = CalibrationReplay(learner, trajectories, 16)

        def fake_run_splits(*, reference=False, state=None, collect_inputs=False):
            inputs = {}
            if collect_inputs:
                x = torch.ones((16, 32), dtype=torch.bfloat16)
                x[:, 0] = 32.0
                inputs = {l0: x.clone(), l1: x.clone()}
            if reference:
                return inputs, ref_row.repeat(4, 1), ref_row.repeat(4, 1)
            changed0 = state is not None and not torch.all(state.smoothing_factors[l0] == 1)
            changed1 = state is not None and not torch.all(state.smoothing_factors[l1] == 1)
            if not changed0 and not changed1:
                row = cur_row
            elif changed0 and not changed1:
                row = l2_trap_row
            elif changed1 and not changed0 and include_kl_winner:
                row = kl_win_row
            else:
                row = l2_trap_row
            return inputs, row.repeat(4, 1), row.repeat(4, 1)

        monkeypatch.setattr(replay, "run_splits", fake_run_splits)
        return smoothquant_model.prepare_candidate(
            cfg, learner.recipe_state, learner.recipe_installation, replay
        )

    # 1. When all candidates worsen KL (MXFP8-like scenario), legacy relative_l2 accepts the trap,
    #    whereas the new default 'kl' metric intercepts and rejects the window!
    assert CalibrationConfig(evaluation_scope="model_logits").logits_metric == "kl"
    legacy_res = run_scenario("relative_l2", include_kl_winner=False)
    assert legacy_res.candidate is not None and legacy_res.comparison["status"] == "proposed"
    assert legacy_res.comparison["candidate_relative_l2"] < legacy_res.comparison["current_relative_l2"]
    assert legacy_res.comparison["candidate_kl"] > legacy_res.comparison["current_kl"]

    kl_rejected = run_scenario("kl", include_kl_winner=False)
    assert kl_rejected.candidate is None
    assert kl_rejected.comparison["status"] == "no_gain"
    assert kl_rejected.comparison["reason"] == "no_candidate_improved_kl_on_select"
    assert all(r["status"] == "model_rejected" for r in kl_rejected.evidence)

    # 2. When a true KL-improving candidate (only_L1) coexists with an L2-overfit candidate (only_L0),
    #    'kl' mode ranks by select_kl, picks only_L1, and passes the held-out KL gate.
    kl_accepted = run_scenario("kl", include_kl_winner=True)
    assert kl_accepted.candidate is not None
    comp = kl_accepted.comparison
    assert comp["status"] == "proposed"
    assert comp["logits_metric"] == "kl"
    assert comp["selected_candidate"] == "only_L1"
    assert comp["targets"] == [l1]
    assert comp["candidate_kl"] < comp["current_kl"]
    assert comp["kl_relative_improvement"] > 0.9
    # Even though candidate_relative_l2 slightly increased, KL strictly improved and passed the gate!
    assert comp["candidate_relative_l2"] > comp["current_relative_l2"]


@pytest.mark.parametrize("metric", ["kl", "relative_l2"])
def test_nonfinite_singleton_candidate_is_skipped_without_crashing_other_candidates(monkeypatch, metric):
    """Regression test (K-01): an invalid_candidate singleton (None scores) must not TypeError."""
    from types import SimpleNamespace

    from qorerl.recipes import smoothquant_model

    l0, l1 = down_proj_name(0), down_proj_name(1)
    cfg, learner, _ = setup(
        recipe_options={"layers": [0, 1], "smoothquant_layers": [0, 1]},
        logits_metric=metric,
        sampling_strategy="balanced",
        candidate_strategy="selective",
        factor_mode="continuous",
        min_relative_improvement=0.05,
    )
    trajectories = [
        SimpleNamespace(group_id=g, sample_id=0, prompt_ids=(1, 4 + g), response_ids=(5, 6, 7, 8, 2))
        for g in range(4)
    ]
    replay = CalibrationReplay(learner, trajectories, 16)
    ref_row = torch.tensor([8.0, 2.0, -4.0, -4.0])
    cur_row = torch.tensor([6.0, 4.0, -3.0, -3.0])

    def fake_run_splits(*, reference=False, state=None, collect_inputs=False):
        inputs = {}
        if collect_inputs:
            x = torch.ones((16, 32), dtype=torch.bfloat16)
            x[:, 0] = 32.0
            inputs = {l0: x.clone(), l1: x.clone()}
        if reference:
            return inputs, ref_row.repeat(4, 1), ref_row.repeat(4, 1)
        changed0 = state is not None and not torch.all(state.smoothing_factors[l0] == 1)
        changed1 = state is not None and not torch.all(state.smoothing_factors[l1] == 1)
        if changed0:
            nan_out = torch.full((4, 4), float("nan"))
            return inputs, nan_out, nan_out
        if changed1:
            return inputs, ref_row.repeat(4, 1), ref_row.repeat(4, 1)
        return inputs, cur_row.repeat(4, 1), cur_row.repeat(4, 1)

    monkeypatch.setattr(replay, "run_splits", fake_run_splits)
    result = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    assert result.candidate is not None
    comp = result.comparison
    assert comp["status"] == "proposed"
    assert comp["selected_candidate"] == "only_L1"
    assert comp["targets"] == [l1]
    by_label = {c["label"]: c for c in comp["candidates"]}
    assert by_label["only_L0"]["status"] == "invalid_candidate"
    assert by_label["only_L0"]["select_kl"] is None
    assert by_label["only_L0"]["select_relative_l2"] is None


def test_calibration_config_validates_alpha_candidates_first_refresh_and_frozen_probe():
    cfg = CalibrationConfig.from_dict(
        {
            "evaluation_scope": "model_logits",
            "candidate_strategy": "selective",
            "factor_mode": "both",
            "refresh_every_optimizer_steps": 10,
            "first_refresh_optimizer_steps": 1,
            "alpha_candidates": [0.25, 0.5],
            "frozen_probe_max_rows": 64,
        }
    )
    assert cfg.alpha_candidates == (0.25, 0.5)
    assert cfg.first_refresh_optimizer_steps == 1
    assert cfg.frozen_probe_max_rows == 64

    with pytest.raises(ValueError, match="alpha_candidates"):
        CalibrationConfig(evaluation_scope="local", alpha_candidates=(0.25, 0.5))
    with pytest.raises(ValueError, match="alpha_candidates"):
        CalibrationConfig(
            evaluation_scope="model_logits", candidate_strategy="all", alpha_candidates=(0.25, 0.5)
        )
    with pytest.raises(ValueError, match="duplicate"):
        CalibrationConfig(
            evaluation_scope="model_logits",
            candidate_strategy="selective",
            alpha_candidates=(0.5, 0.5),
        )
    with pytest.raises(ValueError, match="first_refresh_optimizer_steps"):
        CalibrationConfig(refresh_every_optimizer_steps=10, first_refresh_optimizer_steps=11)
    with pytest.raises(ValueError, match="frozen_probe_max_rows"):
        CalibrationConfig(evaluation_scope="local", frozen_probe_max_rows=16)


def test_crosses_interval_supports_early_first_refresh():
    from qorerl.runtime.calibration import crosses_interval

    triggered = [
        after
        for after in range(1, 25)
        if crosses_interval(after - 1, after, 10, first=1)
    ]
    assert triggered == [1, 10, 20]
    assert [after for after in range(1, 25) if crosses_interval(after - 1, after, 10)] == [10, 20]
    assert not crosses_interval(0, 1, 0, first=1)


def test_multi_alpha_selective_search_and_frozen_probe_isolation():
    cfg, learner, batch = setup(
        recipe_options={"layers": [0, 1], "smoothquant_layers": [0, 1]},
        sampling_strategy="balanced",
        candidate_strategy="selective",
        factor_mode="both",
        alpha=0.5,
        alpha_candidates=[0.25, 0.5],
        compare_local=True,
        frozen_probe_max_rows=8,
        min_relative_improvement=0.0,
    )
    before = snapshot(learner)
    r1 = learner.prepare_candidate(batch)
    comp1 = r1.comparison
    assert comp1["alpha_candidates"] == [0.25, 0.5]
    labels = [c["label"] for c in comp1["candidates"]]
    assert any("@a0.25" in lbl for lbl in labels)
    assert any("@a0.5" in lbl for lbl in labels)
    assert all("alpha" in c for c in comp1["candidates"])
    fp1 = comp1["frozen_probe"]
    assert fp1["status"] == "evaluated"
    assert fp1["rows"] > 0 and fp1["sequences"] > 0 and len(fp1["digest"]) == 16
    # Before any candidate is applied, uncalibrated == current on the frozen probe.
    assert fp1["uncalibrated_kl"] == pytest.approx(fp1["current_kl"])
    assert_unchanged(snapshot(learner), before)

    # Apply the accepted candidate, then run a second window: the frozen probe digest must stay locked,
    # while uncalibrated_kl (S=1) and current_kl (active non-unit S) are measured independently.
    if r1.candidate is not None:
        assert fp1["candidate_kl"] is not None
        learner.apply_candidate(r1.candidate)
        batch2 = TrainingBatch(
            [replace(t, policy_version=learner.policy_version) for t in batch.trajectories],
            batch.rewards,
            batch.advantages,
            learner.policy_version,
        )
        r2 = learner.prepare_candidate(batch2)
        fp2 = r2.comparison["frozen_probe"]
        assert fp2["digest"] == fp1["digest"]
        assert fp2["rows"] == fp1["rows"]
        assert fp2["uncalibrated_kl"] == pytest.approx(fp1["uncalibrated_kl"])
        assert fp2["current_kl"] == pytest.approx(fp1["candidate_kl"])


def test_select_per_group_consistency_blocks_single_outlier_overfit_and_excludes_all_fitted(monkeypatch):
    from types import SimpleNamespace

    from qorerl.recipes import smoothquant_model

    l0, l1 = down_proj_name(0), down_proj_name(1)
    cfg, learner, _ = setup(
        recipe_options={"layers": [0, 1], "smoothquant_layers": [0, 1]},
        logits_metric="kl",
        sampling_strategy="balanced",
        candidate_strategy="selective",
        factor_mode="continuous",
        include_all_fitted=False,
        min_select_group_improve_fraction=0.6,
        min_relative_improvement=0.05,
    )
    # 12 prompt groups -> 4 groups in select, 3 in heldout, 5 in fit
    trajectories = [
        SimpleNamespace(group_id=g, sample_id=0, prompt_ids=(1, 4 + (g % 5)), response_ids=(5, 6, 7, 8, 2))
        for g in range(12)
    ]
    replay = CalibrationReplay(learner, trajectories, 48)
    distinct_sel_groups = list(dict.fromkeys(replay.select_group_ids))
    assert len(distinct_sel_groups) >= 3

    ref_row = torch.tensor([8.0, 2.0, -4.0, -4.0])
    # Group 0 in select has a huge baseline KL outlier; all other select groups have tiny baseline KL.
    bad_g0 = torch.tensor([2.0, 5.0, -3.0, -3.0])
    mild_cur = torch.tensor([7.4, 2.2, -3.8, -3.8])
    worse_norm = torch.tensor([6.5, 2.8, -3.5, -3.5])
    good_g0 = torch.tensor([7.8, 2.05, -3.95, -3.95])
    mid_g0 = torch.tensor([3.0, 4.5, -3.0, -3.0])
    better_norm = torch.tensor([7.8, 2.05, -3.95, -3.95])

    first_gid = distinct_sel_groups[0]
    n_sel = len(replay.select_group_ids)
    n_hold = replay.heldout_rows

    def _build_sel(g0_vec, other_vec):
        return torch.stack(
            [g0_vec if gid == first_gid else other_vec for gid in replay.select_group_ids]
        )

    def fake_run_splits(*, reference=False, state=None, collect_inputs=False):
        inputs = {}
        if collect_inputs:
            x = torch.ones((replay.total_rows, 32), dtype=torch.bfloat16)
            x[:, 0] = 32.0
            inputs = {l0: x.clone(), l1: x.clone()}
        if reference:
            return inputs, ref_row.repeat(n_sel, 1), ref_row.repeat(n_hold, 1)
        changed0 = state is not None and not torch.all(state.smoothing_factors[l0] == 1)
        changed1 = state is not None and not torch.all(state.smoothing_factors[l1] == 1)
        if changed0 and not changed1:
            # Candidate L0 fixes ONLY group 0 (lowest overall mean KL) but worsens all other groups!
            return inputs, _build_sel(good_g0, worse_norm), worse_norm.repeat(n_hold, 1)
        if changed1 and not changed0:
            # Candidate L1 improves EVERY group consistently (higher mean KL than L0, but 100% groups).
            return inputs, _build_sel(mid_g0, better_norm), better_norm.repeat(n_hold, 1)
        if changed0 and changed1:
            return inputs, _build_sel(bad_g0, worse_norm), worse_norm.repeat(n_hold, 1)
        return inputs, _build_sel(bad_g0, mild_cur), mild_cur.repeat(n_hold, 1)

    monkeypatch.setattr(replay, "run_splits", fake_run_splits)
    result = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    comp = result.comparison
    assert result.candidate is not None
    assert comp["status"] == "proposed"
    assert comp["include_all_fitted"] is False
    assert comp["min_select_group_improve_fraction"] == pytest.approx(0.6)
    # all_fitted must be excluded when include_all_fitted=False.
    assert all(c["kind"] != "all_layers" for c in comp["candidates"])
    # L0 had lower mean select_kl via 1 outlier group, but only improved 1/N groups -> filtered out!
    by_label = {c["label"]: c for c in comp["candidates"]}
    assert by_label["only_L0"]["select_kl"] < by_label["only_L1"]["select_kl"]
    assert by_label["only_L0"]["select_group_improve_fraction"] < 0.5
    assert by_label["only_L1"]["select_group_improve_fraction"] == pytest.approx(1.0)
    assert comp["selected_candidate"] == "only_L1"
    assert comp["targets"] == [l1]


def test_full_mlp_recipe_supports_gate_up_and_down_proj_end_to_end():
    from qorerl.recipes.spec import resolve_recipe
    from qorerl.recipes.state import RecipeState, gate_up_proj_name

    spec = resolve_recipe("nvfp4-smoothquant-mlp-v1", {"layers": [0, 1], "allow_layer_expansion": True})
    assert spec.precision == "nvfp4" and spec.uses_full_mlp and spec.uses_smoothquant
    assert spec.target_projections == ("gate_up_proj", "down_proj")
    assert spec.to_dict()["scope"] == "mlp"

    # validate_weights must accept split HF gate_proj + up_proj weights for fused gate_up_proj targets.
    state = RecipeState(spec)
    state.add_target(0, torch.zeros((64, 32), dtype=torch.bfloat16), projection="gate_up_proj")
    state.add_target(0, torch.zeros((32, 32), dtype=torch.bfloat16), projection="down_proj")
    state.validate_weights(
        {
            "model.layers.0.mlp.gate_proj.weight": torch.zeros((32, 32), dtype=torch.bfloat16),
            "model.layers.0.mlp.up_proj.weight": torch.zeros((32, 32), dtype=torch.bfloat16),
            "model.layers.0.mlp.down_proj.weight": torch.zeros((32, 32), dtype=torch.bfloat16),
        }
    )

    # Full-MLP selective SmoothQuant calibration runs cleanly on CPU fixture with distinct fc1/down labels.
    cfg = TrainConfig(
        learner_backend="torch_test",
        rollout_backend="torch_test",
        model="cpu-fixture",
        recipe_id="mxfp8-smoothquant-mlp-v1",
        group_size=8,
        max_new_tokens=1,
        recipe_options={"layers": [0, 1], "smoothquant_layers": [0, 1]},
        recipe_calibration={
            "evaluation_scope": "model_logits",
            "logits_metric": "kl",
            "sampling_strategy": "balanced",
            "candidate_strategy": "selective",
            "factor_mode": "continuous",
            "include_all_fitted": False,
        },
    )
    learner, rollout = make_learner_engine(cfg), make_rollout_engine(cfg)
    assert gate_up_proj_name(0) in learner.recipe_state.targets
    assert down_proj_name(0) in learner.recipe_state.targets
    policy = rollout.install_weights(learner.export_weights())
    prompts = CopyTask().batch(1, cfg.prompts_per_step, cfg.seed)
    trajectories = rollout.generate(prompts, policy, cfg.seed + 1000003)
    rewards = exact_match_rewards(prompts, trajectories)
    batch = TrainingBatch(trajectories, rewards, compute_group_advantages(rewards, cfg.group_size), policy)
    learner.update(batch)
    result = learner.prepare_candidate(batch)
    labels = [c["label"] for c in result.comparison["candidates"]]
    assert any(lbl.endswith("_fc1") for lbl in labels)
    assert any(lbl.endswith("_down") for lbl in labels)
    assert all(c["kind"] != "all_layers" for c in result.comparison["candidates"])


def test_singleton_ranking_demotes_bf16_phantom_spike_via_min_live_outlier(monkeypatch):
    """Top-M singleton ranking uses min(outlier_bf16, outlier_live) while keeping clean BF16 factor fits."""
    from types import SimpleNamespace

    from qorerl.recipes import smoothquant_model

    cfg, learner, _ = setup(
        recipe_options={"layers": [0, 1, 2], "smoothquant_layers": [0, 1, 2]},
        sampling_strategy="balanced",
        candidate_strategy="selective",
        factor_mode="continuous",
        max_singleton_layers=2,
        include_all_fitted=False,
        min_relative_improvement=0.01,
    )
    names = [down_proj_name(i) for i in (0, 1, 2)]
    trajectories = [
        SimpleNamespace(group_id=g, sample_id=0, prompt_ids=(1, 4 + g), response_ids=(5, 6, 7, 8, 2))
        for g in range(4)
    ]
    replay = CalibrationReplay(learner, trajectories, 16)

    # L2 has a massive BF16 phantom spike (2951x) with equal drift, while L0/L1 have real live outliers.
    def fake_fit(*args, **kwargs):
        factors = {
            names[0]: torch.full((32,), 4.0),
            names[1]: torch.full((32,), 4.0),
            names[2]: torch.full((32,), 4.0),
        }
        ev = [
            {"target": names[0], "status": "fitted", "outlier_score": 170.0, "action": "refresh"},
            {"target": names[1], "status": "fitted", "outlier_score": 160.0, "action": "refresh"},
            {"target": names[2], "status": "fitted", "outlier_score": 2951.0, "action": "refresh"},
        ]
        return factors, ev

    monkeypatch.setattr(smoothquant_model, "_fit_joint_factors", fake_fit)
    monkeypatch.setattr(
        smoothquant_model,
        "_live_outlier_scores",
        lambda *_a, **_kw: {names[0]: 150.0, names[1]: 140.0, names[2]: 17.9},
    )
    result = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    labels = [c["label"] for c in result.comparison["candidates"]]
    assert "only_L0" in labels and "only_L1" in labels
    assert "only_L2" not in labels


def test_min_factor_log2_drift_prunes_tiny_changes_and_short_circuits_empty(monkeypatch):
    """min_factor_log2_drift drops layers with tiny scale change and returns clean no_gain if all pruned."""
    from types import SimpleNamespace

    from qorerl.recipes import smoothquant_model

    cfg, learner, _ = setup(
        recipe_options={"layers": [0, 1, 2], "smoothquant_layers": [0, 1, 2]},
        sampling_strategy="balanced",
        candidate_strategy="selective",
        factor_mode="continuous",
        include_all_fitted=False,
        min_factor_log2_drift=0.5,
        min_relative_improvement=0.01,
    )
    names = [down_proj_name(i) for i in (0, 1, 2)]
    trajectories = [
        SimpleNamespace(group_id=g, sample_id=0, prompt_ids=(1, 4 + g), response_ids=(5, 6, 7, 8, 2))
        for g in range(4)
    ]
    replay = CalibrationReplay(learner, trajectories, 16)

    # Only L2 has log2-drift >= 0.5 (2.0 -> 1.0); L0 (1.1) and L1 (1.2) must be pruned.
    def fake_fit_one(*args, **kwargs):
        factors = {
            names[0]: torch.full((32,), 1.1),
            names[1]: torch.full((32,), 1.2),
            names[2]: torch.full((32,), 2.0),
        }
        ev = [
            {"target": n, "status": "fitted", "outlier_score": 50.0, "action": "refresh"}
            for n in names
        ]
        return factors, ev

    monkeypatch.setattr(smoothquant_model, "_fit_joint_factors", fake_fit_one)
    res1 = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    assert [c["label"] for c in res1.comparison["candidates"]] == ["only_L2"]

    # When ALL layers are below min_factor_log2_drift, return clean no_gain (not invalid_candidate).
    def fake_fit_tiny(*args, **kwargs):
        factors = {n: torch.full((32,), 1.05) for n in names}
        ev = [
            {"target": n, "status": "fitted", "outlier_score": 50.0, "action": "refresh"}
            for n in names
        ]
        return factors, ev

    monkeypatch.setattr(smoothquant_model, "_fit_joint_factors", fake_fit_tiny)
    res2 = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    assert res2.candidate is None
    assert res2.comparison["status"] == "no_gain"
    assert res2.comparison["reason"] == "all_candidates_below_min_factor_drift"


def test_two_stage_refine_top_layers_cuts_secondary_spec_evaluations(monkeypatch):
    """Two-stage search sweeps all Top-M on primary power_of_two@alpha, then refines only Top-K layers."""
    from types import SimpleNamespace

    from qorerl.recipes import smoothquant_model

    cfg, learner, _ = setup(
        recipe_options={"layers": [0, 1, 2], "smoothquant_layers": [0, 1, 2]},
        sampling_strategy="balanced",
        candidate_strategy="selective",
        factor_mode="both",
        alpha=0.5,
        alpha_candidates=(0.25, 0.5),
        max_singleton_layers=3,
        two_stage_refine_top_layers=1,
        include_all_fitted=False,
        min_relative_improvement=0.01,
    )
    names = [down_proj_name(i) for i in (0, 1, 2)]
    trajectories = [
        SimpleNamespace(group_id=g, sample_id=0, prompt_ids=(1, 4 + g), response_ids=(5, 6, 7, 8, 2))
        for g in range(4)
    ]
    replay = CalibrationReplay(learner, trajectories, 16)

    def fake_fit(*args, power_of_two=False, alpha=None, **kwargs):
        scale = 4.0 if power_of_two else 3.5
        if alpha == 0.25:
            scale -= 0.5
        factors = {n: torch.full((32,), scale) for n in names}
        ev = [
            {"target": n, "status": "fitted", "outlier_score": 40.0, "action": "refresh"}
            for n in names
        ]
        return factors, ev

    monkeypatch.setattr(smoothquant_model, "_fit_joint_factors", fake_fit)
    result = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    singles = [c for c in result.comparison["candidates"] if c["kind"] == "single_layer"]
    # Primary spec power_of_two@0.5 sweeps all 3 singletons; 3 secondary specs refine 1 each (6 vs 12).
    primary_singles = [c for c in singles if c["factor_mode"] == "power_of_two" and c["alpha"] == 0.5]
    secondary_singles = [c for c in singles if not (c["factor_mode"] == "power_of_two" and c["alpha"] == 0.5)]
    assert len(primary_singles) == 3
    assert len(secondary_singles) == 3
    winner_target = min(primary_singles, key=lambda c: c["select_kl"])["targets"][0]
    assert all(c["targets"] == [winner_target] for c in secondary_singles)


def test_drift_trigger_kl_ratio_fast_skips_calm_windows_and_fires_on_spike(monkeypatch, tmp_path):
    """drift_trigger_kl_ratio runs Window 1, skips calm Window 2 (<1s), and triggers on Window 3 KL spike."""
    from types import SimpleNamespace

    from qorerl.engines.calibration_replay import build_frozen_probe_plan
    from qorerl.observability.viewer import load_report
    from qorerl.recipes import smoothquant_model

    cfg, learner, _ = setup(
        recipe_options={"layers": [0, 1], "smoothquant_layers": [0, 1]},
        sampling_strategy="balanced",
        candidate_strategy="selective",
        factor_mode="continuous",
        include_all_fitted=False,
        frozen_probe_max_rows=8,
        drift_trigger_kl_ratio=1.2,
        min_relative_improvement=0.01,
    )
    trajectories = [
        SimpleNamespace(group_id=g, sample_id=0, prompt_ids=(1, 4 + g), response_ids=(5, 6, 7, 8, 2))
        for g in range(4)
    ]
    probe_plan = build_frozen_probe_plan(trajectories, 8, strategy="balanced")
    replay = CalibrationReplay(learner, trajectories, 16, frozen_probe=probe_plan)

    # Window 1: no last_kl yet -> runs full calibration and seeds last_kl.
    current_probe = {"kl": 0.10}

    def fake_frozen_probe(state, r, selected_factors=None):
        kl = current_probe["kl"]
        cand_kl = kl * 0.75 if selected_factors is not None else None
        return {
            "rows": 8,
            "sequences": 2,
            "digest": probe_plan["digest"],
            "status": "evaluated",
            "uncalibrated_relative_l2": 0.2,
            "uncalibrated_kl": kl,
            "current_relative_l2": 0.2,
            "current_kl": kl,
            "candidate_relative_l2": 0.18 if cand_kl is not None else None,
            "candidate_kl": cand_kl,
            "kl_relative_improvement": 0.25 if cand_kl is not None else None,
        }

    replay_calls = {"count": 0}
    real_run_replay = smoothquant_model._run_replay

    def counting_run_replay(*args, **kwargs):
        replay_calls["count"] += 1
        return real_run_replay(*args, **kwargs)

    monkeypatch.setattr(smoothquant_model, "_evaluate_frozen_probe", fake_frozen_probe)
    monkeypatch.setattr(smoothquant_model, "_run_replay", counting_run_replay)

    # Window 1: full run
    res1 = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    assert res1.comparison["reason"] != "drift_below_trigger_threshold"
    expected_w1_kl = 0.075 if res1.candidate is not None else 0.10
    assert probe_plan["last_kl"] == pytest.approx(expected_w1_kl)
    calls_after_w1 = replay_calls["count"]
    assert calls_after_w1 > 0
    probe_plan["last_kl"] = 0.10  # normalize baseline before testing W2 calm skip (0.08 < 0.12)

    # Window 2: KL dropped 0.10 -> 0.08 -> fast-skipped with ZERO full replay calls!
    current_probe["kl"] = 0.08
    res2 = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    assert res2.candidate is None
    assert res2.comparison["status"] == "no_gain"
    assert res2.comparison["reason"] == "drift_below_trigger_threshold"
    assert replay_calls["count"] == calls_after_w1
    assert probe_plan["last_kl"] == 0.08  # updated downward to running minimum

    # Verify the fast-skipped event validates cleanly with 0 warnings in viewer.load_report
    run_dir = tmp_path / "drift_skip_run"
    run_dir.mkdir()
    import json
    (run_dir / "calibration.jsonl").write_text(
        json.dumps(
            {
                "event": "evaluated",
                "evaluation_id": "eval_skip_1",
                "step": 10,
                "policy": {"weight_version": 10, "recipe_id": learner.recipe_state.spec.identity},
                "optimizer_steps": 10,
                "evaluation_seconds": 0.4,
                "evidence": res2.evidence,
                "comparison": res2.comparison,
            }
        )
        + "\n"
    )
    report = load_report(run_dir)
    assert not report["warnings"], f"Unexpected viewer warnings: {report['warnings']}"

    # Window 3: KL spiked 0.08 -> 0.12 (+50% >= +20%) -> fires full calibration again!
    current_probe["kl"] = 0.12
    res3 = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    assert res3.comparison["reason"] != "drift_below_trigger_threshold"
    assert replay_calls["count"] > calls_after_w1
    expected_w3_kl = 0.09 if res3.candidate is not None else 0.12
    assert probe_plan["last_kl"] == pytest.approx(expected_w3_kl)

    # Validation checks for invalid drift / two-stage config fields
    with pytest.raises(ValueError, match="min_factor_log2_drift"):
        CalibrationConfig(evaluation_scope="local", min_factor_log2_drift=0.25)
    with pytest.raises(ValueError, match="two_stage_refine_top_layers"):
        CalibrationConfig(
            evaluation_scope="model_logits",
            candidate_strategy="all",
            two_stage_refine_top_layers=2,
        )
    with pytest.raises(ValueError, match="drift_trigger_kl_ratio"):
        CalibrationConfig(
            evaluation_scope="model_logits",
            frozen_probe_max_rows=0,
            drift_trigger_kl_ratio=1.15,
        )
    with pytest.raises(ValueError, match="drift_trigger_metric_ratio"):
        CalibrationConfig(drift_trigger_metric_ratio=0.9)


def test_recipe_state_identity_smoothing_bypass_avoids_noop_transforms():
    """Targets with all-1.0 smoothing factors return input/weight tensors without division/copy."""
    from qorerl.recipes.spec import resolve_recipe
    from qorerl.recipes.state import RecipeState, down_proj_name, gate_up_proj_name

    spec = resolve_recipe("smoothquant-mlp-v1", {"precision": "nvfp4", "allow_layer_expansion": True})
    state = RecipeState(spec)
    w_fc1 = torch.ones((64, 32), dtype=torch.bfloat16)
    w_down = torch.ones((32, 64), dtype=torch.bfloat16)
    n_fc1 = state.add_target(0, w_fc1, projection="gate_up_proj")
    n_down = state.add_target(0, w_down, projection="down_proj")
    assert n_fc1 == gate_up_proj_name(0) and n_down == down_proj_name(0)

    x_fc1 = torch.full((4, 32), 3.0, dtype=torch.bfloat16)
    x_down = torch.full((4, 64), 5.0, dtype=torch.bfloat16)
    # Initial all-ones factors bypass division/multiplication completely.
    assert state.transform_input(x_fc1, n_fc1) is x_fc1
    assert state.transform_weight(w_fc1, n_fc1) is w_fc1
    assert state.transform_input(x_down, n_down) is x_down
    assert state.transform_weight(w_down, n_down) is w_down

    # Activating sparse scaling on fc1 only leaves down_proj on the zero-overhead fast path.
    sparse_fc1 = torch.ones(32, dtype=torch.float32)
    sparse_fc1[3] = 4.0
    state.install_smoothing_factors({**state.smoothing_factors, n_fc1: sparse_fc1})
    tx_fc1 = state.transform_input(x_fc1, n_fc1)
    tw_fc1 = state.transform_weight(w_fc1, n_fc1)
    assert tx_fc1 is not x_fc1 and tw_fc1 is not w_fc1
    assert tx_fc1[0, 3].item() == pytest.approx(0.75)
    assert tw_fc1[0, 3].item() == pytest.approx(4.0)
    assert state.transform_input(x_down, n_down) is x_down
    assert state.transform_weight(w_down, n_down) is w_down

    # Resetting back to all-ones restores fast-path identity bypass.
    state.install_smoothing_factors({**state.smoothing_factors, n_fc1: torch.ones(32, dtype=torch.float32)})
    assert state.transform_input(x_fc1, n_fc1) is x_fc1
    assert state.transform_weight(w_fc1, n_fc1) is w_fc1

    # R-11: Verify forward/backward gradient equivalence and non-mutation of canonical weights.
    from qorerl.recipes.state import smooth_input, smooth_weight

    w_snapshot = w_fc1.clone()
    x1 = x_fc1.detach().clone().requires_grad_(True)
    w1 = w_fc1.detach().clone().requires_grad_(True)
    loss1 = (state.transform_input(x1, n_fc1) @ state.transform_weight(w1, n_fc1).T).square().sum()
    loss1.backward()

    ones = torch.ones(32, dtype=torch.float32)
    x2 = x_fc1.detach().clone().requires_grad_(True)
    w2 = w_fc1.detach().clone().requires_grad_(True)
    loss2 = (smooth_input(x2, ones) @ smooth_weight(w2, ones).T).square().sum()
    loss2.backward()

    assert torch.equal(x1.grad, x2.grad)
    assert torch.equal(w1.grad, w2.grad)
    assert torch.equal(w1.detach(), w_snapshot)
    assert torch.equal(w_fc1, w_snapshot)


def test_quantile_and_sparse_block_scaling_ignore_sink_spikes_and_target_persistent_channels():
    """Quantile + sparse block scaling reject 1-token sink spikes and scale persistent channels."""
    from qorerl.recipes.calibration import activation_windows
    from qorerl.recipes.smoothquant import _fit_smoothing_factor
    from qorerl.recipes.state import down_proj_name, gate_up_proj_name

    torch.manual_seed(7)
    n_sink = down_proj_name(16)
    n_pers = gate_up_proj_name(2)
    x_sink = torch.randn((128, 32), dtype=torch.bfloat16).abs().clamp_min(0.5)
    x_sink[0, 5] = 3000.0  # 1-token SwiGLU sink spike (<5% of fit tokens)

    x_pers = torch.ones((128, 32), dtype=torch.bfloat16)
    x_pers[:, 2] = 32.0  # All-token persistent RMSNorm channel outlier (32x neighbors)
    x_pers[:, 19] = 16.0  # Second micro-block persistent outlier (16x neighbors)
    x_pers[0, 11] = 2000.0  # Coexisting 1-token spike inside persistent layer

    cfg = CalibrationConfig(
        outlier_threshold=4.0,
        alpha=0.5,
        max_rows=128,
        activation_quantile=0.95,
        sparse_channel_ratio=4.0,
        quant_block_size=16,
    )
    win = {
        name: (maxima, ev)
        for name, maxima, _, ev in activation_windows({n_sink: x_sink, n_pers: x_pers}, cfg)
    }
    assert win[n_sink][1]["status"] == "not_selected"
    assert win[n_sink][1]["outlier_score"] < 4.0
    assert win[n_pers][1]["status"] == "discovered"
    assert win[n_pers][1]["outlier_score"] > 10.0

    w_pers = torch.full((64, 32), 0.1, dtype=torch.bfloat16)
    s_fit = _fit_smoothing_factor(
        win[n_pers][0],
        w_pers,
        torch.ones(32, dtype=torch.float32),
        0.5,
        power_of_two=True,
        sparse_channel_ratio=4.0,
        quant_block_size=16,
    )
    # Only the 2 persistent channels (2 and 19) are scaled; 30 healthy/spike-only channels stay exact 1.0!
    changed = torch.nonzero(s_fit != 1.0, as_tuple=False).flatten().tolist()
    assert changed == [2, 19]
    assert s_fit[11].item() == 1.0
    assert s_fit[2].item() >= 4.0 and s_fit[19].item() >= 4.0

    with pytest.raises(ValueError, match="activation_quantile"):
        CalibrationConfig(activation_quantile=0.0)
    with pytest.raises(ValueError, match="sparse_channel_ratio"):
        CalibrationConfig(sparse_channel_ratio=0.5)
    with pytest.raises(ValueError, match="quant_block_size"):
        CalibrationConfig(quant_block_size=1)
    with pytest.raises(ValueError, match="min_channel_occupancy"):
        CalibrationConfig(min_channel_occupancy=0.0)
    with pytest.raises(ValueError, match="include_fc1_fitted"):
        CalibrationConfig(evaluation_scope="local", include_fc1_fitted=True)


def test_full_mlp_two_stage_reserves_fc1_quota_screens_gentle_alpha_and_emits_all_fc1(monkeypatch, tmp_path):
    """Full-MLP two-stage uses elastic 1/4 floor, continuous min(alpha) fc1 screening, and all_fc1."""
    import json
    from types import SimpleNamespace

    from qorerl.observability.viewer import load_report
    from qorerl.recipes import smoothquant_model
    from qorerl.recipes.state import down_proj_name, gate_up_proj_name

    cfg, learner, _ = setup(
        recipe_id="smoothquant-mlp-v1",
        recipe_options={"layers": [0, 1, 2], "allow_layer_expansion": True},
        sampling_strategy="balanced",
        candidate_strategy="selective",
        factor_mode="both",
        alpha=0.5,
        alpha_candidates=(0.25, 0.5),
        max_singleton_layers=4,
        two_stage_refine_top_layers=2,
        include_all_fitted=False,
        include_fc1_fitted=True,
        activation_quantile=0.95,
        sparse_channel_ratio=4.0,
        min_channel_occupancy=0.5,
        quant_block_size=32,
        min_relative_improvement=0.01,
    )
    fc1_names = [gate_up_proj_name(i) for i in (0, 1, 2)]
    down_names = [down_proj_name(i) for i in (0, 1, 2)]
    trajectories = [
        SimpleNamespace(group_id=g, sample_id=0, prompt_ids=(1, 4 + g), response_ids=(5, 6, 7, 8, 2))
        for g in range(4)
    ]
    replay = CalibrationReplay(learner, trajectories, 16)

    def fake_fit(*args, power_of_two=False, alpha=None, **kwargs):
        base_scale = 4.0 if power_of_two else 3.25
        val = base_scale if alpha == 0.5 else (base_scale - 1.5)
        factors = {}
        ev = []
        for n in down_names:
            w_in = learner.recipe_state.targets[n][1]
            vec = torch.ones(w_in, dtype=torch.float32)
            vec[0] = val
            factors[n] = vec
            # Artificially huge down_proj outlier scores that previously monopolized 100% of Top-M slots!
            ev.append({"target": n, "status": "fitted", "outlier_score": 500.0, "action": "refresh"})
        for idx, n in enumerate(fc1_names):
            w_in = learner.recipe_state.targets[n][1]
            vec = torch.ones(w_in, dtype=torch.float32)
            vec[0] = val + 0.25 * idx
            factors[n] = vec
            ev.append({"target": n, "status": "fitted", "outlier_score": 60.0 - idx, "action": "refresh"})
        return factors, ev

    monkeypatch.setattr(smoothquant_model, "_fit_joint_factors", fake_fit)
    monkeypatch.setattr(
        smoothquant_model,
        "_live_outlier_scores",
        lambda *_a, **_kw: {**{n: 500.0 for n in down_names}, **{n: 60.0 for n in fc1_names}},
    )
    result = smoothquant_model.prepare_candidate(
        cfg, learner.recipe_state, learner.recipe_installation, replay
    )
    cands = result.comparison["candidates"]
    # First 4 candidates are Stage-1 coarse singletons: elastic 1/4 floor reserves 1 fc1 + 3 down!
    # And R-04: Stage-1 screens fc1 in continuous@a0.25 (avoiding power-of-two rounding dead zone).
    stage1 = cands[:4]
    stage1_fc1 = [c for c in stage1 if c["label"].startswith("only_L") and "_fc1:" in c["label"]]
    stage1_down = [c for c in stage1 if c["label"].startswith("only_L") and "_down:" in c["label"]]
    assert len(stage1_fc1) == 1 and len(stage1_down) == 3
    assert all(c["factor_mode"] == "continuous" and c["alpha"] == 0.25 for c in stage1_fc1)
    assert all(c["factor_mode"] == "power_of_two" and c["alpha"] == 0.5 for c in stage1_down)

    # Multi-layer all_fc1 candidates exist across all 4 specs and contain strictly gate_up_proj targets.
    fc1_subsets = [c for c in cands if c["kind"] == "projection_subset"]
    assert len(fc1_subsets) == 4
    for sub_c in fc1_subsets:
        assert sub_c["label"].startswith("all_fc1:")
        assert set(sub_c["targets"]) == set(fc1_names)

    # Verify observability report loader accepts the new metadata and projection_subset kind cleanly.
    run_dir = tmp_path / "run_fc1_report"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(json.dumps({"status": "completed"}))
    (run_dir / "calibration.jsonl").write_text(
        json.dumps(
            {
                "event": "evaluated",
                "evaluation_id": "eval_fc1_1",
                "step": 1,
                "policy": {"weight_version": 1, "recipe_id": learner.recipe_state.spec.identity},
                "optimizer_steps": 1,
                "evaluation_seconds": 1.2,
                "evidence": result.evidence,
                "comparison": result.comparison,
            }
        )
        + "\n"
    )
    report = load_report(run_dir)
    assert not report["warnings"], f"Unexpected viewer warnings: {report['warnings']}"


def test_codex_m0023_counterexamples_16x16_occupancy_deadzone_and_refinement(monkeypatch):
    """Regression suite covering R-02 (16x16 tiles), R-04, R-05, R-07, R-08, and Top-12 elastic quota."""
    from types import SimpleNamespace

    from qorerl.recipes import smoothquant_model
    from qorerl.recipes.calibration import (
        activation_windows,
        channel_activation_stat,
        channel_block_occupancy,
        resolve_quant_block_size,
    )
    from qorerl.recipes.smoothquant import _fit_smoothing_factor
    from qorerl.recipes.state import down_proj_name, gate_up_proj_name

    # 1) R-02: Precision block-size binding (NVFP4=16, MXFP8=32) & non-divisible rejection
    assert resolve_quant_block_size(CalibrationConfig(), "nvfp4") == 16
    assert resolve_quant_block_size(CalibrationConfig(), "mxfp8") == 32
    with pytest.raises(ValueError, match="MXFP8 block size 32"):
        resolve_quant_block_size(CalibrationConfig(quant_block_size=16), "mxfp8")
    with pytest.raises(ValueError, match="NVFP4 block size 16"):
        resolve_quant_block_size(CalibrationConfig(quant_block_size=32), "nvfp4")
    with pytest.raises(ValueError, match="not divisible"):
        _fit_smoothing_factor(
            torch.ones(24, dtype=torch.float64),
            torch.ones((32, 24), dtype=torch.bfloat16),
            torch.ones(24, dtype=torch.float32),
            0.5,
            sparse_channel_ratio=4.0,
            quant_block_size=16,
        )

    # R-02: 16x16 2D weight tile + gate/up asymmetry restraints S_0 when W_gate has heavy 16x16 tiles
    x_stat = torch.ones(32, dtype=torch.float64)
    x_stat[0] = 16.0
    w_sym = torch.ones((64, 32), dtype=torch.bfloat16)
    w_asym = torch.ones((64, 32), dtype=torch.bfloat16)
    w_asym[:32, 0] = 8.0  # Gate half has 8x weight column inside its 16x16 tiles; Up half is 1.0
    s_sym = _fit_smoothing_factor(
        x_stat,
        w_sym,
        torch.ones(32),
        0.5,
        sparse_channel_ratio=4.0,
        quant_block_size=16,
        weight_2d_tiles=True,
        is_fused_gate_up=True,
    )
    s_asym = _fit_smoothing_factor(
        x_stat,
        w_asym,
        torch.ones(32),
        0.5,
        sparse_channel_ratio=4.0,
        quant_block_size=16,
        weight_2d_tiles=True,
        is_fused_gate_up=True,
    )
    assert s_sym[0].item() == pytest.approx(4.0)
    assert s_asym[0].item() == pytest.approx((16.0 / 8.0) ** 0.5, rel=1e-3)
    assert s_asym[0].item() < s_sym[0].item()

    # 2) R-04: Gentle alpha=0.25 continuous avoids power-of-two dead zone (r_x=4.8, r_w=1.15)
    x_dz = torch.ones(32, dtype=torch.float64)
    x_dz[0] = 4.8
    w_dz = torch.ones((32, 32), dtype=torch.bfloat16)
    w_dz[:, 0] = 1.15
    s_cont, diag_cont = _fit_smoothing_factor(
        x_dz,
        w_dz,
        torch.ones(32),
        0.25,
        power_of_two=False,
        sparse_channel_ratio=4.0,
        quant_block_size=16,
        return_diagnostics=True,
    )
    assert s_cont[0].item() > 1.32
    assert diag_cont["masked_channels"] == 1 and diag_cont["non_identity_channels"] == 1
    assert diag_cont["max_factor_log2_drift"] > 0.40

    # 3) R-05: 10% occupancy burst has P95=100 but is rejected by min_channel_occupancy=0.5,
    # and intra-block outlier [1, 0.01..0.01] + [1..1] (global_score < 2) is discovered via block score!
    y_burst = torch.ones((100, 32), dtype=torch.bfloat16)
    y_burst[:, 0] = 0.0
    y_burst[:10, 0] = 100.0
    q_burst = channel_activation_stat(y_burst, 0.95)
    occ_burst = channel_block_occupancy(y_burst, 16, 4.0)
    assert q_burst[0].item() == pytest.approx(100.0)
    assert occ_burst[0].item() == pytest.approx(0.10)
    s_burst = _fit_smoothing_factor(
        q_burst,
        torch.ones((32, 32), dtype=torch.bfloat16),
        torch.ones(32),
        0.5,
        sparse_channel_ratio=4.0,
        quant_block_size=16,
        occupancy=occ_burst,
        min_channel_occupancy=0.5,
    )
    assert (s_burst == 1.0).all().item()

    v_blk = torch.ones((16, 32), dtype=torch.bfloat16)
    v_blk[:, 1:16] = 0.01
    cfg_blk = CalibrationConfig(
        discovery_only=True,
        outlier_threshold=4.0,
        activation_quantile=0.95,
        sparse_channel_ratio=4.0,
        quant_block_size=16,
    )
    ((_, _, _, ev_blk),) = list(activation_windows({gate_up_proj_name(0): v_blk}, cfg_blk))
    assert ev_blk["status"] == "discovered"
    assert ev_blk["block_outlier_score"] > 50.0

    # 4) Top-12 elastic 1/4 floor quota (3 fc1 + 3 down + 6 free = 9 fc1 + 3 down when fc1 dominates)
    fc1_18 = [gate_up_proj_name(i) for i in range(18)]
    down_18 = [down_proj_name(i) for i in range(18)]
    all_36 = sorted(fc1_18 + down_18, key=smoothquant_model._layer_index)
    ev_36 = [
        {
            "target": n,
            "outlier_score": (80.0 - i) if n in fc1_18 else (20.0 - i * 0.5),
        }
        for i, n in enumerate(all_36)
    ]
    fac_36 = {n: torch.tensor([2.0], dtype=torch.float32) for n in all_36}
    top12 = smoothquant_model._select_singleton_targets(
        all_36, fac_36, ev_36, {}, 12, min_factor_log2_drift=0.25
    )
    assert len(top12) == 12
    assert sum(n.endswith(".mlp.gate_up_proj.weight") for n in top12) == 9
    assert sum(n.endswith(".mlp.down_proj.weight") for n in top12) == 3

    # 5) R-07 & R-08: Codex 9-target counterexample (mixed Stage-1 pool L2.fc1 included in prefix set,
    # and Stage-1 winner L0.fc1 is evaluated across all eligible Stage-2 specs regardless of per-spec Top-K)
    fc1_9 = [gate_up_proj_name(i) for i in range(6)]
    down_9 = [down_proj_name(i + 6) for i in range(3)]
    names_9 = fc1_9 + down_9
    ev_9 = [{"target": n, "status": "fitted", "outlier_score": 1.0} for n in names_9]
    fac_a = {
        n: torch.tensor([2.0**v], dtype=torch.float32)
        for n, v in zip(names_9, [1.2, 1.1, 1.0, 0.5, 0.5, 0.5, 10.0, 9.0, 8.0])
    }
    fac_b = {
        n: torch.tensor([2.0**v], dtype=torch.float32)
        for n, v in zip(names_9, [0.5, 0.5, 0.5, 12.0, 11.0, 10.0, 0.8, 0.7, 0.6])
    }
    cfg_pool = CalibrationConfig(
        evaluation_scope="model_logits",
        candidate_strategy="selective",
        factor_mode="both",
        alpha=0.5,
        alpha_candidates=(0.25, 0.5),
        max_singleton_layers=5,
        two_stage_refine_top_layers=2,
        min_factor_log2_drift=0.25,
    )
    mixed_pool = smoothquant_model._build_two_stage_pool(
        {("continuous", 0.25): (fac_a, ev_9), ("power_of_two", 0.5): (fac_b, ev_9)},
        {},
        cfg_pool,
        fc1_primary_spec=("continuous", 0.25),
        primary_spec=("power_of_two", 0.5),
    )
    assert fc1_9[2] in mixed_pool  # R-08: L2.fc1 is now pre-computed and added to needed_prefix_layers
    assert smoothquant_model._is_eligible_for_refinement(fc1_9[0], fac_b, {}, 0.25)

    fc1_3 = [gate_up_proj_name(i) for i in range(3)]
    down_3 = [down_proj_name(i) for i in range(3)]
    cfg3_all, learner3, _ = setup(
        recipe_id="smoothquant-mlp-v1",
        recipe_options={"layers": [0, 1, 2], "allow_layer_expansion": True},
        sampling_strategy="balanced",
        candidate_strategy="selective",
        factor_mode="both",
        alpha=0.5,
        alpha_candidates=(0.25, 0.5),
        max_singleton_layers=3,
        two_stage_refine_top_layers=3,
        include_all_fitted=False,
        include_fc1_fitted=False,
        min_factor_log2_drift=0.25,
    )
    trajs3 = [
        SimpleNamespace(group_id=g, sample_id=0, prompt_ids=(1, 4 + g), response_ids=(5, 6, 7, 8, 2))
        for g in range(4)
    ]
    replay3 = CalibrationReplay(learner3, trajs3, 16)
    recorded_prefixes = []
    orig_run_selective = replay3.run_selective

    def spy_run_selective(*a, **kw):
        if kw.get("record_prefix_layers"):
            recorded_prefixes.extend(kw["record_prefix_layers"])
        return orig_run_selective(*a, **kw)

    monkeypatch.setattr(replay3, "run_selective", spy_run_selective)

    def counterexample_fit(*_a, power_of_two=False, alpha=None, **_kw):
        is_fc1_stage1 = (not power_of_two) and alpha == 0.25
        fc1_drifts = [1.4, 1.2, 0.3] if is_fc1_stage1 else [0.5, 0.5, 12.0]
        down_drifts = [0.4, 0.4, 0.4] if is_fc1_stage1 else [10.0, 9.0, 8.0]
        factors, ev = {}, []
        for n, d in zip(fc1_3, fc1_drifts):
            w_in = learner3.recipe_state.targets[n][1]
            v = torch.ones(w_in, dtype=torch.float32)
            v[0] = float(2.0**d)
            factors[n] = v
            ev.append({"target": n, "status": "fitted", "outlier_score": 10.0, "action": "refresh"})
        for n, d in zip(down_3, down_drifts):
            w_in = learner3.recipe_state.targets[n][1]
            v = torch.ones(w_in, dtype=torch.float32)
            v[0] = float(2.0**d)
            factors[n] = v
            ev.append({"target": n, "status": "fitted", "outlier_score": 10.0, "action": "refresh"})
        return factors, ev

    monkeypatch.setattr(smoothquant_model, "_fit_joint_factors", counterexample_fit)
    monkeypatch.setattr(
        smoothquant_model,
        "_live_outlier_scores",
        lambda *_a, **_kw: {n: 10.0 for n in fc1_3 + down_3},
    )
    res_ce_all = smoothquant_model.prepare_candidate(
        cfg3_all, learner3.recipe_state, learner3.recipe_installation, replay3
    )
    labels_all = {c["label"] for c in res_ce_all.comparison["candidates"]}
    assert 0 in recorded_prefixes
    # R-07: L0.fc1 MUST be evaluated in all 4 specs even though it is excluded from power_of_two@0.5 Top-3!
    for expected_label in (
        "only_L0_fc1:continuous@a0.25",
        "only_L0_fc1:power_of_two@a0.25",
        "only_L0_fc1:continuous@a0.5",
        "only_L0_fc1:power_of_two@a0.5",
    ):
        assert expected_label in labels_all, f"Missing Stage-2 winner {expected_label} in {labels_all}"


def test_codex_m0025_winner_evidence_discovery_precision_isolation_and_greedy_pair():
    """Verify M0025 fixes: winner evidence backfill, MXFP8 discovery precision, isolation, greedy pair."""
    from types import SimpleNamespace as NS
    from unittest.mock import patch

    from qorerl.observability.calibration import _evidence
    from qorerl.recipes import smoothquant_model as sm
    from qorerl.recipes.smoothquant import prepare_smoothquant_candidate
    from qorerl.recipes.spec import resolve_recipe
    from qorerl.recipes.state import RecipeState

    bf = torch.bfloat16
    # 1) R-02: discovery_only respects precision='mxfp8' (block 32, rejecting explicit block 16)
    rows = torch.ones((20, 32), dtype=bf)
    rows[:, 1:16] = 0.01
    t_down = "model.layers.1.mlp.down_proj.weight"
    cfg_auto = CalibrationConfig(discovery_only=True, sparse_channel_ratio=4.0, quant_block_size=None)
    _, rep_auto = prepare_smoothquant_candidate({}, {t_down: rows}, {}, cfg_auto, precision="mxfp8")
    assert rep_auto[0]["status"] == "not_selected"
    cfg_bad = CalibrationConfig(discovery_only=True, sparse_channel_ratio=4.0, quant_block_size=16)
    with pytest.raises(ValueError, match="MXFP8 block size 32"):
        prepare_smoothquant_candidate({}, {t_down: rows}, {}, cfg_bad, precision="mxfp8")

    class SyntheticReplay:
        fit_indices = list(range(20))
        heldout_indices = [22, 23]
        select_group_ids = [13, 14]
        fit_rows, select_rows, heldout_rows = 20, 2, 2
        reference_execution = "cpu_fixture"

        def __init__(self, samples, distance):
            self.samples, self.distance = samples, distance
            self.boundaries, self.holds = set(), 0

        def run_splits(self, **_kw):
            raise AssertionError("expected selective replay")

        def run_selective(
            self,
            *,
            reference,
            state,
            collect_inputs,
            need_select,
            need_heldout,
            record_prefix_layers,
            start_layer,
        ):
            self.boundaries.update(record_prefix_layers)
            if state is not None and need_heldout:
                self.holds += 1
            if state is not None:
                assert start_layer in self.boundaries
            d = 0.0 if reference else (1.0 if state is None else self.distance(state.smoothing_factors))
            logits = torch.tensor([[1.0, d], [1.0, d]])
            return (
                self.samples if collect_inputs else {},
                logits if need_select else torch.empty(0, 0),
                logits if need_heldout else torch.empty(0, 0),
            )

    def mk_cfg(**kw):
        cal = dict(
            evaluation_scope="model_logits",
            candidate_strategy="selective",
            factor_mode="both",
            alpha=0.5,
            alpha_candidates=(0.25, 0.5),
            sparse_channel_ratio=4.0,
            activation_quantile=0.95,
            min_channel_occupancy=0.5,
            min_factor_log2_drift=0.25,
            min_select_group_improve_fraction=0.6,
            max_singleton_layers=12,
            two_stage_refine_top_layers=4,
            include_all_fitted=False,
            include_fc1_fitted=True,
            sampling_strategy="balanced",
        )
        return NS(calibration=CalibrationConfig(**(cal | kw)), model="synthetic", model_revision="v1")

    # 2) R-04: Winner evidence backfill matches winning payload (drift 0.75, non-identity count 1)
    st = RecipeState(resolve_recipe("smoothquant-mlp-v1", {"precision": "nvfp4"}))
    w = torch.ones((64, 32), dtype=bf)
    name = st.add_target(0, w, projection="gate_up_proj")
    x = torch.ones((24, 32), dtype=bf)
    x[:, 0] = 8.0
    x[:2, 1] = 100.0
    x[20:, 2] = 100.0
    rp1 = SyntheticReplay({name: x}, lambda f: abs(f[name][0].item() - 8.0**0.25))
    res1 = sm.prepare_candidate(mk_cfg(), st, NS(weights={name: w}), rp1)
    ev1 = _evidence(res1.evidence[0])
    s1 = torch.tensor(res1.candidate["scales"][name])
    assert ev1["alpha"] == pytest.approx(0.25)
    assert ev1["max_factor_log2_drift"] == pytest.approx(float(s1.log2().abs().max()))

    x2 = x.clone()
    w2 = w.clone()
    x2[:, 0] = 4.0
    w2[:, 0] = 2.5
    x2[:, 1] = 16.0
    rp2 = SyntheticReplay({name: x2}, lambda f: abs(f[name][0].item() - 1.0) + abs(f[name][1].item() - 4.0))
    res2 = sm.prepare_candidate(mk_cfg(), st, NS(weights={name: w2}), rp2)
    ev2 = _evidence(res2.evidence[0])
    s2 = torch.tensor(res2.candidate["scales"][name])
    assert int((s2 != 1).sum()) == 1
    assert ev2["non_identity_channels"] == 1 and ev2["masked_channels"] == 2

    # 3) R-07: Invalid sibling isolation keeps valid Stage-1 winner across secondary spec
    st3 = RecipeState(resolve_recipe("smoothquant-mlp-v1", {"precision": "nvfp4"}))
    w3 = torch.ones((64, 32), dtype=bf)
    winner = st3.add_target(0, w3, projection="gate_up_proj")
    sibling = st3.add_target(1, w3, projection="gate_up_proj")
    x3 = torch.ones((24, 32), dtype=bf)
    x3[:, 0] = 8.0
    orig_fit = sm._fit_joint_factors

    def injected_fit(*a, **kw):
        factors, ev = orig_fit(*a, **kw)
        if kw["power_of_two"] and kw["alpha"] == 0.25:
            del factors[sibling]
            next(row for row in ev if row["target"] == sibling).update(status="invalid_candidate")
        return factors, ev

    def eval_winner_specs():
        rp_s = SyntheticReplay({winner: x3, sibling: x3}, lambda f: 0.01 if f[winner][0] > 1 else 1.1)
        out = sm.prepare_candidate(mk_cfg(), st3, NS(weights={winner: w3, sibling: w3}), rp_s)
        return {c["label"] for c in out.comparison["candidates"] if c["targets"] == [winner]}

    base_specs = eval_winner_specs()
    with patch.object(sm, "_fit_joint_factors", injected_fit):
        isolated_specs = eval_winner_specs()
    assert base_specs == isolated_specs and "only_L0_fc1:power_of_two@a0.25" in isolated_specs

    # 4) R-09: Bounded greedy stepwise subset finds optimal 2-layer pair when 3-layer union degrades
    st4 = RecipeState(resolve_recipe("smoothquant-mlp-v1", {"precision": "nvfp4"}))
    names4 = [st4.add_target(i, w3, projection="gate_up_proj") for i in range(3)]

    def pair_delta(f):
        subset = tuple(i for i, n in enumerate(names4) if f[n][0] > 1)
        return {(0,): 0.4, (1,): 0.5, (2,): 0.6, (0, 1): 0.0}.get(subset, 1.2)

    rp4 = SyntheticReplay(dict.fromkeys(names4, x3), pair_delta)
    out4 = sm.prepare_candidate(mk_cfg(), st4, NS(weights=dict.fromkeys(names4, w3)), rp4)
    sizes4 = sorted({len(rec["targets"]) for rec in out4.comparison["candidates"]})
    assert sizes4 == [1, 2, 3] and rp4.holds == 1
    assert out4.comparison["targets"] == names4[:2]


def test_single_checkpoint_nvfp4_diagnostic_dryrun_covers_all_four_phases(tmp_path):
    """End-to-end CPU dry-run of scripts/b200/diagnose_nvfp4_checkpoint.py covering Phases 0..3."""
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts/b200/diagnose_nvfp4_checkpoint.py"
    spec = importlib.util.spec_from_file_location("diagnose_nvfp4_checkpoint", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_json = tmp_path / "diag_report.json"
    args = mod.build_parser().parse_args(["--backend", "torch_test", "--output", str(out_json)])
    report = mod.run_diagnostic(args)

    assert out_json.exists()
    assert report["phase0_determinism"]["self_replay_kl"] == 0.0
    p1 = report["phase1_precision_interventions"]
    assert p1["arms"]["fc1_only_nvfp4"]["low_precision_target_count"] == 3
    assert p1["arms"]["fc2_only_nvfp4"]["low_precision_target_count"] == 3
    assert p1["arms"]["full_mlp_nvfp4"]["low_precision_target_count"] == 6
    assert p1["interaction_k12_minus_k1_minus_k2"] == pytest.approx(
        p1["k12_full_mlp"] - p1["k1_fc1_only"] - p1["k2_fc2_only"]
    )
    p2 = report["phase2_anatomy_and_smoothquant"]
    for audit_row in p2["payload_evidence_audit"].values():
        assert audit_row["matches_evidence"] is True
    p3 = report["phase3_backward_and_update_fidelity"]
    assert p3["nvfp4_s1_vs_bf16"]["canonical_grad"]["finite"] is True
    assert p3["nvfp4_s1_vs_bf16"]["one_step_delta_w"]["finite"] is True
    assert p3["local_projection_backward"]["nvfp4_s1_vs_bf16"]["dW"]["finite"] is True


def test_candidate_projections_and_zero_singletons_emit_only_all_fc1():
    """candidate_projections=('gate_up_proj',) + max_singleton_layers=0 evaluates only all_fc1."""
    from types import SimpleNamespace as NS

    from qorerl.observability.calibration import _comparison
    from qorerl.recipes import smoothquant_model as sm
    from qorerl.recipes.calibration import CalibrationConfig
    from qorerl.recipes.spec import resolve_recipe
    from qorerl.recipes.state import RecipeState

    with pytest.raises(ValueError, match="max_singleton_layers=0 requires"):
        CalibrationConfig(
            evaluation_scope="model_logits",
            candidate_strategy="selective",
            max_singleton_layers=0,
            include_all_fitted=False,
            include_fc1_fitted=False,
        )
    with pytest.raises(ValueError, match="candidate_projections"):
        CalibrationConfig(candidate_projections=("invalid_proj",))

    bf = torch.bfloat16
    st = RecipeState(resolve_recipe("smoothquant-mlp-v1", {"precision": "nvfp4"}))
    w = torch.ones((64, 32), dtype=bf)
    fc1_names = [st.add_target(i, w, projection="gate_up_proj") for i in range(2)]
    down_names = [st.add_target(i, w, projection="down_proj") for i in range(2)]

    x = torch.ones((24, 32), dtype=bf)
    x[:, 0] = 16.0
    samples = {n: x for n in (*fc1_names, *down_names)}
    weights = {n: w for n in (*fc1_names, *down_names)}

    base = torch.arange(16, dtype=bf).repeat(12, 1)

    class Replay:
        reference_execution = "cpu_fixture"
        fit_rows, select_rows, heldout_rows = 12, 6, 6
        fit_indices = list(range(12))
        heldout_indices = list(range(18, 24))
        select_group_ids = [0, 0, 0, 1, 1, 1]
        precision = "nvfp4"
        sequences = _initial_sequences = (1,)

        def run_splits(self, **_kw):
            raise AssertionError("expected selective replay")

        def run_selective(self, *, state=None, reference=False, collect_inputs=False, **kw):
            smoothed = state and all(state.smoothing_factors[n][0] > 1 for n in fc1_names)
            d = 0.0 if reference else (0.1 if smoothed else 1.0)
            out = base.clone()
            out[:, 0] = base[:, 0] + d
            s = {k: v.clone() for k, v in samples.items()} if collect_inputs else {}
            sel = out[:6] if kw.get("need_select") else None
            hold = out[6:] if kw.get("need_heldout") else None
            return s, sel, hold

    cfg = NS(
        calibration=CalibrationConfig(
            evaluation_scope="model_logits",
            candidate_strategy="selective",
            factor_mode="continuous",
            alpha=0.25,
            alpha_candidates=(0.25,),
            activation_quantile=0.95,
            sparse_channel_ratio=4.0,
            min_channel_occupancy=0.5,
            min_factor_log2_drift=0.25,
            min_select_group_improve_fraction=0.5,
            max_singleton_layers=0,
            include_all_fitted=False,
            include_fc1_fitted=True,
            candidate_projections=("gate_up_proj",),
            sampling_strategy="balanced",
        ),
        model="synthetic",
        model_revision="v1",
    )
    out = sm.prepare_candidate(cfg, st, NS(weights=weights), Replay())
    assert out.comparison["status"] == "proposed"
    assert [c["label"] for c in out.comparison["candidates"]] == ["all_fc1"]
    assert set(out.candidate["scales"]) == set(fc1_names)
    parsed = _comparison(out.comparison)
    assert parsed["max_singleton_layers"] == 0
    assert parsed["candidate_projections"] == ["gate_up_proj"]


def test_paired_frozen_probe_triggers_refresh_and_allows_rollback_to_identity():
    """Step-5 blindspot regression: active S worse than S=1 on same W must not skip and can roll back."""
    from types import SimpleNamespace as NS

    from qorerl.observability.calibration import _comparison
    from qorerl.recipes import smoothquant_model as sm
    from qorerl.recipes.calibration import CalibrationConfig
    from qorerl.recipes.spec import resolve_recipe
    from qorerl.recipes.state import RecipeState

    bf = torch.bfloat16
    st = RecipeState(resolve_recipe("smoothquant-mlp-v1", {"precision": "nvfp4"}))
    w = torch.ones((64, 32), dtype=bf)
    fc1_names = [st.add_target(i, w, projection="gate_up_proj") for i in range(2)]
    stale_s = torch.ones(32, dtype=torch.float32)
    stale_s[0] = 2.0
    st.install_smoothing_factors({n: stale_s.clone() for n in fc1_names})

    # Activations are calm (no outlier > 4), so no new smoothing factor beats S=1,
    # while stale_s hurts logits compared to S=1.
    x = torch.ones((24, 32), dtype=bf)
    samples = {n: x for n in fc1_names}
    weights = {n: w for n in fc1_names}
    base = torch.arange(16, dtype=torch.float32).repeat(12, 1)

    class Replay:
        reference_execution = "cpu_fixture"
        fit_rows, select_rows, heldout_rows = 12, 6, 6
        fit_indices = list(range(12))
        heldout_indices = list(range(18, 24))
        select_group_ids = [0, 0, 0, 1, 1, 1]
        precision = "nvfp4"
        sequences = _initial_sequences = (1,)
        frozen_probe = {
            "plan": [("dummy",)],
            "rows": 8,
            "sequences": 2,
            "digest": "fbb4d4304842fe03",
            "last_kl": 0.03458,
        }

        def run_splits(self, **_kw):
            raise AssertionError("expected selective replay")

        def run_frozen_probe(self, *, state=None, reference=False):
            active = st if state is None else state
            has_stale = any(bool((active.smoothing_factors[n] != 1.0).any()) for n in fc1_names)
            out = base[:8].clone()
            if not reference:
                # Stale S gives KL ~0.03723 (< 1.15 * 0.03458 = 0.03977), while S=1 gives lower KL!
                out[:, 0] += 0.55 if has_stale else 0.15
            return out

        def run_selective(self, *, state=None, reference=False, collect_inputs=False, **kw):
            active = st if state is None else state
            has_stale = any(bool((active.smoothing_factors[n] != 1.0).any()) for n in fc1_names)
            out = base.clone()
            if not reference:
                out[:, 0] += 0.8 if has_stale else 0.1
            s = {k: v.clone() for k, v in samples.items()} if collect_inputs else {}
            return (
                s,
                out[:6] if kw.get("need_select") else None,
                out[6:] if kw.get("need_heldout") else None,
            )

    cfg = NS(
        calibration=CalibrationConfig(
            evaluation_scope="model_logits",
            candidate_strategy="selective",
            factor_mode="continuous",
            alpha=0.25,
            alpha_candidates=(0.25,),
            min_select_group_improve_fraction=1.0,
            max_singleton_layers=0,
            include_all_fitted=False,
            include_fc1_fitted=True,
            candidate_projections=("gate_up_proj",),
            sampling_strategy="balanced",
            frozen_probe_max_rows=8,
            drift_trigger_kl_ratio=1.15,
        ),
        model="synthetic",
        model_revision="v1",
    )
    replay = Replay()
    # Set last_kl high enough that cur_kl / last_kl < 1.15 (mimicking Step-5 1.077x < 1.15x).
    probe0 = sm._evaluate_frozen_probe(st, replay)
    assert probe0["current_kl"] > probe0["uncalibrated_kl"]
    assert probe0["paired_kl_delta"] > 0
    assert probe0["paired_kl_ratio"] > 1.0
    replay.frozen_probe["last_kl"] = probe0["current_kl"] / 1.08

    out = sm.prepare_candidate(cfg, st, NS(weights=weights), replay)
    assert out.comparison["reason"] != "drift_below_trigger_threshold"
    assert out.comparison["status"] == "proposed"
    assert out.comparison["selected_candidate"] == "reset_to_identity"
    assert out.candidate is not None
    for vec in out.candidate["scales"].values():
        assert all(v == 1.0 for v in vec)
    parsed = _comparison(out.comparison)
    assert parsed["status"] == "proposed"
    assert parsed["frozen_probe"]["paired_kl_delta"] > 0
    assert parsed["frozen_probe"]["paired_kl_ratio"] > 1.0


def test_gate_safety_codex_p0_boundaries_and_l2_regression_cap():
    """Verify fail-closed group checks, unified aggregate drift, config validation, and L2 cap."""
    from copy import deepcopy
    from types import SimpleNamespace as NS

    from qorerl.observability.calibration import _comparison
    from qorerl.recipes import smoothquant_model as sm
    from qorerl.recipes.calibration import CalibrationConfig
    from qorerl.recipes.spec import resolve_recipe
    from qorerl.recipes.state import RecipeState

    # Config validation checks.
    with pytest.raises(ValueError, match="candidate_projections"):
        CalibrationConfig(evaluation_scope="local", candidate_projections=("gate_up_proj",))
    with pytest.raises(ValueError, match="include_fc1_fitted"):
        CalibrationConfig(
            evaluation_scope="model_logits",
            candidate_strategy="selective",
            include_fc1_fitted=True,
            candidate_projections=("down_proj",),
        )
    with pytest.raises(ValueError, match="max_logits_relative_l2_regression"):
        CalibrationConfig(evaluation_scope="local", max_logits_relative_l2_regression=0.05)

    def _run(
        *,
        n=2,
        groups=2,
        min_drift=0.25,
        all_fitted=False,
        mixed=False,
        improve=True,
        l2_reg_cap=None,
        l2_worsen=False,
    ):
        st = RecipeState(resolve_recipe("smoothquant-mlp-v1", {"precision": "nvfp4"}))
        w = torch.ones((64, 32), dtype=torch.bfloat16)
        names = [
            st.add_target(i, w, projection=p) for p in ("gate_up_proj", "down_proj") for i in range(n)
        ]
        X = {k: torch.ones((24, 32), dtype=torch.bfloat16) for k in names}
        for i, k in enumerate(names):
            X[k][:, 0] = 6.0 if (mixed and i == 1) else 16.0
        cfg = NS(
            model="synthetic",
            model_revision="v1",
            calibration=CalibrationConfig(
                evaluation_scope="model_logits",
                candidate_strategy="selective",
                alpha=0.25,
                alpha_candidates=(0.25,),
                activation_quantile=0.95,
                sparse_channel_ratio=4.0,
                min_channel_occupancy=0.5,
                min_factor_log2_drift=min_drift,
                min_select_group_improve_fraction=1.0,
                max_singleton_layers=0,
                include_all_fitted=all_fitted,
                include_fc1_fitted=True,
                candidate_projections=("gate_up_proj",),
                sampling_strategy="balanced",
                max_logits_relative_l2_regression=l2_reg_cap,
            ),
        )

        class Replay:
            reference_execution = "cpu_fixture"
            fit_rows, select_rows, heldout_rows = 12, 6, 6
            fit_indices = list(range(12))
            heldout_indices = list(range(18, 24))
            select_group_ids = [i % groups for i in range(6)] if groups else []
            precision = "nvfp4"
            sequences = _initial_sequences = (1,)

            def run_splits(self, **_kw):
                raise AssertionError("expected selective replay")

            def run_selective(self, *, state=None, reference=False, collect_inputs=False, **kw):
                smoothed = state and any(bool((state.smoothing_factors[k] != 1.0).any()) for k in names)
                logits = torch.arange(16, dtype=torch.float32).repeat(12, 1)
                if not reference:
                    if not smoothed:
                        logits[:, 0] += 1.0
                    elif improve:
                        logits[:, 0] += 0.1
                        if l2_worsen:
                            # Constant shift leaves softmax/KL unchanged while increasing logits L2!
                            logits += 2.0
                    else:
                        logits[:, 0] += 2.0
                return (
                    deepcopy(X) if collect_inputs else {},
                    logits[:6] if kw.get("need_select") else None,
                    logits[6:] if kw.get("need_heldout") else None,
                )

        return sm.prepare_candidate(cfg, st, NS(weights={k: w for k in names}), Replay())

    # 1) Missing or single select group must fail closed, never auto-propose.
    assert _run(groups=1).comparison["reason"] == "insufficient_select_groups"
    assert _run(groups=0).comparison["reason"] == "insufficient_select_groups"
    # 2) Overall non-improvement must not be masked by group-consistency reason.
    assert _run(improve=False).comparison["reason"] == "no_candidate_improved_kl_on_select"
    # 3) Single eligible layer with max_singleton_layers=0 reports insufficient targets, not low drift.
    assert _run(n=1).comparison["reason"] == "insufficient_targets_for_aggregate_candidate"
    # 4) Unified drift enforcement blocks both all_fc1 and all_fitted when below threshold or mixed.
    assert (
        _run(min_drift=10.0, all_fitted=True).comparison["reason"]
        == "all_candidates_below_min_factor_drift"
    )
    assert _run(min_drift=0.85, mixed=True).comparison["reason"] == "all_candidates_below_min_factor_drift"
    # 5) Identical all_fc1 & all_fitted target sets are deduplicated to one candidate.
    same = _run(all_fitted=True)
    assert same.comparison["status"] == "proposed"
    assert [c["label"] for c in same.comparison["candidates"]] == ["all_fc1"]
    # 6) Held-out L2 regression guard blocks KL-improving candidates that inflate logits L2.
    blocked = _run(l2_reg_cap=0.05, l2_worsen=True)
    assert blocked.comparison["status"] == "error_cap_exceeded"
    assert blocked.comparison["reason"] == "above_max_logits_relative_l2_regression"
    assert blocked.candidate is None
    # 7) Observability parser rejects projection conflicts and single_layer under max_singleton_layers=0.
    bad_proj = deepcopy(same.comparison)
    bad_proj["candidate_projections"] = ["down_proj"]
    with pytest.raises(ValueError, match="candidate_projections"):
        _comparison(bad_proj)
    bad_single = deepcopy(same.comparison)
    bad_single["candidates"][0]["kind"] = "single_layer"
    with pytest.raises(ValueError, match="max_singleton_layers=0"):
        _comparison(bad_single)


def test_pure_intra_block_layer_score_and_per_token_x_ratio_symmetry():
    """Sparse discovery uses occupancy-filtered intra-block ratios; x_ratio computes token ratios first."""
    from qorerl.recipes import smoothquant_model as sm
    from qorerl.recipes.calibration import (
        CalibrationConfig,
        activation_windows,
        block_medians,
        channel_activation_stat,
        channel_block_ratios,
    )
    from qorerl.recipes.state import gate_up_proj_name

    name = gate_up_proj_name(0)

    # 1a) Uniform blocks with different inter-block amplitude: block 0 is all 20.0, blocks 1..7 are all 1.0.
    # Global max/mean = 20 / 3.375 = 5.93 >= 4.0, yet every 16-channel block is completely uniform (1.0x)!
    uniform_blocks = torch.ones((32, 128), dtype=torch.bfloat16)
    uniform_blocks[:, :16] = 20.0
    cfg = CalibrationConfig(
        discovery_only=True,
        outlier_threshold=4.0,
        activation_quantile=0.95,
        sparse_channel_ratio=4.0,
        min_channel_occupancy=0.5,
        quant_block_size=16,
    )
    ((_, _, _, ev_uniform),) = list(activation_windows({name: uniform_blocks}, cfg))
    assert ev_uniform["status"] == "not_selected"
    assert ev_uniform["outlier_score"] == pytest.approx(0.0)

    # 1b) 10% burst impostor (P95 = 100.0, occ = 0.10 < 0.5) must NOT trigger layer discovery.
    burst = torch.ones((100, 32), dtype=torch.bfloat16)
    burst[:10, 0] = 100.0
    ((_, _, _, ev_burst),) = list(activation_windows({name: burst}, cfg))
    assert ev_burst["status"] == "not_selected"
    assert ev_burst["outlier_score"] == pytest.approx(0.0)
    assert sm._live_outlier_scores({name: burst}, cfg, fit_indices=list(range(100)))[name] == pytest.approx(
        0.0
    )

    # 2) Per-token intra-block ratio BEFORE cross-token P95:
    # 18 quiet tokens have [1.0 x 15, 16.0] (16x intra-block), 2 loud tokens have [16.0 x 15, 64.0] (4x).
    # Old P95(X)/median(P95(X)) gave 64 / 16 = 4.0x; true per-token P95(ratio) recovers 16.0x (S = 4.0).
    varying_norm = torch.ones((20, 32), dtype=torch.bfloat16)
    varying_norm[:18, 15] = 16.0
    varying_norm[18:, :15] = 16.0
    varying_norm[18:, 15] = 64.0
    old_p95 = channel_activation_stat(varying_norm, 0.95)
    old_ratio = (old_p95 / block_medians(old_p95, 16))[15].item()
    new_ratio = channel_block_ratios(varying_norm, 16, 0.95)[15].item()
    assert old_ratio == pytest.approx(4.0)
    assert new_ratio == pytest.approx(16.0)

    fit_cfg = CalibrationConfig(
        evaluation_scope="model_logits",
        candidate_strategy="selective",
        alpha=0.5,
        outlier_threshold=4.0,
        activation_quantile=0.95,
        sparse_channel_ratio=4.0,
        min_channel_occupancy=0.5,
        quant_block_size=16,
        max_rows=40,
    )
    w = torch.ones((32, 32), dtype=torch.bfloat16)
    factors, _ = sm._fit_joint_factors(
        {name: torch.cat([varying_norm, varying_norm], dim=0)},
        {name: w},
        {},
        fit_cfg,
        fit_indices=list(range(20)),
        eval_indices=list(range(20, 40)),
        precision="nvfp4",
    )
    assert factors[name][15].item() == pytest.approx(4.0)


def test_discover_bf16_fc1_layers_and_tiered_recipe2_plus_recipe1_composition():
    """Recipe #2 discovery selects persistent >=25x fc1 layers; SmoothQuant calibrates remaining fc1."""
    from qorerl.engines.torch_test import TestLearner, TestRollout
    from qorerl.recipes.calibration import discover_bf16_fc1_layers
    from qorerl.recipes.state import down_proj_name, gate_up_proj_name
    from qorerl.training.config import TrainConfig
    from qorerl.training.contracts import TrainingBatch, Trajectory

    # 1) Probe discovery:
    # - L0 fc1: moderate 12x persistent -> NOT shielded (< 25x), handled by SmoothQuant
    # - L1 fc1: heavy 64x persistent (80% occupancy) -> SHIELDED in BF16
    # - L2 fc1: 100x burst on only 10% tokens -> NOT shielded (occupancy 0.10 < 0.50)
    # - L35 fc1: heavy 128x persistent (100% occupancy) -> SHIELDED in BF16
    # - L2 down_proj: 3480x SwiGLU post-gate zero-median artifact -> IGNORED (not fc1)
    l0 = torch.ones((40, 32), dtype=torch.bfloat16)
    l0[:, 3] = 12.0
    l1 = torch.ones((40, 32), dtype=torch.bfloat16)
    l1[:32, 7] = 64.0
    l2_burst = torch.ones((40, 32), dtype=torch.bfloat16)
    l2_burst[:4, 0] = 100.0
    l35 = torch.ones((40, 32), dtype=torch.bfloat16)
    l35[:, 15] = 128.0
    l2_down = torch.zeros((40, 32), dtype=torch.bfloat16)
    l2_down[:, :7] = 0.001
    l2_down[:, 15] = 3.5

    samples = {
        gate_up_proj_name(0): l0,
        gate_up_proj_name(1): l1,
        gate_up_proj_name(2): l2_burst,
        gate_up_proj_name(35): l35,
        down_proj_name(2): l2_down,
    }
    selected, diag = discover_bf16_fc1_layers(samples, shield_outlier_threshold=25.0, precision="nvfp4")
    assert selected == [1, 35]
    assert [row["layer"] for row in diag] == [0, 1, 2, 35]
    capped, _ = discover_bf16_fc1_layers(
        samples, shield_outlier_threshold=25.0, precision="nvfp4", max_shield_layers=1
    )
    assert capped == [35]

    # 2) Tiered Recipe #2 + Recipe #1 on TestLearner/TestRollout:
    # Shield L0 fc1 (65,536x gain) in native BF16; keep L0 down_proj + L1/L2 (fc1 + down_proj) in MXFP8,
    # and run SmoothQuant strictly on the remaining unshielded fc1 projections (L1 & L2).
    cfg = TrainConfig(
        learner_backend="torch_test",
        rollout_backend="torch_test",
        model="cpu-fixture",
        recipe_id="mxfp8-smoothquant-mlp-v1",
        recipe_options={"bf16_fc1_layers": [0], "allow_layer_expansion": True},
        recipe_calibration={
            "evaluation_scope": "model_logits",
            "candidate_strategy": "selective",
            "factor_mode": "continuous",
            "alpha": 0.5,
            "alpha_candidates": [0.5],
            "include_all_fitted": False,
            "include_fc1_fitted": True,
            "candidate_projections": ["gate_up_proj"],
            "sampling_strategy": "balanced",
            "max_rows": 24,
            "min_relative_improvement": 0.0,
        },
    )
    learner = TestLearner(cfg)
    rollout = TestRollout(cfg)
    assert gate_up_proj_name(0) not in learner.recipe_state.targets
    assert down_proj_name(0) in learner.recipe_state.targets
    assert gate_up_proj_name(1) in learner.recipe_state.targets
    assert gate_up_proj_name(2) in learner.recipe_state.targets

    snap0 = learner.export_weights()
    assert rollout.install_weights(snap0) == learner.policy_version

    pv = learner.policy_version
    trajs = [
        Trajectory(g, s, (1, 4 + g, 5 + s), (6, 7, 8, 9, 2), (-0.5,) * 5, "1", "stop", pv)
        for g in range(6)
        for s in range(2)
    ]
    batch = TrainingBatch(trajs, torch.ones(len(trajs)), torch.zeros(len(trajs)), pv)
    prep = learner.prepare_candidate(batch, force_refresh=True)
    assert gate_up_proj_name(0) not in {row["target"] for row in prep.evidence}
    if prep.candidate is not None:
        assert gate_up_proj_name(0) not in prep.candidate["scales"]
        new_pv = learner.apply_candidate(prep.candidate)
        snap1 = learner.export_weights()
        assert rollout.install_weights(snap1) == new_pv
