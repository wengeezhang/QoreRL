"""Controls used to distinguish sampling bias and transform rounding on real runs."""

from types import SimpleNamespace

import torch

from qorerl.engines.calibration_replay import CalibrationReplay
from qorerl.recipes.state import smooth_input, smooth_weight
from qorerl.training.contracts import PolicyVersion, Trajectory
from scripts.b200.diagnose_smoothquant import coverage, relative_l2


def test_long_first_prompt_exhausts_budget_before_other_groups():
    trajectories = [
        Trajectory(
            i,
            0,
            tuple(range(100 + i)),
            tuple(range(200, 300)),
            tuple([-1.0] * 100),
            "",
            "length",
            PolicyVersion(0, "test"),
        )
        for i in range(4)
    ]
    learner = SimpleNamespace(cfg=SimpleNamespace(is_cpu_test=True))
    replay = CalibrationReplay(learner, trajectories, 128)
    measured = coverage(replay, trajectories)
    assert len(measured) == 1
    assert measured[0]["fit_prompt_rows"] == 64
    assert measured[0]["fit_response_rows"] == 0
    assert measured[0]["heldout_prompt_rows"] == 36
    assert measured[0]["heldout_response_rows"] == 28


def test_power_of_two_transform_control_preserves_bf16_operands_in_normal_range():
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(8, 32, generator=generator).bfloat16()
    w = torch.randn(16, 32, generator=generator).bfloat16()
    s = 2.0 ** torch.arange(-4, 4).repeat(4)
    transformed_x, transformed_w = smooth_input(x, s), smooth_weight(w, s)
    assert torch.equal(transformed_x.double() * s.double(), x.double())
    assert torch.equal(transformed_w.double() / s.double(), w.double())
    reference = x.double() @ w.double().T
    candidate = transformed_x.double() @ transformed_w.double().T
    assert relative_l2(candidate, reference) == 0
