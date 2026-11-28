"""CPU checks for the native experiment's reproducibility and stage gates."""

import argparse
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/b200/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def suite(tmp_path):
    experiment = load_script("experiment")
    args = argparse.Namespace(
        suite=str(tmp_path / "suite"),
        env_root=str(tmp_path / "envs"),
        steps=60,
        calibration_every=20,
        evaluation_scope="model_logits",
        approval="auto",
        max_logprob_gap=0.1,
    )
    experiment.prepare(args)
    path = Path(args.suite)
    return experiment, args, path, json.loads((path / "experiment.json").read_text())


def test_comparable_pinned_configs(suite):
    from qorerl.training.config import TrainConfig

    experiment, _, path, manifest = suite
    configs = [TrainConfig.load(path / f"{s}.json") for s in experiment.STAGES]
    assert re.fullmatch(r"[a-f0-9]{40}", manifest["model_revision"])
    assert {c.model_revision for c in configs} == {manifest["model_revision"]}
    common = [c.to_dict() for c in configs]
    for config in common:
        for key in ("recipe_id", "recipe_options", "recipe_calibration"):
            config.pop(key)
    assert common[0] == common[1] == common[2]
    assert configs[0].recipe.precision == "bf16"
    assert configs[1].recipe.layers == configs[2].recipe.layers == (7, 15, 20, 25)
    assert configs[2].recipe.eligible_layers(28) == (7, 15, 20, 25)
    assert configs[2].calibration.evaluation_scope == "model_logits"
    assert configs[2].calibration.refresh_every_optimizer_steps == 20
    assert configs[2].calibration.approval == "auto"
    assert configs[2].calibration.min_relative_improvement == 0.01
    assert common[0]["learner_runtime_env"] != common[0]["rollout_runtime_env"]


def test_refuses_overwrite(suite):
    experiment, args, _, _ = suite
    with pytest.raises(FileExistsError):
        experiment.prepare(args)


def test_source_revision_survives_ssh_environment_filtering(tmp_path, monkeypatch):
    experiment = load_script("experiment")
    monkeypatch.setattr(experiment, "REPO", tmp_path)
    monkeypatch.delenv("QORERL_SOURCE_REVISION", raising=False)
    (tmp_path / ".source-revision").write_text("a" * 40 + "\n")
    assert experiment.source_revision() == "a" * 40


@pytest.mark.parametrize("gap", [float("nan"), float("inf"), -1])
def test_rejects_invalid_numerical_budget(suite, gap):
    experiment, args, _, _ = suite
    args.max_logprob_gap = gap
    with pytest.raises(ValueError, match="finite"):
        experiment.prepare(args)


def test_changed_config_cannot_reuse_gate(suite):
    experiment, _, path, manifest = suite
    config = path / "mxfp8.json"
    data = json.loads(config.read_text())
    data["recipe_options"]["layers"] = [7]
    experiment.write_json(config, data)
    with pytest.raises(ValueError, match="Configuration changed"):
        experiment.check_stage(path, "mxfp8", manifest)


@pytest.mark.parametrize("result", [None, "incomplete", "failed"])
def test_preceding_stage_must_pass(suite, result):
    experiment, _, path, manifest = suite
    if result:
        audit = experiment.stage_directory(path, "bf16") / "audit"
        audit.mkdir(parents=True)
        experiment.write_json(audit / "report.json", {"result": result})
    with pytest.raises(ValueError, match="bf16 must pass"):
        experiment.check_stage(path, "mxfp8", manifest)
    experiment.check_stage(path, "bf16", manifest)


def test_smoothquant_requires_both_baselines(suite):
    experiment, _, path, manifest = suite
    for stage in ("bf16", "mxfp8"):
        with pytest.raises(ValueError, match="must pass"):
            experiment.check_stage(path, "smoothquant", manifest)
        audit = experiment.stage_directory(path, stage) / "audit"
        audit.mkdir(parents=True)
        experiment.write_json(audit / "report.json", {"result": "passed"})
    experiment.check_stage(path, "smoothquant", manifest)


def test_local_mode_remains_available(suite):
    experiment, args, path, _ = suite
    args.suite = str(path.parent / "local")
    args.evaluation_scope = "local"
    args.approval = "manual"
    experiment.prepare(args)
    config = json.loads((Path(args.suite) / "smoothquant.json").read_text())
    assert config["recipe_calibration"]["evaluation_scope"] == "local"
    assert config["recipe_calibration"]["approval"] == "manual"


def test_split_locks_preserve_every_package_and_hash(tmp_path):
    splitter = load_script("split_lock")
    locks = {}
    for role in ("learner", "rollout"):
        source = ROOT / f"environments/b200/{role}.txt"
        target = tmp_path / role
        splitter.split_lock(source, target)
        original = source.read_text()
        parts = [p.read_text() for p in target.glob("*.txt")]

        def packages(text):
            return re.findall(r"^([a-z0-9-]+)(?:==|\s+@\s+)([^\s]+)", text, re.MULTILINE)

        locks[role] = dict(packages(original))
        assert sorted(packages(original)) == sorted(packages("\n".join(parts)))
        assert sorted(re.findall(r"--hash=sha256:\w+", original)) == sorted(
            re.findall(r"--hash=sha256:\w+", "\n".join(parts))
        )
        assert "torch==2.13.0" in (target / "packages.txt").read_text()
        assert "transformer-engine-torch==2.18.0" in (target / "extensions.txt").read_text()
        assert "pip==25.1.1" in (target / "tools.txt").read_text()
    for name in ("torch", "ray", "cloudpickle", "transformer-engine", "transformer-engine-torch"):
        assert locks["learner"][name] == locks["rollout"][name]
    assert locks["learner"]["transformers"] != locks["rollout"]["transformers"]
    learner_extensions = (tmp_path / "learner/extensions.txt").read_text()
    assert "fast-hadamard-transform @ https://" in learner_extensions
    verifier = load_script("verify_environment")
    assert (
        verifier.locked_versions(ROOT / "environments/b200/learner.txt")["fast-hadamard-transform"] == "1.1.0"
    )


def test_zero_training_exit_still_requires_audit(suite, monkeypatch):
    experiment, args, path, manifest = suite
    for role in ("learner", "rollout"):
        python = Path(args.env_root) / role / "bin/python"
        python.parent.mkdir(parents=True)
        python.touch()
    calls = []

    def command(argv, log, env):
        calls.append(list(map(str, argv)))
        assert env["HF_HUB_OFFLINE"] == "1"
        if "validate-run" in argv:
            raise SystemExit(2)  # e.g. awaiting_review or no real optimizer updates

    class Monitor:
        stopped = False

        def terminate(self):
            self.stopped = True

        def wait(self, timeout):
            assert self.stopped

    monitor = Monitor()
    monkeypatch.setattr(experiment, "source_revision", lambda: manifest["source_revision"])
    monkeypatch.setattr(experiment, "command", command)
    monkeypatch.setattr(experiment.subprocess, "Popen", lambda *a, **kw: monitor)
    with pytest.raises(SystemExit) as exc:
        experiment.run_stage(path, "bf16")
    assert exc.value.code == 2
    assert monitor.stopped
    assert any("train" in call for call in calls)
    assert "--check-checkpoints" in calls[-1]
    assert calls[-1][-2:] == ["--max-logprob-gap", "0.1"]
