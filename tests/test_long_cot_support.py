"""Unit tests for Long-CoT memory guards, chunked loss, recompute, MathTask, and 2x B200 runner."""

import argparse
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from qorerl.engines.base import validate_unchanged_policy_advance
from qorerl.engines.calibration_replay import CalibrationReplay, build_frozen_probe_plan
from qorerl.engines.single_rank_learner import (
    SingleRankGRPOLearner,
    calibration_entries,
    calibration_sequences,
)
from qorerl.engines.torch_test import TestLearner as _CPULearner
from qorerl.engines.torch_test import TestRollout as _CPURollout
from qorerl.recipes.calibration import CalibrationConfig
from qorerl.runtime.checkpoint import resume_metadata
from qorerl.training.config import TrainConfig
from qorerl.training.contracts import PolicyVersion, Prompt, TrainingBatch, Trajectory
from qorerl.training.math_task import (
    MathTask,
    extract_boxed_answer,
    extract_math_answer,
    load_math_rows,
    math_answers_equal,
)
from qorerl.training.objective import (
    apply_overlong_reward_shaping,
    compute_group_advantages,
    grpo_loss,
    token_log_probs,
)
from qorerl.training.tasks import make_eval_suite, make_task
from qorerl.validation import validate_run
from scripts.b200 import compare_8b_longcot_nvfp4 as longcot_runner
from scripts.b200.prepare_math import (
    clean_dapo_question,
    deduplicate_rows,
    extract_dapo_row,
    filter_overlong_prompts,
    max_prompt_token_length,
    subset_jsonl,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("chunk_tokens", [7, 16, 512])
def test_chunked_grpo_loss_matches_unchunked_value_and_gradients(dtype, chunk_tokens):
    torch.manual_seed(123)
    batch_size, seq_len, vocab_size = 2, 43, 97
    base_logits = torch.randn(batch_size, seq_len, vocab_size, dtype=dtype)
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool)
    mask[:, 5:] = True
    with torch.no_grad():
        behav_lp = token_log_probs(base_logits, labels, chunk_tokens=0) + 0.02 * torch.randn(
            batch_size, seq_len
        )
    advantages = torch.tensor([[0.75], [-0.75]], dtype=torch.float32)
    batch = SimpleNamespace(
        labels=labels,
        response_mask=mask,
        behavior_log_probs=behav_lp,
        advantages=advantages,
    )

    logits_ref = base_logits.clone().detach().requires_grad_(True)
    loss_ref, metrics_ref = grpo_loss(logits_ref, batch, clip_epsilon=0.2, chunk_tokens=0)
    loss_ref.backward()

    logits_chunk = base_logits.clone().detach().requires_grad_(True)
    loss_chunk, metrics_chunk = grpo_loss(
        logits_chunk, batch, clip_epsilon=0.2, chunk_tokens=chunk_tokens
    )
    loss_chunk.backward()

    torch.testing.assert_close(loss_chunk, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(logits_chunk.grad, logits_ref.grad, rtol=1e-5, atol=1e-5)
    for key in metrics_ref:
        assert metrics_chunk[key] == pytest.approx(metrics_ref[key], rel=1e-5, abs=1e-5)

    with torch.no_grad():
        lp_no_grad = token_log_probs(base_logits, labels, chunk_tokens=chunk_tokens)
        lp_ref = token_log_probs(base_logits, labels, chunk_tokens=0)
        torch.testing.assert_close(lp_no_grad, lp_ref, rtol=1e-6, atol=1e-6)


def test_token_log_probs_rejects_invalid_chunk_tokens():
    logits = torch.randn(1, 4, 8)
    labels = torch.zeros(1, 4, dtype=torch.long)
    with pytest.raises(ValueError, match="chunk_tokens"):
        token_log_probs(logits, labels, chunk_tokens=-1)
    with pytest.raises(ValueError, match="chunk_tokens"):
        token_log_probs(logits, labels, chunk_tokens=True)


def test_recompute_granularity_and_loss_chunk_config_and_resume(tmp_path):
    cfg = TrainConfig(recompute_granularity="full", loss_chunk_tokens=256)
    assert cfg.recompute_granularity == "full"
    assert cfg.loss_chunk_tokens == 256

    for bad in ("partial", "auto", 1, True):
        with pytest.raises(ValueError, match="recompute_granularity"):
            TrainConfig(recompute_granularity=bad)
    for bad_chunk in (-1, True, "512"):
        with pytest.raises(ValueError, match="loss_chunk_tokens"):
            TrainConfig(loss_chunk_tokens=bad_chunk)

    ckpt = tmp_path / "step-000001"
    ckpt.mkdir()
    saved_cfg = TrainConfig(steps=5, recompute_granularity=None, loss_chunk_tokens=0)
    (ckpt / "metadata.json").write_text(
        json.dumps(
            {
                "schema": 2,
                "step": 1,
                "policy_version": {"weight_version": 1, "recipe_id": saved_cfg.policy_recipe_id},
                "config": saved_cfg.to_dict(),
            }
        ),
        encoding="utf-8",
    )
    resumed_cfg = replace(saved_cfg, recompute_granularity="full", loss_chunk_tokens=512)
    meta = resume_metadata(ckpt, resumed_cfg)
    assert meta["step"] == 1


@pytest.mark.parametrize(
    "granularity,expected_overrides",
    [
        (None, {}),
        ("selective", {"recompute_granularity": "selective"}),
        (
            "full",
            {
                "recompute_granularity": "full",
                "recompute_method": "uniform",
                "recompute_num_layers": 1,
            },
        ),
    ],
)
def test_megatron_learner_wires_recompute_overrides(monkeypatch, granularity, expected_overrides):
    import transformers

    import qorerl.engines.megatron as meg_mod

    recorded = {}

    class DummyProvider:
        def apply_overrides_and_finalize(self, **kwargs):
            recorded["finalize_kwargs"] = kwargs

        def provide_distributed_model(self, wrap_with_ddp=False):
            model = torch.nn.Linear(4, 4, dtype=torch.bfloat16)
            applied = recorded.get("finalize_kwargs", {}).get("overrides", {})
            model.config = SimpleNamespace(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                context_parallel_size=1,
                sequence_parallel=False,
                num_moe_experts=None,
                recompute_granularity= (
                    None if recorded.get("drop_recompute") else applied.get("recompute_granularity")
                ),
            )
            return [model]

    class DummyBridge:
        def to_megatron_provider(self, load_weights=False):
            return DummyProvider()

        def load_hf_weights(self, modules):
            recorded["loaded_weights"] = True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(torch.distributed, "init_process_group", lambda *a, **kw: None)
    monkeypatch.setattr(meg_mod, "_load_bridge_from_snapshot", lambda model, rev: DummyBridge())
    monkeypatch.setattr(
        transformers.AutoConfig,
        "from_pretrained",
        lambda model, revision=None: SimpleNamespace(
            model_type="qwen3",
            quantization_config=None,
            vocab_size=32,
            num_hidden_layers=2,
        ),
    )
    monkeypatch.setattr(
        transformers.AutoTokenizer,
        "from_pretrained",
        lambda model, revision=None: SimpleNamespace(pad_token_id=0, eos_token_id=1),
    )
    monkeypatch.setattr(
        meg_mod.MegatronLearner,
        "setup_optimizer",
        lambda self, cfg, model, pad_id, device: SingleRankGRPOLearner.setup_optimizer(
            self, cfg, model, pad_id, "cpu"
        ),
    )

    cfg = TrainConfig(
        learner_backend="megatron",
        rollout_backend="vllm",
        recipe_id="bf16-baseline-v1",
        recompute_granularity=granularity,
        loss_chunk_tokens=384,
    )
    learner = meg_mod.MegatronLearner(cfg)
    tf_overrides = recorded["finalize_kwargs"]["overrides"]
    for key in ("recompute_granularity", "recompute_method", "recompute_num_layers"):
        assert tf_overrides.get(key) == expected_overrides.get(key)
    report = learner.execution_report()
    assert report["recompute_granularity"] == granularity
    assert report["loss_chunk_tokens"] == 384
    learner.rendezvous.cleanup()

    if granularity is not None:
        recorded["drop_recompute"] = True
        with pytest.raises(RuntimeError, match="did not apply recompute_granularity"):
            meg_mod.MegatronLearner(cfg)


def test_long_cot_calibration_guards_cap_seq_len_and_diversify_groups():
    cal_cfg = CalibrationConfig(max_rows=256, max_rows_per_group=64, max_seq_len=512)
    assert cal_cfg.max_rows_per_group == 64
    assert cal_cfg.max_seq_len == 512
    with pytest.raises(ValueError, match="max_rows_per_group"):
        CalibrationConfig(max_rows_per_group=0)
    with pytest.raises(ValueError, match="max_seq_len"):
        CalibrationConfig(max_seq_len=1)

    trajectories = []
    for gid in range(4):
        prompt = tuple(range(1000 + gid * 100, 1000 + gid * 100 + 80))
        for branch in range(2):
            resp = tuple(
                range(10_000 + gid * 1000 + branch * 400, 10_000 + gid * 1000 + branch * 400 + 2900)
            )
            trajectories.append(SimpleNamespace(group_id=gid, prompt_ids=prompt, response_ids=resp))

    for strategy in ("balanced", "prefix"):
        entries = list(
            calibration_sequences(
                trajectories,
                256,
                strategy=strategy,
                max_rows_per_group=64,
                max_seq_len=512,
            )
        )
        per_group = {}
        total = 0
        for tokens, shared, gid, _ in entries:
            assert len(tokens) <= 512
            taken = len(tokens) - shared
            per_group[gid] = per_group.get(gid, 0) + taken
            total += taken
        assert total == 256
        assert set(per_group) == {0, 1, 2, 3}
        assert all(count == 64 for count in per_group.values())

    frozen = build_frozen_probe_plan(
        trajectories,
        64,
        strategy="balanced",
        max_rows_per_group=16,
        max_seq_len=300,
    )
    assert frozen is not None
    assert frozen["rows"] == 64
    assert sum(len(positions) for _, _, positions in frozen["plan"]) == 64
    assert all(len(tokens) <= 300 for _, tokens, _ in frozen["plan"])

    learner = SimpleNamespace(
        cfg=SimpleNamespace(is_cpu_test=True, calibration=cal_cfg),
        model=torch.nn.Linear(4, 4),
        device="cpu",
        recipe_installation=None,
        recipe_state=SimpleNamespace(targets={}),
        logits=lambda ids: torch.zeros(ids.shape[0], ids.shape[1], 16),
    )
    replay = CalibrationReplay(
        learner,
        trajectories,
        256,
        sampling_strategy="balanced",
        use_select=True,
    )
    assert replay.total_rows == 256
    assert replay.coverage["prompt_groups"] == 4
    assert replay.coverage["position_sampling"] == "contiguous"
    assert all(len(tokens) <= 512 for tokens, _ in replay.sequences)


def test_strided_position_sampling_spans_full_cot_and_prefers_completed_branch(monkeypatch):
    import qorerl.engines.calibration_replay as replay_mod

    with pytest.raises(ValueError, match="position_sampling"):
        CalibrationConfig(position_sampling="random")

    trajectories = []
    for gid in range(4):
        prompt = tuple(range(100 + gid * 10, 100 + gid * 10 + 50))
        # Branch 0: truncated at 2000 tokens without closing </think>
        trunc_resp = tuple(range(10_000 + gid * 5000, 10_000 + gid * 5000 + 2000))
        trajectories.append(
            SimpleNamespace(
                group_id=gid,
                prompt_ids=prompt,
                response_ids=trunc_resp,
                finish_reason="length",
                text="<think>\nrambling truncated...",
            )
        )
        # Branch 1: completed cleanly at 1500 tokens with </think> and \boxed{}
        done_resp = tuple(range(20_000 + gid * 5000, 20_000 + gid * 5000 + 1500))
        trajectories.append(
            SimpleNamespace(
                group_id=gid,
                prompt_ids=prompt,
                response_ids=done_resp,
                finish_reason="stop",
                text="<think>\nclean derivation\n</think>\n\\boxed{42}",
            )
        )

    entries = list(
        calibration_entries(
            trajectories,
            64,
            strategy="balanced",
            position_sampling="strided",
            max_rows_per_group=16,
        )
    )
    assert len(entries) == 4
    for gid, (tokens, shared, positions, entry_gid, prompt_len) in enumerate(entries):
        assert entry_gid == gid
        assert shared == prompt_len == 50
        assert len(positions) == 16
        assert list(positions) == sorted(set(positions))
        # Preferred branch 1 (len = 50 + 1499 = 1549), spanning from token 50 all the way to 1548!
        assert positions[0] == 50
        assert positions[-1] == 50 + 1499 - 1
        assert tokens[50] == 20_000 + gid * 5000
        assert len(tokens) == positions[-1] + 1

    # Verify CalibrationReplay captures exact strided activations & logits and chunks frozen probe.
    cal_cfg = CalibrationConfig(
        evaluation_scope="model_logits",
        sampling_strategy="balanced",
        position_sampling="strided",
        candidate_strategy="selective",
        max_rows=64,
        max_rows_per_group=16,
    )

    class DummyInstallation:
        def __init__(self):
            self.state = SimpleNamespace(observation_targets=("proj",), targets={"proj": None})
            self.reference_mode = False
            self.calibrator = None
            self.observer = None
            self.calls = {"proj": 0}

    inst = DummyInstallation()

    def fake_logits(batch_ids):
        # Encode exact (token_id, position_idx) into deterministic activations and logits.
        bsz, seq_len = batch_ids.shape
        pos_grid = torch.arange(seq_len, dtype=torch.float32).unsqueeze(0).expand(bsz, seq_len)
        tok_float = batch_ids.to(torch.float32)
        if inst.calibrator is not None:
            assert bsz == 1
            act = torch.stack([tok_float[0], pos_grid[0]], dim=-1)
            inst.calibrator.capture("proj", act)
        return torch.stack([tok_float, pos_grid, tok_float * 0.01], dim=-1)

    frozen = build_frozen_probe_plan(
        trajectories,
        32,
        strategy="balanced",
        position_sampling="strided",
        max_rows_per_group=8,
    )
    assert frozen["rows"] == 32
    assert all(positions[0] == 50 and positions[-1] == 1548 for _, _, positions in frozen["plan"])

    learner = SimpleNamespace(
        cfg=SimpleNamespace(is_cpu_test=True, calibration=cal_cfg),
        model=torch.nn.Linear(2, 2),
        pad_id=0,
        device="cpu",
        recipe_installation=inst,
        recipe_state=inst.state,
        logits=fake_logits,
    )
    replay = CalibrationReplay(learner, trajectories, 64, frozen_probe=frozen)
    assert replay.coverage["position_sampling"] == "strided"
    assert replay.coverage["position_span_max"] == 1499
    inputs, select_logits, heldout_logits = replay.run_splits(collect_inputs=True)
    assert inputs["proj"].shape == (64, 2)
    # Check select & heldout captured activations match select_logits & heldout_logits 1-to-1!
    torch.testing.assert_close(inputs["proj"][replay.select_indices, 0], select_logits[:, 0])
    torch.testing.assert_close(inputs["proj"][replay.select_indices, 1], select_logits[:, 1])
    torch.testing.assert_close(inputs["proj"][replay.heldout_indices, 0], heldout_logits[:, 0])
    torch.testing.assert_close(inputs["proj"][replay.heldout_indices, 1], heldout_logits[:, 1])

    # Force frozen-probe micro-batching (1 sequence per chunk) and verify parity with unchunked!
    unchunked_probe = replay.run_frozen_probe()
    monkeypatch.setattr(replay_mod, "_REPLAY_MAX_BATCH_TOKENS", 1024)
    chunked_probe = replay.run_frozen_probe()
    torch.testing.assert_close(chunked_probe, unchunked_probe, rtol=0, atol=0)


@pytest.mark.parametrize(
    "response,expected",
    [
        ("Step 1. \\boxed{\\frac{1 + \\sqrt{5}}{2}}", "\\frac{1 + \\sqrt{5}}{2}"),
        ("Sub-result \\boxed{12}, final answer \\boxed{42}.", "42"),
        ("<think>\nMaybe \\boxed{99}? Wait, 6*7=42.\n</think>\n\nTherefore \\boxed{42}.", "42"),
        ("<think>\nScratch \\boxed{42} still thinking without closing tag...", None),
        ("Truncated \\boxed{\\frac{1}{2", None),
        ("</think>\nFinal Answer: -3/4.", "-3/4"),
        ("Work...\n#### 204", "204"),
    ],
)
def test_extract_math_answer_handles_thinking_and_nested_boxed(response, expected):
    assert extract_math_answer(response) == expected


def test_extract_boxed_answer_handles_escaped_braces():
    assert extract_boxed_answer(r"Set is \boxed{\{1, 2, 3\}}.") == r"\{1, 2, 3\}"


@pytest.mark.parametrize(
    "pred,gold,equal",
    [
        ("33", "033", True),
        ("0.75", r"\frac{3}{4}", True),
        ("3/4", r"\dfrac{6}{8}", True),
        (r"-2\frac{3}{4}", "-2.75", True),
        (r"-2\frac{3}{4}", "-11/4", True),
        ("11111111100", r"11,\! 111,\! 111,\! 100", True),
        ("1234", "1, 234", False),
        (r"(3, \frac{\pi}{2})", r"\left( 3, \frac{\pi}{2} \right)", True),
        (r"2\sqrt3", r"2\sqrt{3}", True),
        ("x = 5", "5", True),
        ("Evelyn", r"\text{Evelyn}", True),
        ("45", r"45^\circ", True),
        ("42", "43", False),
    ],
)
def test_math_answers_equal_rational_and_latex_equivalence(pred, gold, equal):
    assert math_answers_equal(pred, gold) is equal


def test_math_task_batch_eval_metrics_and_factory(tmp_path, monkeypatch):
    train_rows = [
        {"question": f"Compute 6 * {i}", "answer": str(6 * i)} for i in range(1, 9)
    ]
    eval_rows = [
        {"problem": r"Find \frac{6}{8}", "answer": r"\frac{3}{4}"},
        {"problem": "AIME sample", "answer": "033"},
    ]
    train_bytes = "".join(json.dumps(r) + "\n" for r in train_rows).encode("utf-8")
    eval_bytes = "".join(json.dumps(r) + "\n" for r in eval_rows).encode("utf-8")
    train_path = tmp_path / "train.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    train_path.write_bytes(train_bytes)
    eval_path.write_bytes(eval_bytes)
    train_sha = hashlib.sha256(train_bytes).hexdigest()
    eval_sha = hashlib.sha256(eval_bytes).hexdigest()

    recorded_thinking = []

    def fake_from_pretrained(model, revision=None):
        def apply_chat_template(messages, **kwargs):
            recorded_thinking.append(kwargs["enable_thinking"])
            assert "\\boxed{}" in messages[0]["content"]
            return [10, 11, 12]

        return SimpleNamespace(apply_chat_template=apply_chat_template)

    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", fake_from_pretrained)

    cfg = TrainConfig(
        learner_backend="megatron",
        rollout_backend="vllm",
        task_id="math",
        task_options={"data_path": str(train_path), "sha256": train_sha, "enable_thinking": True},
        max_new_tokens=3072,
        max_model_len=4096,
        eval_every=10,
        eval_options={
            "data_path": str(eval_path),
            "sha256": eval_sha,
            "max_new_tokens": 3072,
            "enable_thinking": False,
        },
    )
    task = make_task(cfg)
    assert isinstance(task, MathTask)
    batch = task.batch(1, 4, 42)
    assert len(batch) == 4
    assert recorded_thinking == [True, True, True, True]

    recorded_thinking.clear()
    eval_prompts, limit = make_eval_suite(cfg, task)
    assert limit == 3072
    assert len(eval_prompts) == 2
    assert recorded_thinking == [False, False]

    prompts = [Prompt(0, (1,), r"\frac{3}{4}"), Prompt(1, (2,), "033")]
    trajs = [
        SimpleNamespace(group_id=0, text="<think>\n6/8 = 0.75\n</think>\n\\boxed{0.75}"),
        SimpleNamespace(group_id=1, text="<think>\n33 without closing think tag \\boxed{33}"),
    ]
    assert MathTask.rewards(prompts, trajs).tolist() == [1.0, 0.0]
    metrics = MathTask.metrics(trajs)
    assert metrics["thinking_closed_fraction"] == pytest.approx(0.5)
    assert metrics["final_answer_valid_fraction"] == pytest.approx(0.5)

    with pytest.raises(ValueError, match="SHA256"):
        load_math_rows(train_path, "0" * 64)


def test_prepare_math_dapo_cleaning_and_deduplication():
    wrapped = [
        {
            "role": "user",
            "content": (
                "Solve the following math problem step by step. The last line of your response "
                "should be of the form Answer: $Answer (without quotes) where $Answer is the "
                "answer to the problem.\n\n"
                "Find the number of positive divisors of $360$.\n\n"
                'Remember to put your answer on its own line after "Answer:".'
            ),
        }
    ]
    assert clean_dapo_question(wrapped) == "Find the number of positive divisors of $360$."

    raw_rows = [
        {"prompt": wrapped, "reward_model": {"ground_truth": "24"}},
        {"prompt": wrapped, "reward_model": {"ground_truth": "24"}},
        {"prompt": [{"role": "user", "content": "What is 7 + 8?"}], "reward_model": {"ground_truth": "15"}},
    ]
    parsed = [extract_dapo_row(r) for r in raw_rows]
    unique = deduplicate_rows([r for r in parsed if r is not None])
    assert len(unique) == 2
    assert unique[0]["question"] == "Find the number of positive divisors of $360$."
    assert unique[0]["answer"] == "24"
    payload, indices = subset_jsonl(unique, 2, seed=42)
    assert indices == [0, 1]
    assert len(payload.splitlines()) == 2


def test_compare_8b_longcot_prepare_and_visible_devices(tmp_path, monkeypatch):
    data_dir = tmp_path / "math_data"
    data_dir.mkdir()
    train_bytes = b'{"question": "1+1", "answer": "2"}\n'
    eval_bytes = b'{"question": "2+2", "answer": "4"}\n'
    (data_dir / "train.jsonl").write_bytes(train_bytes)
    (data_dir / "eval.jsonl").write_bytes(eval_bytes)
    manifest = {
        "schema": 1,
        "splits": {
            "train": {
                "data_path": "train.jsonl",
                "sha256": hashlib.sha256(train_bytes).hexdigest(),
                "count": 1,
            },
            "math500": {
                "data_path": "eval.jsonl",
                "sha256": hashlib.sha256(eval_bytes).hexdigest(),
                "count": 1,
            },
            "test": {
                "data_path": "eval.jsonl",
                "sha256": hashlib.sha256(eval_bytes).hexdigest(),
                "count": 1,
            },
        },
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    suite_dir = tmp_path / "suite"
    args = argparse.Namespace(
        suite=str(suite_dir),
        env_root="/opt/qorerl/envs",
        hf_home="/workspace/hf_cache",
        data_dir=str(data_dir),
        task_id="math",
        eval_split="math500",
        enable_thinking=True,
        worker_placement="separate",
        rollout_workers=1,
        gpu_memory_utilization=0.80,
        recompute_granularity="full",
        loss_chunk_tokens=512,
        seed=42,
        steps=60,
        prompts_per_step=8,
        group_size=8,
        max_new_tokens=6144,
        max_model_len=7168,
        learning_rate=1e-6,
        loss_reduction="token_mean",
        clip_epsilon=0.2,
        clip_epsilon_high=0.28,
        overlong_buffer_tokens=1024,
        overlong_penalty=0.5,
        rpc_timeout=3600.0,
        keep_pt_blobs=False,
        eval_every=20,
        calibration_every=10,
        first_calibration_step=1,
        scope="mlp_full_36",
        alpha_candidates="0.25,0.5",
        allow_all_fitted=False,
        min_select_group_improve_fraction=0.6,
        min_factor_log2_drift=0.25,
        two_stage_refine_top_layers=2,
        drift_trigger_kl_ratio=1.15,
        drift_trigger_metric_ratio=1.25,
        compare_local=False,
        frozen_probe_rows=64,
        hadamard_block_size=128,
        position_sampling="strided",
        max_rows=1024,
        max_rows_per_group=128,
        max_seq_len=0,
        max_singleton_layers=5,
    )
    longcot_runner.prepare(args)

    suite_manifest = json.loads((suite_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    assert suite_manifest["arms"] == ["bf16", "direct_nvfp4", "nvfp4_hadamard", "nvfp4_selective_sq"]
    assert suite_manifest["worker_placement"] == "separate"
    assert suite_manifest["rollout_workers"] == 1
    assert suite_manifest["position_sampling"] == "strided"
    assert suite_manifest["loss_reduction"] == "token_mean"
    assert suite_manifest["clip_epsilon_high"] == 0.28
    assert suite_manifest["overlong_buffer_tokens"] == 1024
    assert suite_manifest["overlong_penalty"] == 0.5

    sq_cfg = TrainConfig.load(suite_dir / "nvfp4_selective_sq.json")
    assert sq_cfg.worker_placement == "separate"
    assert sq_cfg.collocate_offload is False
    assert sq_cfg.rollout_workers == 1
    assert sq_cfg.recompute_granularity == "full"
    assert sq_cfg.loss_chunk_tokens == 512
    assert sq_cfg.loss_reduction == "token_mean"
    assert sq_cfg.clip_epsilon_high == 0.28
    assert sq_cfg.overlong_buffer_tokens == 1024
    assert sq_cfg.overlong_penalty == 0.5
    assert sq_cfg.max_new_tokens == 6144
    assert sq_cfg.max_model_len == 7168
    assert sq_cfg.task_options["enable_thinking"] is True
    assert sq_cfg.active_calibration.position_sampling == "strided"
    assert sq_cfg.active_calibration.max_rows_per_group == 128
    assert sq_cfg.active_calibration.max_seq_len is None
    assert (
        sq_cfg.rollout_runtime_env["env_vars"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    )
    assert (
        sq_cfg.learner_runtime_env["env_vars"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    )

    collocate_suite = tmp_path / "suite_collocate"
    collocate_args = argparse.Namespace(**{
        **vars(args),
        "suite": str(collocate_suite),
        "worker_placement": "collocate",
        "gpu_memory_utilization": None,
    })
    longcot_runner.prepare(collocate_args)
    col_manifest = json.loads((collocate_suite / "suite_manifest.json").read_text(encoding="utf-8"))
    assert col_manifest["worker_placement"] == "collocate"
    assert col_manifest["collocate_offload"] is True
    assert col_manifest["gpu_memory_utilization"] == 0.75
    col_cfg = TrainConfig.load(collocate_suite / "nvfp4_selective_sq.json")
    assert col_cfg.collocate_offload is True
    assert col_cfg.gpu_memory_utilization == 0.75
    assert "PYTORCH_CUDA_ALLOC_CONF" not in col_cfg.rollout_runtime_env["env_vars"]
    assert (
        col_cfg.learner_runtime_env["env_vars"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
    )
    assert longcot_runner._resolve_visible_devices(col_manifest) == ["0"]

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert longcot_runner._resolve_visible_devices(suite_manifest) == ["0", "1"]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(RuntimeError, match="requires 2 visible GPUs"):
        longcot_runner._resolve_visible_devices(suite_manifest)


def test_dapo_token_mean_clip_higher_microbatch_parity_and_zero_adv_skip():
    base_cfg = TrainConfig(
        learner_backend="torch_test",
        rollout_backend="torch_test",
        recipe_id="fp32-test-v1",
        model="cpu-copy",
        group_size=2,
        prompts_per_step=2,
        micro_batch_size=4,
        max_new_tokens=20,
        max_model_len=32,
        learning_rate=1e-3,
        clip_epsilon=0.2,
        clip_epsilon_high=0.28,
        loss_reduction="token_mean",
    )
    learner_full = _CPULearner(base_cfg)
    learner_mb1 = _CPULearner(replace(base_cfg, micro_batch_size=1))

    pv = learner_full.policy_version
    # Group 0: unequal lengths (3 tokens vs 15 tokens) with active advantages (+1, -1)
    # Group 1: both wrong (0, 0) -> zero advantage, should skip backward under micro_batch_size=1!
    lengths = [3, 15, 8, 12]
    trajs = []
    for idx, resp_len in enumerate(lengths):
        gid = idx // 2
        sid = idx % 2
        resp = tuple((4 + (idx + k) % 10) for k in range(resp_len))
        trajs.append(
            Trajectory(
                group_id=gid,
                sample_id=sid,
                prompt_ids=(1, 5, 3),
                response_ids=resp,
                behavior_log_probs=tuple(-2.3 for _ in range(resp_len)),
                text="x",
                finish_reason="stop",
                policy_version=pv,
            )
        )
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    advantages = compute_group_advantages(rewards, group_size=2)
    assert advantages[2].item() == 0.0 and advantages[3].item() == 0.0
    batch = TrainingBatch(trajs, rewards, advantages, pv)

    grad_enabled_flags = []
    orig_logits = learner_mb1.logits

    def tracked_logits(input_ids):
        grad_enabled_flags.append(torch.is_grad_enabled())
        return orig_logits(input_ids)

    learner_mb1.logits = tracked_logits

    metrics_full = learner_full.update(batch)
    metrics_mb1 = learner_mb1.update(batch)

    # Micro-batches 0 and 1 had active advantages (grad enabled); 2 and 3 had 0 advantage (no_grad)!
    assert grad_enabled_flags == [True, True, False, False]
    assert metrics_mb1["loss"] == pytest.approx(metrics_full["loss"], rel=1e-5, abs=1e-6)
    assert metrics_mb1["gradient_norm"] == pytest.approx(metrics_full["gradient_norm"], rel=1e-5, abs=1e-6)
    assert metrics_mb1["pre_update_abs_log_ratio_mean"] == pytest.approx(
        metrics_full["pre_update_abs_log_ratio_mean"], rel=1e-5, abs=1e-6
    )
    for (n1, p1), (n2, p2) in zip(
        learner_full.model.named_parameters(), learner_mb1.model.named_parameters(), strict=True
    ):
        assert n1 == n2
        torch.testing.assert_close(p1, p2, rtol=1e-5, atol=1e-6)


def test_overlong_reward_shaping_and_config_validation():
    raw = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)
    trajs = [
        SimpleNamespace(response_ids=(1,) * 5120),  # at threshold (6144 - 1024): 0 penalty
        SimpleNamespace(response_ids=(1,) * 5632),  # midpoint (512 / 1024): -0.25 penalty
        SimpleNamespace(response_ids=(1,) * 6144),  # ceiling: -0.5 penalty -> 1.0 - 0.5 = 0.5
        SimpleNamespace(response_ids=(1,) * 6144),  # ceiling wrong: 0.0 - 0.5 = -0.5
    ]
    shaped, pens = apply_overlong_reward_shaping(
        raw, trajs, max_new_tokens=6144, buffer_tokens=1024, penalty=0.5
    )
    torch.testing.assert_close(pens, torch.tensor([0.0, 0.25, 0.5, 0.5]))
    torch.testing.assert_close(shaped, torch.tensor([1.0, -0.25, 0.5, -0.5]))

    with pytest.raises(ValueError, match="overlong_buffer_tokens"):
        TrainConfig(max_new_tokens=64, max_model_len=512, overlong_buffer_tokens=65)
    with pytest.raises(ValueError, match="overlong_penalty"):
        TrainConfig(max_new_tokens=64, max_model_len=512, overlong_buffer_tokens=0, overlong_penalty=0.5)
    with pytest.raises(ValueError, match="loss_reduction"):
        TrainConfig(loss_reduction="sum")
    with pytest.raises(ValueError, match="clip_epsilon_high"):
        TrainConfig(clip_epsilon_high=-0.1)


def test_forward_plan_chunking_with_prefix_cache_and_unchanged_policy_advance(monkeypatch):
    import qorerl.engines.calibration_replay as replay_mod

    cfg = TrainConfig(
        learner_backend="torch_test",
        rollout_backend="torch_test",
        recipe_id="fp32-test-v1",
        model="cpu-copy",
    )
    learner = _CPULearner(cfg)
    rollout = _CPURollout(cfg)
    p0 = PolicyVersion(0, cfg.policy_recipe_id)
    p1 = PolicyVersion(1, cfg.policy_recipe_id)
    p2 = PolicyVersion(2, cfg.policy_recipe_id)
    with pytest.raises(ValueError, match="without matching acknowledged weights"):
        rollout.acknowledge_unchanged_policy(p0, p1)
    assert rollout.install_weights(learner.export_weights()) == p0
    assert rollout.acknowledge_unchanged_policy(p0, p1) == p1
    with pytest.raises(ValueError, match="identical recipe_id"):
        validate_unchanged_policy_advance(p1, p1, PolicyVersion(2, "other-recipe"))
    with pytest.raises(ValueError, match=r"\+1 weight_version"):
        validate_unchanged_policy_advance(p1, p1, PolicyVersion(3, cfg.policy_recipe_id))
    assert rollout.acknowledge_unchanged_policy(p1, p2) == p2

    # Verify _forward_plan multi-chunk execution matches unchunked on CalibrationReplay
    trajs = [
        SimpleNamespace(
            group_id=gid,
            prompt_ids=(1, 2, 3),
            response_ids=tuple(4 + (gid + k) % 10 for k in range(30)),
            finish_reason="stop",
            text="</think>",
        )
        for gid in range(8)
    ]

    class DummyInst:
        def __init__(self):
            self.state = SimpleNamespace(observation_targets=(), targets={})
            self.reference_mode = False
            self.calibrator = None
            self.observer = None
            self.calls = {}

    cal_cfg = CalibrationConfig(
        evaluation_scope="model_logits",
        sampling_strategy="balanced",
        position_sampling="strided",
        candidate_strategy="selective",
        max_rows=64,
        max_rows_per_group=8,
    )
    dummy_learner = SimpleNamespace(
        cfg=SimpleNamespace(is_cpu_test=True, calibration=cal_cfg),
        model=learner.model,
        pad_id=0,
        device="cpu",
        recipe_installation=DummyInst(),
        recipe_state=SimpleNamespace(observation_targets=(), targets={}),
        logits=learner.logits,
    )
    replay = CalibrationReplay(dummy_learner, trajs, 64)
    _, sel_ref, hold_ref = replay.run_selective(record_prefix_layers=(1,))
    monkeypatch.setattr(replay_mod, "_REPLAY_MAX_BATCH_TOKENS", 32)
    replay.clear_prefix_cache()
    _, sel_chunk, hold_chunk = replay.run_selective(record_prefix_layers=(1,))
    torch.testing.assert_close(sel_chunk, sel_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(hold_chunk, hold_ref, rtol=1e-5, atol=1e-6)


def test_validate_run_streams_large_trajectories_beyond_16_mib(tmp_path):
    from tests.test_validation import complete_fixture

    complete_fixture(tmp_path)
    # Write a >17 MiB trajectories.jsonl (2 steps, large padding text/token lists)
    big_tokens = [3] * 120_000
    big_logps = [-0.01] * 120_000
    big_text = "x" * (8 * 1024 * 1024)
    with (tmp_path / "trajectories.jsonl").open("w", encoding="utf-8") as handle:
        for step in (1, 2):
            row = {
                "step": step,
                "trajectories": [
                    {
                        "policy_version": {"weight_version": step - 1, "recipe_id": "bf16-baseline-v1"},
                        "response_ids": big_tokens,
                        "behavior_log_probs": big_logps,
                        "text": big_text,
                    }
                ],
            }
            handle.write(json.dumps(row) + "\n")
    assert (tmp_path / "trajectories.jsonl").stat().st_size > 16 * 1024 * 1024
    result = validate_run(tmp_path, max_logprob_gap=0.01, check_checkpoints=True)
    assert result["result"] == "passed", result


def test_update_enables_model_train_mode_for_recompute_and_restores_eval():
    cfg_recomp = TrainConfig(
        learner_backend="torch_test",
        rollout_backend="torch_test",
        recipe_id="fp32-test-v1",
        model="cpu-copy",
        group_size=2,
        prompts_per_step=2,
        micro_batch_size=1,
        max_new_tokens=8,
        max_model_len=16,
        recompute_granularity="full",
    )
    learner = _CPULearner(cfg_recomp)
    assert learner.model.training is False

    pv = learner.policy_version
    trajs = [
        Trajectory(
            group_id=idx // 2,
            sample_id=idx % 2,
            prompt_ids=(1, 2),
            response_ids=(4, 5, 6),
            behavior_log_probs=(-2.0, -2.0, -2.0),
            text="x",
            finish_reason="stop",
            policy_version=pv,
        )
        for idx in range(4)
    ]
    # Group 0 active (+1, -1); Group 1 zero-advantage (0, 0)
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    advantages = compute_group_advantages(rewards, group_size=2)
    batch = TrainingBatch(trajs, rewards, advantages, pv)

    seen_training_modes = []
    orig_logits = learner.logits

    def spy_logits(input_ids):
        seen_training_modes.append((learner.model.training, torch.is_grad_enabled()))
        return orig_logits(input_ids)

    learner.logits = spy_logits
    learner.update(batch)
    # Active micro-batches run in train() mode with grad; zero-adv micro-batches stay in eval() + no_grad
    assert seen_training_modes == [(True, True), (True, True), (False, False), (False, False)]
    assert learner.model.training is False

    # Even if forward raises, model.eval() is restored via finally
    def boom_logits(_input_ids):
        assert learner.model.training is True
        raise RuntimeError("synthetic forward failure")

    learner.logits = boom_logits
    batch2 = TrainingBatch(
        [replace(t, policy_version=learner.policy_version) for t in trajs],
        rewards,
        advantages,
        learner.policy_version,
    )
    with pytest.raises(RuntimeError, match="synthetic forward failure"):
        learner.update(batch2)
    assert learner.model.training is False


def test_prepare_math_overlong_prompt_filter_and_calibration_coverage_loader(tmp_path):
    from qorerl.observability.calibration import load_calibration

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return list(range(len(messages[0]["content"].split())))

    tok = FakeTokenizer()
    rows = [
        {"question": "short problem", "answer": "1"},
        {"question": " ".join(["very"] * 40), "answer": "2"},
        {"question": "medium one here", "answer": "3"},
    ]
    kept, dropped, max_kept = filter_overlong_prompts(rows, tok, max_prompt_tokens=25)
    assert len(kept) == 2
    assert dropped == 1
    assert max_kept <= 25
    assert max_prompt_token_length(rows, tok) > 40

    run_dir = tmp_path / "cal_run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(
        json.dumps(
            TrainConfig(
                learner_backend="megatron",
                rollout_backend="vllm",
                recipe_id="smoothquant-mlp-v1",
            ).to_dict()
        ),
        encoding="utf-8",
    )
    event = {
        "event": "evaluated",
        "evaluation_id": "ev1",
        "step": 1,
        "optimizer_steps": 1,
        "policy": {"weight_version": 1, "recipe_id": "smoothquant-mlp-v1"},
        "sample_policy": {"weight_version": 0, "recipe_id": "smoothquant-mlp-v1"},
        "evaluation_seconds": 1.2,
        "evidence": [],
        "comparison": {
            "scope": "model_logits",
            "reference": "full_model_bf16",
            "activation_source": "full_model_bf16",
            "status": "no_gain",
            "reason": "no_changed_factors",
            "targets": [],
            "fit_rows": 512,
            "heldout_rows": 256,
            "reference_execution": "bf16",
            "current_relative_l2": 0.05,
            "candidate_relative_l2": None,
            "relative_improvement": None,
            "coverage": {
                "sampling_strategy": "balanced",
                "position_sampling": "strided",
                "position_span_max": 5840,
                "split_granularity": "prompt_group",
                "prompt_groups": 8,
                "fit_prompt_rows": 4,
                "fit_response_rows": 508,
                "select_prompt_rows": 2,
                "select_response_rows": 254,
                "select_rows": 256,
                "heldout_prompt_rows": 2,
                "heldout_response_rows": 254,
            },
        },
    }
    (run_dir / "calibration.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
    warnings = []
    loaded = load_calibration([run_dir], warnings, tail=False)
    assert not warnings
    cov = loaded["evaluations"][0]["comparison"]["coverage"]
    assert cov["position_sampling"] == "strided"
    assert cov["position_span_max"] == 5840


def test_vllm_sleep_wake_lifecycle_and_carrier_cleanup(monkeypatch):
    import sys

    from qorerl.engines.vllm import VLLMRollout, WeightLoaderExtension

    with pytest.raises(ValueError, match="worker_placement='collocate'"):
        TrainConfig(worker_placement="separate", collocate_offload=True)

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(RuntimeError, match="expandable_segments"):
        VLLMRollout(
            TrainConfig(
                recipe_id="bf16-baseline-v1",
                worker_placement="collocate",
                collocate_offload=True,
            )
        )
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)

    events = []

    class DummyLLM:
        def __init__(self, **kw):
            events.append(("init", kw))

        def sleep(self, *, level):
            events.append(("sleep", level))

        def wake_up(self, *, tags=None):
            events.append(("wake_up", tags))

        def collective_rpc(self, method, args=(), timeout=None):
            events.append(("rpc", method))
            if method == "qorerl_load_weights":
                return [1]
            return [True]

    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=DummyLLM))
    cfg = TrainConfig(
        recipe_id="mlp-v1",
        recipe_options={"precision": "nvfp4"},
        worker_placement="collocate",
        collocate_offload=True,
    )
    assert cfg.gpu_memory_utilization == 0.75
    rollout = VLLMRollout(cfg)
    assert events[0][1]["enable_sleep_mode"] is True

    # Acknowledge initial policy p0
    p0 = PolicyVersion(0, cfg.policy_recipe_id)
    p1 = PolicyVersion(1, cfg.policy_recipe_id)
    p2 = PolicyVersion(2, cfg.policy_recipe_id)
    from qorerl.training.contracts import WeightSnapshot

    snap0 = WeightSnapshot(p0, cfg.model, {"w": torch.ones(2, 2, dtype=torch.bfloat16)})
    assert rollout.install_weights(snap0) == p0

    # Level-1 sleep -> unchanged policy advance -> wake_up(all) + qorerl_refresh_weights
    rollout.sleep(level=1)
    assert rollout.policy_version is None
    with pytest.raises(ValueError, match="exact requested policy first"):
        rollout.generate([], p0, 42)
    assert rollout.acknowledge_unchanged_policy(p0, p1) == p1

    # Level-2 sleep -> install_weights wakes tags=["weights"] -> loads -> wakes tags=["kv_cache"]
    rollout.sleep(level=2)
    with pytest.raises(RuntimeError, match="level-2 sleep"):
        rollout.acknowledge_unchanged_policy(p1, p2)
    snap2 = WeightSnapshot(p2, cfg.model, {"w": torch.ones(2, 2, dtype=torch.bfloat16)})
    assert rollout.install_weights(snap2) == p2

    assert [e[0] for e in events if e[0] in ("sleep", "wake_up", "rpc")] == [
        "rpc",  # initial qorerl_load_weights
        "rpc",  # qorerl_prepare_sleep (lvl 1)
        "sleep",
        "wake_up",  # wake all after lvl 1
        "rpc",  # qorerl_refresh_weights
        "rpc",  # qorerl_prepare_sleep (lvl 2)
        "sleep",
        "wake_up",  # wake tags=["weights"]
        "rpc",  # qorerl_load_weights
        "wake_up",  # wake tags=["kv_cache"]
    ]
    assert events[-3][1] == ["weights"]
    assert events[-1][1] == ["kv_cache"]

    # Verify WeightLoaderExtension.qorerl_prepare_sleep clears packed carriers & device caches
    cleared = {"caches": False}

    class DummyInst:
        def __init__(self):
            self._ready = True
            self.methods = [SimpleNamespace(carrier=object())]

        def clear_caches(self):
            self._ready = False
            self.methods[0].carrier = None
            cleared["caches"] = True

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ext = WeightLoaderExtension()
    ext.qorerl_recipe_installation = DummyInst()
    assert ext.qorerl_prepare_sleep() is True
    assert cleared["caches"] is True
    assert ext.qorerl_recipe_installation.methods[0].carrier is None


def test_learner_sleep_guards_reject_ops_while_sleeping():
    cfg = TrainConfig(
        learner_backend="torch_test",
        rollout_backend="torch_test",
        recipe_id="fp32-test-v1",
        model="cpu-copy",
        steps=2,
        prompts_per_step=4,
        group_size=4,
        max_new_tokens=2,
        max_model_len=16,
        micro_batch_size=2,
        worker_placement="collocate",
        collocate_offload=True,
    )
    learner = _CPULearner(cfg)
    pv = learner.policy_version
    learner.sleep()
    with pytest.raises(RuntimeError, match="sleeping on CPU"):
        learner.export_weights()
    with pytest.raises(RuntimeError, match="sleeping on CPU"):
        learner.update(
            TrainingBatch(
                [Trajectory(0, 0, (1, 2), (4, 5), (-1.0, -1.0), "x", "stop", pv)],
                torch.tensor([1.0]),
                torch.tensor([0.0]),
                pv,
            )
        )
    learner.wake_up()
    assert learner.export_weights().policy_version == pv


def test_balanced_strided_sampling_distributes_quota_across_group_branches():
    """Balanced strided sampling shares a group's quota evenly across multiple branches."""
    prompt = tuple(range(10, 40))

    # Case A: 4 completed + 4 truncated branches -> all 4 completed branches share 64 rows (16 each).
    mixed_group = []
    for k in range(4):
        mixed_group.append(
            SimpleNamespace(
                group_id=0,
                prompt_ids=prompt,
                response_ids=tuple(range(1000 + k * 2000, 1000 + k * 2000 + 800)),
                finish_reason="length",
                text="<think>long truncated",
            )
        )
        mixed_group.append(
            SimpleNamespace(
                group_id=0,
                prompt_ids=prompt,
                response_ids=tuple(range(20_000 + k * 2000, 20_000 + k * 2000 + 600)),
                finish_reason="stop",
                text="<think>done</think>\\boxed{1}",
            )
        )
    entries_a = list(
        calibration_entries(
            mixed_group,
            64,
            strategy="balanced",
            position_sampling="strided",
            max_rows_per_group=64,
        )
    )
    assert len(entries_a) == 4
    assert [len(pos) for _, _, pos, _, _ in entries_a] == [16, 16, 16, 16]
    # All 4 sampled entries come from the completed branches (token ids >= 20_000).
    assert all(tokens[30] >= 20_000 for tokens, _, _, _, _ in entries_a)

    # Case B: 0 completed + 4 truncated branches -> all 4 branches share 64 rows (16 each).
    trunc_only = [
        SimpleNamespace(
            group_id=0,
            prompt_ids=prompt,
            response_ids=tuple(range(1000 + k * 2000, 1000 + k * 2000 + 800)),
            finish_reason="length",
            text="<think>truncated",
        )
        for k in range(4)
    ]
    entries_b = list(
        calibration_entries(
            trunc_only,
            64,
            strategy="balanced",
            position_sampling="strided",
            max_rows_per_group=64,
        )
    )
    assert len(entries_b) == 4
    assert [len(pos) for _, _, pos, _, _ in entries_b] == [16, 16, 16, 16]
    assert len({tokens[30] for tokens, _, _, _, _ in entries_b}) == 4


def test_recipe2_bf16_fc1_shield_suite_and_diagnostic_arms(tmp_path):
    """Verify Recipe #2 benchmark arms in compare_8b_longcot_nvfp4 and Phase 1/3 diagnostic arms."""
    import importlib.util
    from pathlib import Path

    def _load_script(rel_path: str, mod_name: str):
        path = Path(__file__).resolve().parents[1] / rel_path
        spec = importlib.util.spec_from_file_location(mod_name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    runner = _load_script("scripts/b200/compare_8b_longcot_nvfp4.py", "compare_r2_mod")
    diag_mod = _load_script("scripts/b200/diagnose_nvfp4_checkpoint.py", "diag_r2_mod")

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_file = data_dir / "train.jsonl"
    test_file = data_dir / "test.jsonl"
    train_line = json.dumps({"question": "1+1?", "answer": "2"}) + "\n"
    test_line = json.dumps({"question": "2+2?", "answer": "4"}) + "\n"
    train_file.write_text(train_line, encoding="utf-8")
    test_file.write_text(test_line, encoding="utf-8")
    import hashlib

    train_digest = hashlib.sha256(train_line.encode("utf-8")).hexdigest()
    test_digest = hashlib.sha256(test_line.encode("utf-8")).hexdigest()
    (data_dir / "manifest.json").write_text(
        json.dumps(
            {
                "splits": {
                    "train": {"data_path": "train.jsonl", "sha256": train_digest},
                    "test": {"data_path": "test.jsonl", "sha256": test_digest},
                }
            }
        ),
        encoding="utf-8",
    )

    suite_dir = tmp_path / "suite_r2"
    parser = runner.argparse.ArgumentParser()
    # Invoke via main CLI parser to exercise real flag parsing
    prep_args = argparse.Namespace(
        suite=str(suite_dir),
        env_root="/opt/qorerl/envs",
        hf_home="",
        data_dir=str(data_dir),
        task_id="math",
        eval_split="test",
        enable_thinking=True,
        worker_placement="separate",
        collocate_offload=None,
        rollout_workers=1,
        gpu_memory_utilization=None,
        recompute_granularity="full",
        loss_chunk_tokens=512,
        seed=42,
        steps=20,
        prompts_per_step=8,
        group_size=8,
        max_new_tokens=6144,
        max_model_len=7168,
        learning_rate=1e-6,
        loss_reduction="token_mean",
        clip_epsilon=0.2,
        clip_epsilon_high=0.28,
        overlong_buffer_tokens=1024,
        overlong_penalty=0.5,
        rpc_timeout=3600.0,
        keep_pt_blobs=False,
        eval_every=20,
        calibration_every=10,
        first_calibration_step=1,
        scope="mlp_full_36",
        factor_mode="both",
        candidate_projections="",
        alpha_candidates="0.25,0.5",
        allow_all_fitted=False,
        allow_fc1_fitted=None,
        activation_quantile=0.95,
        outlier_threshold=4.0,
        sparse_channel_ratio=4.0,
        min_channel_occupancy=0.5,
        quant_block_size=16,
        min_select_group_improve_fraction=0.6,
        min_factor_log2_drift=0.25,
        two_stage_refine_top_layers=4,
        drift_trigger_kl_ratio=1.15,
        drift_trigger_metric_ratio=1.25,
        compare_local=False,
        frozen_probe_rows=64,
        hadamard_block_size=128,
        position_sampling="strided",
        max_rows=1024,
        max_rows_per_group=128,
        max_seq_len=0,
        max_singleton_layers=12,
        arms="bf16,direct_nvfp4,nvfp4_bf16_shield,nvfp4_bf16_shield_sq",
        bf16_fc1_layers="",
        disable_stochastic_rounding=False,
    )
    del parser
    runner.prepare(prep_args)

    manifest = json.loads((suite_dir / "suite_manifest.json").read_text(encoding="utf-8"))
    assert manifest["arms"] == [
        "bf16",
        "direct_nvfp4",
        "nvfp4_bf16_shield",
        "nvfp4_bf16_shield_sq",
    ]
    assert manifest["bf16_fc1_layers"] == [1, 2, 3, 4, 5, 6, 7, 35]

    shield_cfg = TrainConfig.load(suite_dir / "nvfp4_bf16_shield.json")
    assert shield_cfg.recipe.name == "nvfp4-mlp-v1"
    assert shield_cfg.recipe.bf16_fc1_layers == (1, 2, 3, 4, 5, 6, 7, 35)
    assert shield_cfg.recipe.uses_backward_stochastic_rounding is True

    shield_sq_cfg = TrainConfig.load(suite_dir / "nvfp4_bf16_shield_sq.json")
    assert shield_sq_cfg.recipe.name == "nvfp4-smoothquant-mlp-v1"
    assert shield_sq_cfg.recipe.bf16_fc1_layers == (1, 2, 3, 4, 5, 6, 7, 35)
    assert shield_sq_cfg.active_calibration.candidate_projections == ("gate_up_proj",)
    assert shield_sq_cfg.active_calibration.include_fc1_fitted is True
    assert shield_sq_cfg.active_calibration.include_all_fitted is False

    # Diagnostic CPU dry-run exercises automatic Recipe #2 discovery (L0 & L1 have 65536x/2048x gains)
    diag_args = diag_mod.build_parser().parse_args(
        ["--backend", "torch_test", "--prompt-groups", "4", "--group-size", "2", "--max-rows", "32"]
    )
    report = diag_mod.run_diagnostic(diag_args)
    p1 = report["phase1_precision_interventions"]
    p2 = report["phase2_anatomy_and_smoothquant"]
    p3 = report["phase3_backward_and_update_fidelity"]
    assert p1["bf16_fc1_shield_layers"] == [0, 1]
    assert p2["recipe2_bf16_fc1_discovery"]["selected_layers"] == [0, 1]
    # 3 layers x 2 projections = 6 total MLP projections; shielding 2 fc1 leaves 4 low-precision targets!
    r2_arm = p1["arms"]["recipe2_bf16_fc1_shield_nvfp4"]
    assert r2_arm["low_precision_target_count"] == 4
    assert r2_arm["bf16_bypass_target_count"] == 2
    assert p1["k_recipe2_bf16_fc1_shield"] < p1["k12_full_mlp"]
    assert p3["nvfp4_bf16_shield_vs_bf16"]["bf16_fc1_layers"] == [0, 1]
    assert p3["nvfp4_bf16_shield_vs_bf16"]["canonical_grad"]["finite"] is True
