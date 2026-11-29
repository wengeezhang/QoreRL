"""GSM8K data identity, split selection, prompt isolation and numeric rewards."""

import hashlib
import json
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace

import pytest

from qorerl.training.config import TrainConfig
from qorerl.training.contracts import Prompt
from qorerl.training.gsm8k import GSM8KTask, final_answer, load_rows
from scripts.b200.prepare_gsm8k import subset


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Compute 20 * 60.\n#### 1,200", Decimal("1200")),
        ("Different reasoning\n#### +1200.00", Decimal("1200")),
        ("#### -0.5", Decimal("-0.5")),
        ("The answer is 1200", None),
        ("#### 1,20", None),
        ("#### 1 or 1200", None),
        ("#### 1\n#### 1200", None),
        ("#### NaN", None),
        ("#### 1e309", None),
    ],
)
def test_final_numeric_answer(text, expected):
    assert final_answer(text) == expected


def test_reward_uses_final_answer_not_reasoning_string():
    prompts = [Prompt(8, (1,), "1200")]
    rows = [SimpleNamespace(group_id=8, text=t) for t in ("20 * 60 = 1200\n#### 1,200", "#### 1201", "1200")]
    assert GSM8KTask.rewards(prompts, rows).tolist() == [1, 0, 0]
    assert GSM8KTask.metrics(rows)["final_answer_valid_fraction"] == pytest.approx(2 / 3)


def test_subset_is_repeatable_and_keeps_source_row_ids(tmp_path):
    source = "".join(
        json.dumps({"question": str(i), "answer": f"#### {i}"}) + "\n" for i in range(20)
    ).encode()
    data, ids = subset(source, 8, 42)
    assert (data, ids) == subset(source, 8, 42)
    assert len(set(ids)) == 8
    path = tmp_path / "train.jsonl"
    path.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    assert [row["source_row"] for row in load_rows(path, digest)] == ids
    path.write_bytes(data + b"\n")
    with pytest.raises(ValueError, match="SHA256"):
        load_rows(path, digest)


def test_prompts_hide_solutions_and_resume_batch_order_is_deterministic():
    task = GSM8KTask.__new__(GSM8KTask)
    task.cfg = SimpleNamespace(max_new_tokens=512, max_model_len=1024)
    task.rows = [{"question": f"Question {i}", "answer": f"SECRET reasoning\n#### {i}"} for i in range(8)]

    def template(messages, **kwargs):
        text = messages[0]["content"]
        assert "SECRET" not in text
        assert kwargs["return_dict"] is False and kwargs["enable_thinking"] is False
        return [int(text.split()[1]), 99]

    task.tokenizer = SimpleNamespace(apply_chat_template=template)
    first, second = task.batch(1, 4, 42), task.batch(2, 4, 42)
    assert len({p.token_ids for p in first + second}) == 8
    assert second == task.batch(2, 4, 42)
    task.cfg.max_model_len = 512
    with pytest.raises(ValueError, match="no silent truncation"):
        task.batch(1, 4, 42)


def test_config_pins_data_and_resolves_relative_path(tmp_path):
    cfg = TrainConfig(task_id="gsm8k", task_options={"data_path": "train.jsonl", "sha256": "a" * 64})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg.to_dict()))
    loaded = TrainConfig.load(path)
    assert loaded.task_options["data_path"] == str(tmp_path / "train.jsonl")
    with pytest.raises(ValueError, match="sha256"):
        replace(cfg, task_options={"data_path": "train.jsonl"})
    with pytest.raises(ValueError, match="task_options"):
        replace(cfg, task_id="arithmetic")
