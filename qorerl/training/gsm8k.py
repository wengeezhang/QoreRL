"""Local, hash-pinned GSM8K subsets; no downloads inside the training loop."""

import hashlib
import json
import random
import re
from decimal import Decimal
from pathlib import Path

import torch

from qorerl.training.contracts import Prompt

_NUMBER = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def final_answer(text):
    """Require one final #### marker; normalize numeric formatting exactly.

    Reasoning may contain other numbers. Do not guess the last number from an
    unfinished answer or accept a list of guesses after the final marker.
    """
    if not isinstance(text, str) or text.count("####") != 1:
        return None
    value = text.rsplit("####", 1)[1].strip()
    if not _NUMBER.fullmatch(value):
        return None
    return Decimal(value.replace(",", ""))


def load_rows(path, expected_sha256):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("GSM8K data SHA256 mismatch; refusing changed training data")
    rows = [json.loads(line) for line in payload.decode().splitlines() if line.strip()]
    if not rows or any(
        not isinstance(row, dict)
        or not isinstance(row.get("question"), str)
        or not row["question"].strip()
        or final_answer(row.get("answer")) is None
        for row in rows
    ):
        raise ValueError("GSM8K requires nonempty questions and valid #### numeric answers")
    return rows


class GSM8KTask:
    def __init__(self, cfg):
        from transformers import AutoTokenizer

        self.cfg = cfg
        self.rows = load_rows(cfg.task_options["data_path"], cfg.task_options["sha256"])
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.model_revision)

    def _format_prompt(self, group_id, row, max_new_tokens=None):
        limit = self.cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
        text = row["question"] + (
            "\nSolve the problem step by step. On the last line, write four hash marks (####), "
            "a space, and your final numeric answer. Do not write any words or placeholders "
            "on that line."
        )
        tokens = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if len(tokens) + limit > self.cfg.max_model_len:
            raise ValueError(
                "GSM8K prompt plus response budget exceeds model context; no silent truncation"
            )
        return Prompt(group_id, tuple(tokens), str(final_answer(row["answer"])))

    def batch(self, step, count, seed):
        if count > len(self.rows):
            raise ValueError("GSM8K subset must contain at least prompts_per_step rows")
        # Stable epoch permutations, rather than selecting easy/correct examples.
        start = (step - 1) * count
        result = []
        for offset in range(count):
            epoch, position = divmod(start + offset, len(self.rows))
            indices = list(range(len(self.rows)))
            random.Random(seed + epoch).shuffle(indices)
            row = self.rows[indices[position]]
            result.append(self._format_prompt(step * count + offset, row))
        return result

    def eval_prompts(self, data_path, expected_sha256, *, max_new_tokens=None):
        rows = load_rows(data_path, expected_sha256)
        return [
            self._format_prompt(index, row, max_new_tokens=max_new_tokens)
            for index, row in enumerate(rows)
        ]

    @staticmethod
    def rewards(prompts, ordered_trajectories):
        answers = {prompt.group_id: Decimal(prompt.answer) for prompt in prompts}
        return torch.tensor(
            [float(final_answer(t.text) == answers[t.group_id]) for t in ordered_trajectories],
            dtype=torch.float32,
        )

    @staticmethod
    def metrics(trajectories):
        return {
            "final_answer_valid_fraction": sum(final_answer(t.text) is not None for t in trajectories)
            / len(trajectories)
        }
