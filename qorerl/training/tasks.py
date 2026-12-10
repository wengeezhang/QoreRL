"""Verifiable tasks with deterministic prompts and task-specific answer scoring."""

import random

import torch

from qorerl.training.contracts import Prompt


def exact_match_rewards(prompts, ordered_trajectories):
    """Score validated trajectories in their supplied order for the built-in tasks."""
    answers = {prompt.group_id: prompt.answer for prompt in prompts}
    return torch.tensor(
        [float(item.text.strip() == answers[item.group_id]) for item in ordered_trajectories],
        dtype=torch.float32,
    )


class CopyTask:
    """CPU fixture vocabulary: PAD=0, BOS=1, EOS=2, SEP=3, digits=4..13."""

    rewards = staticmethod(exact_match_rewards)

    def batch(self, step, count, seed):
        rng = random.Random(seed + step)
        return [
            Prompt(step * count + i, (1, (digit := rng.randrange(10)) + 4, 3), str(digit))
            for i in range(count)
        ]


class ArithmeticTask:
    rewards = staticmethod(exact_match_rewards)

    def __init__(self, cfg):
        from transformers import AutoTokenizer

        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.model_revision)

    def batch(self, step, count, seed):
        rng = random.Random(seed + step)
        result = []
        for i in range(count):
            a, b = rng.randrange(100), rng.randrange(100)
            text = f"Calculate {a} + {b}. Reply with only the integer answer, no explanation."
            tokens = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            if len(tokens) + self.cfg.max_new_tokens > self.cfg.max_model_len:
                raise ValueError("Prompt plus response budget exceeds model context")
            result.append(Prompt(step * count + i, tuple(tokens), str(a + b)))
        return result


def make_task(cfg):
    if cfg.is_cpu_test:
        return CopyTask()
    if cfg.task_id == "gsm8k":
        from qorerl.training.gsm8k import GSM8KTask

        return GSM8KTask(cfg)
    if cfg.task_id == "math":
        from qorerl.training.math_task import MathTask

        return MathTask(cfg)
    return ArithmeticTask(cfg)


def make_eval_suite(cfg, task):
    if cfg.eval_every <= 0:
        return None
    limit = cfg.eval_options.get("max_new_tokens", cfg.max_new_tokens)
    if not cfg.is_cpu_test and cfg.task_id == "gsm8k":
        prompts = task.eval_prompts(
            cfg.eval_options["data_path"],
            cfg.eval_options["sha256"],
            max_new_tokens=limit,
        )
        return prompts, limit
    if not cfg.is_cpu_test and cfg.task_id == "math":
        prompts = task.eval_prompts(
            cfg.eval_options["data_path"],
            cfg.eval_options["sha256"],
            max_new_tokens=limit,
            enable_thinking=cfg.eval_options.get("enable_thinking"),
        )
        return prompts, limit
    count = cfg.eval_options.get("count", 16)
    seed = cfg.eval_options.get("seed", cfg.seed + 999983)
    prompts = [
        Prompt(index, item.token_ids, item.answer)
        for index, item in enumerate(task.batch(0, count, seed))
    ]
    return prompts, limit
