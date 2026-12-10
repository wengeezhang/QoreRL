"""Local, hash-pinned Long-CoT math datasets with \\boxed{} extraction and rational/LaTeX equivalence."""

import hashlib
import json
import random
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import torch

from qorerl.training.contracts import Prompt

_BOXED_CMD_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")
_ANSWER_LINE_RE = re.compile(r"(?:^|\n)\s*(?:final\s+answer|answer)\s*:\s*(.+?)\s*$", re.IGNORECASE)
_TEXT_WRAPPER_CMDS = ("\\text", "\\mathrm", "\\mathbf", "\\textbf", "\\mbox", "\\operatorname")
_LATEX_SPACE_RE = re.compile(r"\\[,;:!]|\\quad|\\qquad|\\ ")
_COMMA_NEG_SPACE_RE = re.compile(r",\s*\\!\s*")
_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_DECIMAL_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_SLASH_FRAC_RE = re.compile(r"^([+-]?\d+)\s*/\s*([+-]?\d+)$")
_LATEX_FRAC_RE = re.compile(r"^([+-])?\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}$")
_MIXED_FRAC_RE = re.compile(r"^([+-])?(\d+)\\frac\{(\d+)\}\{(\d+)\}$")
_SHORTHAND_FRAC_1_RE = re.compile(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])(?![0-9a-zA-Z])")
_SHORTHAND_FRAC_2_RE = re.compile(r"\\frac\s*\{([^{}]+)\}\s*([0-9a-zA-Z])(?![0-9a-zA-Z])")
_SHORTHAND_FRAC_3_RE = re.compile(r"\\frac\s*([0-9a-zA-Z])\s*\{([^{}]+)\}")
_SHORTHAND_SQRT_RE = re.compile(r"\\sqrt\s*([0-9a-zA-Z])(?![0-9a-zA-Z])")
_LEADING_VAR_ASSIGN_RE = re.compile(r"^[a-zA-Z]\s*=\s*")
_DEGREE_SUFFIX_RE = re.compile(r"(?:\^\{\\circ\}|\^\\circ|\\circ|°)\s*$")
_PERCENT_SUFFIX_RE = re.compile(r"(?:\\%|%)\s*$")


def _matching_brace(text: str, open_brace_index: int) -> int | None:
    """Return index of the matching '}' for text[open_brace_index] == '{', or None if unclosed."""
    depth = 0
    idx = open_brace_index
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch == "\\" and idx + 1 < n and text[idx + 1] in "{}":
            idx += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return idx
        idx += 1
    return None


def extract_boxed_answer(text: str) -> str | None:
    """Return the stripped content of the last complete \\boxed{...} or \\fbox{...} block."""
    if not isinstance(text, str):
        return None
    last_value = None
    pos = 0
    while True:
        match = _BOXED_CMD_RE.search(text, pos)
        if match is None:
            break
        open_idx = match.end() - 1
        close_idx = _matching_brace(text, open_idx)
        if close_idx is None:
            # Unclosed \boxed{ (e.g. truncated generation): advance past command head.
            pos = match.end()
            continue
        candidate = text[open_idx + 1 : close_idx].strip()
        if candidate:
            last_value = candidate
        pos = close_idx + 1
    return last_value


def _extract_from_segment(segment: str) -> str | None:
    boxed = extract_boxed_answer(segment)
    if boxed is not None:
        return boxed
    if segment.count("####") == 1:
        tail = segment.rsplit("####", 1)[1].strip()
        if tail and "\n" not in tail:
            return tail
    matches = list(_ANSWER_LINE_RE.finditer(segment.strip()))
    if matches:
        tail = matches[-1].group(1).strip().rstrip(".")
        if tail:
            return tail
    return None


def extract_math_answer(text: str) -> str | None:
    """Extract the final answer from a model response without guessing from truncated CoT."""
    if not isinstance(text, str) or not text.strip():
        return None
    if "<think>" in text and "</think>" not in text:
        return None
    if "</think>" in text:
        after_think = text.rsplit("</think>", 1)[1]
        return _extract_from_segment(after_think)
    return _extract_from_segment(text)


def canonicalize_gold_answer(raw: str) -> str | None:
    """Normalize a dataset ground-truth answer string (plain, \\boxed{}, or ####)."""
    if not isinstance(raw, str):
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    boxed = extract_boxed_answer(stripped)
    if boxed is not None:
        return boxed
    if stripped.count("####") == 1:
        tail = stripped.rsplit("####", 1)[1].strip()
        return tail or None
    return stripped


def _unwrap_text_commands(value: str) -> str:
    changed = True
    while changed:
        changed = False
        for cmd in _TEXT_WRAPPER_CMDS:
            idx = 0
            while True:
                found = value.find(cmd, idx)
                if found == -1:
                    break
                after_cmd = found + len(cmd)
                if after_cmd < len(value) and value[after_cmd].isalpha():
                    idx = after_cmd
                    continue
                brace_pos = after_cmd
                while brace_pos < len(value) and value[brace_pos].isspace():
                    brace_pos += 1
                if brace_pos < len(value) and value[brace_pos] == "{":
                    close_pos = _matching_brace(value, brace_pos)
                    if close_pos is not None:
                        inner = value[brace_pos + 1 : close_pos]
                        value = value[:found] + inner + value[close_pos + 1 :]
                        changed = True
                        break
                idx = after_cmd
            if changed:
                break
    return value


def normalize_math_answer(raw: str) -> str:
    """Canonicalize LaTeX formatting while preserving algebraic/tuple structure."""
    s = raw.strip()
    while len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        s = s[1:-1].strip()
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    if s.startswith("\\[") and s.endswith("\\]"):
        s = s[2:-2].strip()
    boxed = extract_boxed_answer(s)
    if boxed is not None and len(boxed) < len(s):
        # Only unwrap if the entire expression was wrapped in \boxed{...}
        match = _BOXED_CMD_RE.match(s)
        if match is not None and _matching_brace(s, match.end() - 1) == len(s) - 1:
            s = boxed
    s = _COMMA_NEG_SPACE_RE.sub(",", s)
    s = _unwrap_text_commands(s)
    for token in ("\\left", "\\right", "\\bigl", "\\bigr", "\\Bigl", "\\Bigr", "\\displaystyle"):
        s = s.replace(token, "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("−", "-").replace("–", "-")
    s = _DEGREE_SUFFIX_RE.sub("", s)
    s = _PERCENT_SUFFIX_RE.sub("", s)
    s = _LATEX_SPACE_RE.sub("", s)
    s = s.replace("\\$", "")
    s = s.strip().rstrip(".")
    if _THOUSANDS_RE.fullmatch(s):
        s = s.replace(",", "")
    s = _SHORTHAND_FRAC_1_RE.sub(r"\\frac{\1}{\2}", s)
    s = _SHORTHAND_FRAC_2_RE.sub(r"\\frac{\1}{\2}", s)
    s = _SHORTHAND_FRAC_3_RE.sub(r"\\frac{\1}{\2}", s)
    s = _SHORTHAND_SQRT_RE.sub(r"\\sqrt{\1}", s)
    s = re.sub(r"\s+", "", s)
    return s


def _to_fraction(norm: str) -> Fraction | None:
    """Parse an already-normalized scalar math string into an exact Fraction when possible."""
    if not norm:
        return None
    if _DECIMAL_RE.fullmatch(norm):
        try:
            return Fraction(Decimal(norm))
        except (InvalidOperation, ValueError):
            return None
    slash = _SLASH_FRAC_RE.fullmatch(norm)
    if slash is not None:
        num, den = int(slash.group(1)), int(slash.group(2))
        return None if den == 0 else Fraction(num, den)
    lfrac = _LATEX_FRAC_RE.fullmatch(norm)
    if lfrac is not None:
        sign = -1 if lfrac.group(1) == "-" else 1
        num, den = int(lfrac.group(2)), int(lfrac.group(3))
        return None if den == 0 else Fraction(sign * num, den)
    mfrac = _MIXED_FRAC_RE.fullmatch(norm)
    if mfrac is not None:
        sign = -1 if mfrac.group(1) == "-" else 1
        whole, num, den = int(mfrac.group(2)), int(mfrac.group(3)), int(mfrac.group(4))
        return None if den == 0 else Fraction(sign * (whole * den + num), den)
    return None


def math_answers_equal(predicted_raw: str | None, gold_raw: str | None) -> bool:
    """Compare a model-extracted answer string against ground truth with exact rational + LaTeX checks."""
    if predicted_raw is None or gold_raw is None:
        return False
    gold_norm = normalize_math_answer(gold_raw)
    pred_norm = normalize_math_answer(predicted_raw)
    if not gold_norm or not pred_norm:
        return False
    if "=" not in gold_norm and "=" in pred_norm:
        pred_norm = _LEADING_VAR_ASSIGN_RE.sub("", pred_norm)
    if pred_norm == gold_norm:
        return True
    pred_frac = _to_fraction(pred_norm)
    gold_frac = _to_fraction(gold_norm)
    if pred_frac is not None and gold_frac is not None:
        return pred_frac == gold_frac
    return False


def load_math_rows(path, expected_sha256):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("Math data SHA256 mismatch; refusing changed training data")
    raw_rows = [json.loads(line) for line in payload.decode().splitlines() if line.strip()]
    if not raw_rows:
        raise ValueError("Math dataset requires at least one JSONL row")
    rows = []
    for row in raw_rows:
        if not isinstance(row, dict):
            raise ValueError("Math dataset rows must be JSON objects")
        question = row.get("question")
        if question is None and isinstance(row.get("problem"), str):
            question = row["problem"]
        gold = canonicalize_gold_answer(row.get("answer"))
        if not isinstance(question, str) or not question.strip() or gold is None:
            raise ValueError("Math dataset requires nonempty questions and valid ground-truth answers")
        rows.append({**row, "question": question.strip(), "answer": gold})
    return rows


class MathTask:
    """Hash-pinned Long-CoT math reasoning task with configurable Qwen3 thinking mode."""

    def __init__(self, cfg):
        from transformers import AutoTokenizer

        self.cfg = cfg
        self.rows = load_math_rows(cfg.task_options["data_path"], cfg.task_options["sha256"])
        self.enable_thinking = bool(cfg.task_options.get("enable_thinking", True))
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.model_revision)

    def _format_prompt(self, group_id, row, *, max_new_tokens=None, enable_thinking=None):
        limit = self.cfg.max_new_tokens if max_new_tokens is None else max_new_tokens
        thinking = self.enable_thinking if enable_thinking is None else bool(enable_thinking)
        question = row["question"]
        if "\\boxed" not in question:
            text = question + "\nPlease reason step by step, and put your final answer within \\boxed{}."
        else:
            text = question
        tokens = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
        )
        if len(tokens) + limit > self.cfg.max_model_len:
            raise ValueError(
                "Math prompt plus response budget exceeds model context; no silent truncation"
            )
        return Prompt(group_id, tuple(tokens), row["answer"])

    def batch(self, step, count, seed):
        if count > len(self.rows):
            raise ValueError("Math subset must contain at least prompts_per_step rows")
        start = (step - 1) * count
        result = []
        for offset in range(count):
            epoch, position = divmod(start + offset, len(self.rows))
            indices = list(range(len(self.rows)))
            random.Random(seed + epoch).shuffle(indices)
            row = self.rows[indices[position]]
            result.append(self._format_prompt(step * count + offset, row))
        return result

    def eval_prompts(self, data_path, expected_sha256, *, max_new_tokens=None, enable_thinking=None):
        rows = load_math_rows(data_path, expected_sha256)
        return [
            self._format_prompt(
                index,
                row,
                max_new_tokens=max_new_tokens,
                enable_thinking=enable_thinking,
            )
            for index, row in enumerate(rows)
        ]

    @staticmethod
    def rewards(prompts, ordered_trajectories):
        answers = {prompt.group_id: prompt.answer for prompt in prompts}
        return torch.tensor(
            [
                float(math_answers_equal(extract_math_answer(t.text), answers[t.group_id]))
                for t in ordered_trajectories
            ],
            dtype=torch.float32,
        )

    @staticmethod
    def metrics(trajectories):
        total = len(trajectories)
        return {
            "final_answer_valid_fraction": sum(
                extract_math_answer(t.text) is not None for t in trajectories
            )
            / total,
            "thinking_closed_fraction": sum("</think>" in t.text for t in trajectories) / total,
        }
