"""The native task must emit token IDs, not tokenizer mapping keys."""

from types import SimpleNamespace

import pytest

from qorerl.training.tasks import ArithmeticTask


@pytest.mark.parametrize("context,raises", [(64, False), (4, True)])
def test_arithmetic_prompt_requests_flat_ids_and_checks_context(context, raises):
    task = ArithmeticTask.__new__(ArithmeticTask)
    task.cfg = SimpleNamespace(max_new_tokens=4, max_model_len=context)

    def template(messages, **kwargs):
        assert kwargs["tokenize"] and kwargs["add_generation_prompt"]
        assert kwargs["enable_thinking"] is False
        ids = [101, 102, 103]
        return ids if kwargs.get("return_dict") is False else {"input_ids": ids}

    task.tokenizer = SimpleNamespace(apply_chat_template=template)
    if raises:
        with pytest.raises(ValueError, match="context"):
            task.batch(1, 4, 42)
    else:
        prompts = task.batch(1, 4, 42)
        assert len(prompts) == 4
        assert all(prompt.token_ids == (101, 102, 103) for prompt in prompts)
