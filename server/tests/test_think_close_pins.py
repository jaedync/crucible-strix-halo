"""The Flash-Next think-close forms on the synthetic checkpoint, so that the gates guard them without
CRUCIBLE_TEST_CKPT (hy4-server review MEDIUM 1: server/tokenization.py closed_think_ids, server/think_budget.py
close_ids). The Qwen template writes "\\n</think>\\n\\n" after the reasoning. Synthetic text only."""
import pytest

from server.tests.test_content_tokens import synthetic_checkpoint
from server.think_budget import THINK_END
from server.tokenization import ModelTokenizer

CLOSE = "\n" + THINK_END + "\n\n"


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    return ModelTokenizer(synthetic_checkpoint(tmp_path_factory.mktemp("flash-next")))


def text(tokenizer, ids):
    return tokenizer.tokenizer.decode(list(ids), skip_special_tokens=False)


def test_the_forced_close_ends_with_the_qwen_close(tokenizer):
    ids = tokenizer.think_close_ids()
    assert text(tokenizer, ids).endswith(CLOSE)
    assert ids[-2] == tokenizer.tokenizer.token_to_id(THINK_END)


def test_the_think_end_id_is_the_end_tag_token(tokenizer):
    # The splitter ends the reasoning on this ID only (server/thinking.py), as the engine grammar does.
    assert type(tokenizer.think_end_id) is int
    assert tokenizer.think_end_id == tokenizer.tokenizer.token_to_id(THINK_END)


@pytest.mark.parametrize("reasoning", ["I thought.\n", "a b", "  x  "])
def test_the_closed_reasoning_renders_as_the_next_turn(tokenizer, reasoning):
    assert text(tokenizer, tokenizer.closed_think_ids(reasoning)) == reasoning.strip() + CLOSE
