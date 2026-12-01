"""DeepSeek V4's renderer: its own encoder, checked against DeepSeek's reference outputs."""

from __future__ import annotations

import json
import pathlib

import pytest

from runara_cookbook import renderers
from runara_cookbook.preference import build_pair
from runara_cookbook.renderers import TrainOnWhat
from runara_cookbook.renderers.deepseek_v4 import DeepSeekV4Renderer
from runara_cookbook.renderers.deepseek_v4_encoding import encode_messages

DATA = pathlib.Path(__file__).parent / "data" / "deepseek_v4"
BOS, EOS = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"


class DeepSeekCharTokenizer:
    """One token per character; no chat template, DeepSeek's turn tokens in the vocabulary."""

    chat_template = None

    def get_vocab(self) -> dict[str, int]:
        return {"<｜Assistant｜>": 1, "<｜User｜>": 2}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, tokens, **kwargs) -> str:
        return "".join(chr(t) for t in tokens)

    def apply_chat_template(self, *args, **kwargs):
        raise AssertionError("DeepSeek V4 has no chat template; the renderer must not ask for one")


def trained(rendered) -> str:
    return "".join(chr(t) for t, w in zip(rendered.tokens, rendered.weights) if w > 0)


CHAT = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Capital of France?"},
    {"role": "assistant", "content": "Paris."},
]


@pytest.mark.parametrize(
    "case,mode,tools",
    [(1, "thinking", True), (2, "thinking", False), (3, "thinking", False), (4, "chat", False)],
)
def test_vendored_encoder_reproduces_deepseeks_reference_outputs(case, mode, tools):
    raw = json.loads((DATA / f"test_input_{case}.json").read_text())
    messages = raw["messages"] if tools else raw
    if tools:
        messages[0]["tools"] = raw["tools"]
    assert encode_messages(messages, thinking_mode=mode) == (DATA / f"test_output_{case}.txt").read_text()


def test_generic_picks_the_deepseek_renderer_for_a_deepseek_tokenizer():
    assert type(renderers.get("generic", DeepSeekCharTokenizer())) is DeepSeekV4Renderer


def test_chat_mode_trains_the_answer_and_its_end_of_turn():
    rendered = renderers.get("deepseek_v4", DeepSeekCharTokenizer()).build_supervised_example(CHAT)
    text = "".join(chr(t) for t in rendered.tokens)
    assert text == f"{BOS}Be brief.<｜User｜>Capital of France?<｜Assistant｜></think>Paris.{EOS}"
    assert trained(rendered) == f"Paris.{EOS}"


def test_generation_prompt_is_exactly_the_masked_prompt():
    renderer = renderers.get("deepseek_v4", DeepSeekCharTokenizer())
    rendered = renderer.build_supervised_example(CHAT)
    prompt = renderer.generation_prompt(CHAT[:-1])
    assert "".join(chr(t) for t in prompt).endswith("<｜Assistant｜></think>")
    assert rendered.tokens[: len(prompt)] == prompt
    assert set(rendered.weights[: len(prompt)]) == {0.0}


def test_thinking_mode_trains_the_reasoning_and_the_answer():
    renderer = renderers.get("deepseek_v4_thinking", DeepSeekCharTokenizer())
    chat = CHAT[:-1] + [{"role": "assistant", "content": "Paris.", "reasoning_content": "France's capital is Paris."}]
    rendered = renderer.build_supervised_example(chat)
    assert "".join(chr(t) for t in renderer.generation_prompt(chat[:-1])).endswith("<｜Assistant｜><think>")
    assert trained(rendered) == f"France's capital is Paris.</think>Paris.{EOS}"


def test_every_assistant_turn_can_be_trained_in_a_multi_turn_chat():
    chat = CHAT + [{"role": "user", "content": "And Spain?"}, {"role": "assistant", "content": "Madrid."}]
    rendered = renderers.get("deepseek_v4", DeepSeekCharTokenizer()).build_supervised_example(
        chat, TrainOnWhat.ALL_ASSISTANT_MESSAGES
    )
    assert trained(rendered) == f"Paris.{EOS}Madrid.{EOS}"


def test_preference_pairs():
    chosen, rejected = build_pair(renderers.get("generic", DeepSeekCharTokenizer()), CHAT[:-1], "Paris.", "Lyon.")
    pick = lambda d: "".join(chr(t) for t, w in zip(d.target_tokens, d.weights) if w > 0)  # noqa: E731
    assert (pick(chosen), pick(rejected)) == (f"Paris.{EOS}", f"Lyon.{EOS}")
