"""DeepSeek V4, which formats conversations with its own encoder, not a chat template.

The model's tokenizer carries no Hugging Face chat template; DeepSeek publish a
Python encoder instead (vendored as deepseek_v4_encoding). Everything else —
masking, shifting, generation prompts — is the base Renderer's, unchanged.

Chat mode (the default) closes the reasoning block straight away, so the model
answers directly:

    <｜begin▁of▁sentence｜>{system}<｜User｜>{question}<｜Assistant｜></think>{answer}<｜end▁of▁sentence｜>

Thinking mode opens it, and an assistant message's `reasoning_content` is
rendered inside it. Pick the mode the model will be prompted in at inference.
"""

from __future__ import annotations

from typing import Sequence

from .base import Message, Renderer, Tokenizer
from .deepseek_v4_encoding import ASSISTANT_SP_TOKEN, encode_messages

#: A token only DeepSeek V4's vocabulary has, used to recognise its tokenizer.
MARKER_TOKEN = ASSISTANT_SP_TOKEN


class DeepSeekV4Renderer(Renderer):
    def __init__(self, tokenizer: Tokenizer, thinking: bool = False) -> None:
        super().__init__(tokenizer)
        self.thinking_mode = "thinking" if thinking else "chat"

    def render_prefix(self, messages: Sequence[Message]) -> str:
        # The encoder ends a conversation whose last turn is the user's with
        # the assistant header (and the think token for the mode): exactly the
        # generation prompt.
        return encode_messages([dict(m) for m in messages], thinking_mode=self.thinking_mode)

    def render_full(self, messages: Sequence[Message]) -> str:
        return encode_messages([dict(m) for m in messages], thinking_mode=self.thinking_mode)


class DeepSeekV4ThinkingRenderer(DeepSeekV4Renderer):
    def __init__(self, tokenizer: Tokenizer) -> None:
        super().__init__(tokenizer, thinking=True)


def is_deepseek_v4_tokenizer(tokenizer: Tokenizer) -> bool:
    """No chat template of its own, and DeepSeek V4's turn tokens in the vocabulary."""
    if getattr(tokenizer, "chat_template", None):
        return False
    get_vocab = getattr(tokenizer, "get_vocab", None)
    if get_vocab is None:
        return False
    try:
        return MARKER_TOKEN in get_vocab()
    except Exception:  # noqa: BLE001 - an odd tokenizer is simply not this one
        return False
