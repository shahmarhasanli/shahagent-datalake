"""Turns gold chat examples into prompt/completion text with the base model's own chat template.

Loss is on the completion only: the final assistant answer, which is the part gold labels as good.
Earlier assistant turns in the conversation are context, not targets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: list[dict[str, Any]], **kwargs: Any) -> str: ...

    def __call__(self, text: str, **kwargs: Any) -> Any: ...


@dataclass
class Prepared:
    rows: list[dict[str, str]] = field(default_factory=list)
    dropped_too_long: int = 0
    dropped_template_mismatch: int = 0
    max_tokens: int = 0

    def summary(self) -> dict[str, int]:
        return {
            "kept": len(self.rows),
            "dropped_too_long": self.dropped_too_long,
            "dropped_template_mismatch": self.dropped_template_mismatch,
            "max_tokens": self.max_tokens,
        }


def hf_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI-style gold messages in the form Hugging Face chat templates expect: content never None, and
    tool-call arguments as objects rather than JSON strings."""
    converted = []
    for message in messages:
        message = {**message, "content": message.get("content") or ""}
        if message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = dict(call.get("function") or {})
                if isinstance(function.get("arguments"), str):
                    try:
                        function["arguments"] = json.loads(function["arguments"])
                    except json.JSONDecodeError:
                        pass
                calls.append({**call, "function": function})
            message["tool_calls"] = calls
        converted.append(message)
    return converted


def split_prompt(record: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    messages = hf_messages(record["messages"])
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("a chat example must end with the assistant answer")
    return messages[:-1], messages[-1]


def prepare(
    records: list[dict[str, Any]],
    tokenizer: ChatTokenizer,
    max_seq_length: int,
    chat_template_kwargs: dict[str, Any] | None = None,
) -> Prepared:
    kwargs = chat_template_kwargs or {}
    prepared = Prepared()
    for record in records:
        prompt_messages, answer = split_prompt(record)
        tools = record.get("tools") or None
        prompt = tokenizer.apply_chat_template(
            prompt_messages, tools=tools, tokenize=False, add_generation_prompt=True, **kwargs
        )
        full = tokenizer.apply_chat_template(
            prompt_messages + [answer], tools=tools, tokenize=False, add_generation_prompt=False, **kwargs
        )
        if not full.startswith(prompt):
            # The template renders history differently from a generation prompt: training on it would
            # teach a format the model never sees at inference.
            prepared.dropped_template_mismatch += 1
            continue
        tokens = len(tokenizer(full, add_special_tokens=False)["input_ids"])
        if tokens > max_seq_length:
            prepared.dropped_too_long += 1
            continue
        prepared.max_tokens = max(prepared.max_tokens, tokens)
        # Templates end a turn with the end token plus a newline (Qwen: "<|im_end|>\n"). TRL appends the
        # end-of-sequence token to any completion not ending in it, which would teach a doubled end token.
        prepared.rows.append({"prompt": prompt, "completion": full[len(prompt) :].rstrip()})
    return prepared
