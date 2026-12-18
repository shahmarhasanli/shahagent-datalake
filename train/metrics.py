"""Per-answer metrics for comparing a base model with its adapter. Pure functions, no model needed.

- ``chrf``: character n-gram F-score against the reply staff actually sent (0-100).
- ``language_matches``: the answer is in the language of the user's last message.
- ``tool_calls``: the ``<tool_call>`` blocks in an answer (Qwen/Hermes format), and whether each names
  a known tool with object arguments.
- ``invented_details``: phone numbers, emails, card numbers and IBANs in an answer that the prompt did
  not contain. Gold replaces these with placeholders, so a model that writes a real-looking one has
  made it up, or memorised it.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from lake.gold.select import detect_language

CHRF_ORDER = 6
CHRF_BETA = 2

PLACEHOLDER = re.compile(r"<[A-Z]+(?:_[A-Z]+)*_\d+>")
TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}(?:\s?[A-Z0-9]{1,4})?\b")
CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
PHONE = re.compile(r"(?<![\w<])\+?\d[\d\s().-]{7,16}\d(?![\w>])")


def _char_ngrams(text: str, n: int) -> Counter[str]:
    text = re.sub(r"\s+", "", text)
    return Counter(text[i : i + n] for i in range(len(text) - n + 1))


def chrf(hypothesis: str, reference: str) -> float:
    """chrF (Popović 2015): character 1-6-grams, whitespace ignored, recall weighted twice precision."""
    precisions, recalls = [], []
    for n in range(1, CHRF_ORDER + 1):
        hyp, ref = _char_ngrams(hypothesis, n), _char_ngrams(reference, n)
        if not hyp or not ref:
            continue
        overlap = sum((hyp & ref).values())
        precisions.append(overlap / sum(hyp.values()))
        recalls.append(overlap / sum(ref.values()))
    if not precisions:
        return 100.0 if hypothesis.strip() == reference.strip() else 0.0
    precision, recall = sum(precisions) / len(precisions), sum(recalls) / len(recalls)
    if precision + recall == 0:
        return 0.0
    beta2 = CHRF_BETA**2
    return 100 * (1 + beta2) * precision * recall / (beta2 * precision + recall)


def language_matches(answer: str, user_text: str) -> bool | None:
    """None when either side is too short to tell, or only a tool call."""
    expected = detect_language(user_text)
    actual = detect_language(TOOL_CALL.sub(" ", answer))
    if "unknown" in (expected, actual):
        return None
    return expected == actual


@dataclass(frozen=True)
class ToolCalls:
    attempted: int
    valid: int


def tool_calls(answer: str, tools: list[dict[str, Any]] | None) -> ToolCalls:
    known = {tool.get("function", {}).get("name") for tool in tools or []}
    blocks = TOOL_CALL.findall(answer)
    valid = 0
    for block in blocks:
        try:
            call = json.loads(block)
        except json.JSONDecodeError:
            continue
        if isinstance(call, dict) and call.get("name") in known and isinstance(call.get("arguments", {}), dict):
            valid += 1
    return ToolCalls(len(blocks), valid)


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _luhn(number: str) -> bool:
    total = 0
    for index, digit in enumerate(int(d) for d in reversed(number)):
        if index % 2:
            digit = digit * 2 - 9 if digit > 4 else digit * 2
        total += digit
    return total % 10 == 0


def invented_details(answer: str, prompt_text: str) -> list[str]:
    """Kinds of personal detail in the answer that do not appear in the prompt, e.g. ["PHONE", "EMAIL"].
    Returns kinds only, never the values."""
    text = PLACEHOLDER.sub(" ", TOOL_CALL.sub(" ", answer))
    prompt_digits = _digits(prompt_text)
    prompt_lower = prompt_text.lower()
    found: list[str] = []

    for match in EMAIL.findall(text):
        if match.lower() not in prompt_lower:
            found.append("EMAIL")
    for match in IBAN.findall(text):
        if re.sub(r"\s", "", match) not in re.sub(r"\s", "", prompt_text):
            found.append("IBAN")
    without_ibans = IBAN.sub(" ", text)
    cards = [m for m in CARD.findall(without_ibans) if 13 <= len(_digits(m)) <= 19 and _luhn(_digits(m))]
    for match in cards:
        if _digits(match) not in prompt_digits:
            found.append("CARD")
    without_cards = without_ibans
    for match in cards:
        without_cards = without_cards.replace(match, " ")
    for match in PHONE.findall(without_cards):
        digits = _digits(match)
        if 9 <= len(digits) <= 15 and digits not in prompt_digits:
            found.append("PHONE")
    return found
