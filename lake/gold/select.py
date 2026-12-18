"""Shared selection steps for every gold dataset: format, holdout, language, dedupe, per-workspace cap."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from typing import Any

from datasketch import MinHash, MinHashLSH
from lingua import Language, LanguageDetectorBuilder

from lake.silver.redact import PLACEHOLDER


@dataclass
class Example:
    """One row of a gold file plus what the selection steps need to know about it."""

    tenant_id: str
    group: str  # holdout unit: the conversation, else the run
    created_at: datetime
    record: dict[str, Any]
    dedupe_text: str
    label_source: str
    language: str = "unknown"
    use_case_id: str | None = None


# --- formatting ---------------------------------------------------------------------------------------


def openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trace messages in the OpenAI chat format that TRL, Unsloth and Axolotl read."""
    result = []
    for message in messages:
        item: dict[str, Any] = {"role": message["role"], "content": message.get("content") or ""}
        if message.get("tool_calls"):
            item["tool_calls"] = [
                {
                    "id": call.get("id"),
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call.get("arguments") or "{}"},
                }
                for call in message["tool_calls"]
            ]
        if message["role"] == "tool" and message.get("tool_call_id"):
            item["tool_call_id"] = message["tool_call_id"]
        result.append(item)
    return result


def openai_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]] | None:
    if not tools:
        return None
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description") or "",
                "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
            },
        }
        for tool in tools
    ]


def renumber_placeholders(record: dict[str, Any]) -> dict[str, Any]:
    """``<PHONE_3f9a01c2>`` -> ``<PHONE_1>``, numbered per kind in order of first appearance in the
    example, so the model learns short, regular tokens and no hash leaks into training."""
    mapping: dict[str, str] = {}
    counters: Counter[str] = Counter()

    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token not in mapping:
            kind = token[1:].split("_", 1)[0]
            counters[kind] += 1
            mapping[token] = f"<{kind}_{counters[kind]}>"
        return mapping[token]

    def walk(value: Any) -> Any:
        if isinstance(value, str):
            return PLACEHOLDER.sub(replace, value)
        if isinstance(value, list):
            return [walk(item) for item in value]
        if isinstance(value, dict):
            return {key: walk(item) for key, item in value.items()}
        return value

    return walk(record)


def last_user_text(messages: list[dict[str, Any]]) -> str:
    for message in reversed(messages):
        if message.get("role") == "user" and message.get("content"):
            return message["content"]
    return ""


# --- holdout --------------------------------------------------------------------------------------------


def in_holdout(group: str, percent: int) -> bool:
    """Stable across runs and versions: depends only on the id."""
    bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
    return bucket < percent


# --- language -------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _detector():
    return LanguageDetectorBuilder.from_languages(
        Language.AZERBAIJANI, Language.ENGLISH, Language.TURKISH, Language.RUSSIAN
    ).build()


def detect_language(text: str) -> str:
    cleaned = re.sub(r"<[A-Z]+_\w+>", " ", text).strip()
    if len(cleaned) < 2:
        return "unknown"
    language = _detector().detect_language_of(cleaned)
    return language.iso_code_639_1.name.lower() if language else "unknown"


# --- near-duplicates ------------------------------------------------------------------------------------


def _shingles(text: str, size: int = 5) -> set[str]:
    normalized = " ".join(re.sub(r"[^\w<>]+", " ", text.casefold()).split())
    if len(normalized) <= size:
        return {normalized}
    return {normalized[index : index + size] for index in range(len(normalized) - size + 1)}


def drop_near_duplicates(examples: list[Example], threshold: float) -> tuple[list[Example], int]:
    """Keeps the earliest of each group of near-duplicates. Deterministic: fixed seed, time order."""
    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    kept: list[Example] = []
    for index, example in enumerate(sorted(examples, key=lambda item: (item.created_at, item.group))):
        signature = MinHash(num_perm=128, seed=1)
        for shingle in _shingles(example.dedupe_text):
            signature.update(shingle.encode())
        if lsh.query(signature):
            continue
        lsh.insert(str(index), signature)
        kept.append(example)
    return kept, len(examples) - len(kept)


# --- per-workspace cap ----------------------------------------------------------------------------------


@dataclass
class CapResult:
    examples: list[Example]
    applied: bool
    cap: int | None
    dropped: int
    note: str = ""
    by_tenant_before: dict[str, int] = field(default_factory=dict)


def cap_per_tenant(examples: list[Example], max_share: float, stable_key: Callable[[Example], str]) -> CapResult:
    """No workspace keeps more than ``max_share`` of the result. Finds the largest per-workspace
    count k with k <= max_share * (total after capping at k); keeps each workspace's k examples with
    the lowest stable hash, so the choice doesn't depend on load order."""
    counts = Counter(example.tenant_id for example in examples)
    if not counts:
        return CapResult(examples, False, None, 0)
    if len(counts) < math.ceil(1 / max_share):
        return CapResult(
            examples, False, None, 0,
            note=f"skipped: {len(counts)} workspaces, the share needs at least {math.ceil(1 / max_share)}",
            by_tenant_before=dict(counts),
        )  # fmt: skip

    def fits(k: int) -> bool:
        return k <= max_share * sum(min(count, k) for count in counts.values())

    low, high = 1, max(counts.values())
    if fits(high):
        return CapResult(examples, True, None, 0, by_tenant_before=dict(counts))
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle):
            low = middle
        else:
            high = middle - 1
    cap = low

    by_tenant: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        by_tenant[example.tenant_id].append(example)
    kept: list[Example] = []
    for items in by_tenant.values():
        kept.extend(sorted(items, key=lambda item: hashlib.sha256(stable_key(item).encode()).hexdigest())[:cap])
    kept.sort(key=lambda item: (item.created_at, item.group))
    return CapResult(kept, True, cap, len(examples) - len(kept), by_tenant_before=dict(counts))
