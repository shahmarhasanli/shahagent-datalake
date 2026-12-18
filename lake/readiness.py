"""`lake readiness`: is there enough consented gold data to fine-tune on, and if not, why not.

Runs dry builds of the gold datasets (nothing is written) and checks them against
``config/readiness.yaml``. Reports counts only, never content.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pyiceberg.catalog import Catalog

from lake.gold.build import build, load_config
from lake.storage import BronzeStore

DEFAULT_THRESHOLDS = Path(__file__).resolve().parents[1] / "config" / "readiness.yaml"

# Rough characters per token for EN/AZ/TR chat text. Only to size max_seq_length; the training
# script measures with the base model's own tokenizer.
CHARS_PER_TOKEN = 3.5


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool | None  # None: reported, not required
    detail: str


@dataclass(frozen=True)
class Readiness:
    checks: list[Check]

    @property
    def ready(self) -> bool:
        return all(check.passed is not False for check in self.checks)


def load_thresholds(path: Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_THRESHOLDS, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _p95(values: list[int]) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def _example_chars(record: dict[str, Any]) -> int:
    messages = record.get("messages") or []
    return len(json.dumps(record.get("tools") or [], ensure_ascii=False)) + sum(
        len(message.get("content") or "")
        + len(json.dumps(message.get("tool_calls") or [], ensure_ascii=False) if message.get("tool_calls") else "")
        for message in messages
    )


def check(
    catalog: Catalog,
    store: BronzeStore,
    gold_prefix: str,
    *,
    thresholds: dict[str, Any] | None = None,
    gold_config: dict[str, Any] | None = None,
    now: datetime | None = None,
    fallback_terms_version: str | None = None,
) -> Readiness:
    thresholds = thresholds or load_thresholds()
    gold_config = gold_config or load_config()

    def dry(dataset: str):
        return build(
            dataset, catalog, store, gold_prefix, config=gold_config, dry_run=True, now=now,
            fallback_terms_version=fallback_terms_version,
        )  # fmt: skip

    sft = dry("sft_chat")
    checks: list[Check] = []

    eligible = sft.manifest["eligible_workspaces"]
    need = thresholds["min_eligible_workspaces"]
    terms = sft.manifest["current_terms_version"] or "unknown"
    checks.append(Check("eligible workspaces", eligible >= need, f"{eligible} (need {need}; current terms {terms})"))

    splits = sft.manifest["splits"]
    for split, key in (("train", "min_train"), ("eval", "min_eval")):
        have, need = splits[split]["rows"], thresholds["sft_chat"][key]
        checks.append(Check(f"sft_chat {split} examples", have >= need, f"{have} (need {need})"))

    sources = {**splits["train"]["by_label_source"]}
    for name, count in splits["eval"]["by_label_source"].items():
        sources[name] = sources.get(name, 0) + count
    need = thresholds["min_label_sources"]
    checks.append(
        Check(
            "sft_chat label sources",
            len(sources) >= need,
            f"{len(sources)} {dict(sorted(sources.items()))} (need {need})",
        )
    )

    languages: dict[str, int] = {}
    for split in ("train", "eval"):
        for name, count in splits[split]["by_language"].items():
            languages[name] = languages.get(name, 0) + count
    checks.append(Check("languages", None, str(dict(sorted(languages.items(), key=lambda item: -item[1])))))

    lengths = [_example_chars(record) for records in sft.files.values() for record in records]
    p95_chars = _p95(lengths)
    checks.append(
        Check(
            "example length p95",
            None,
            f"{p95_chars} characters, about {math.ceil(p95_chars / CHARS_PER_TOKEN)} tokens (sets max_seq_length)",
        )
    )

    selection = sft.manifest["selection"]
    checks.append(
        Check(
            "sft_chat selection",
            None,
            f"found {selection['found']}, near-duplicates dropped {selection['near_duplicates_dropped']}, "
            f"cap {'applied' if selection['tenant_cap']['applied'] else selection['tenant_cap']['note'] or 'not needed'}",
        )
    )

    for dataset in ("dpo_pairs", "tool_calls"):
        result = dry(dataset)
        rows = {split: counts["rows"] for split, counts in result.manifest["splits"].items()}
        checks.append(Check(dataset, None, f"train {rows.get('train', 0)}, eval {rows.get('eval', 0)} (not required)"))

    return Readiness(checks)
