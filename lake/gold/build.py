"""Builds one gold dataset version: ``<gold_prefix>/<dataset>/v<N>/{train,eval}.jsonl`` + ``manifest.json``.

Every build is a new version; an existing version is never written to. The manifest names the silver
snapshots read, the pipeline commit, the config and the redaction and terms versions, so a version
can be traced and rebuilt.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pyiceberg.catalog import Catalog

from lake.gold import builders
from lake.gold.runs import load_runs
from lake.gold.select import (
    Example,
    cap_per_tenant,
    detect_language,
    drop_near_duplicates,
    in_holdout,
    last_user_text,
)
from lake.governance import resolve, tenant_hash
from lake.silver.redact import REDACTION_VERSION
from lake.storage import BronzeStore

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "gold.yaml"


@dataclass
class BuildResult:
    dataset: str
    version: int | None  # None on a dry run
    prefix: str | None
    manifest: dict[str, Any]
    files: dict[str, list[dict[str, Any]]] = field(default_factory=dict)


def load_config(path: Path | None = None) -> dict[str, Any]:
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _select(dataset: str, runs, config: dict[str, Any]) -> list[Example]:
    options = (config.get("datasets") or {}).get(dataset) or {}
    include_unlabelled = (config["datasets"].get("sft_chat") or {}).get("include_unlabelled", True)
    if dataset == "sft_chat":
        return builders.sft_chat(runs, options.get("include_unlabelled", True))
    if dataset == "tool_calls":
        return builders.tool_calls(runs, include_unlabelled)
    if dataset == "dpo_pairs":
        return builders.dpo_pairs(runs)
    if dataset == "eval_holdout":
        seen: set[tuple[str, str]] = set()
        examples = []
        for example in builders.sft_chat(runs, include_unlabelled) + builders.tool_calls(runs, include_unlabelled):
            key = (example.tenant_id, json.dumps(example.record["messages"], ensure_ascii=False))
            if key not in seen and in_holdout(example.group, config["holdout_percent"]):
                seen.add(key)
                examples.append(example)
        return examples
    raise ValueError(f"Unknown dataset {dataset!r}; one of {', '.join(builders.DATASETS)}.")


def build(
    dataset: str,
    catalog: Catalog,
    store: BronzeStore,
    gold_prefix: str,
    *,
    config: dict[str, Any] | None = None,
    dry_run: bool = False,
    now: datetime | None = None,
    fallback_terms_version: str | None = None,
) -> BuildResult:
    config = config or load_config()
    now = now or datetime.now(UTC)
    governance = resolve(catalog, now, fallback_terms_version)
    view = load_runs(catalog, governance.eligible_tenants)

    examples = _select(dataset, view.runs, config)
    for example in examples:
        example.language = detect_language(
            last_user_text(example.record.get("messages") or example.record.get("prompt") or [])
        )
    found = len(examples)
    examples, duplicates = drop_near_duplicates(examples, config["near_duplicate_jaccard"])
    capped = cap_per_tenant(
        examples, config["max_share_per_tenant"], stable_key=lambda item: f"{item.group}\x1f{item.dedupe_text}"
    )

    files: dict[str, list[dict[str, Any]]] = {"train": [], "eval": []}
    split_counts: dict[str, list[Example]] = {"train": [], "eval": []}
    for example in capped.examples:
        split = "eval" if in_holdout(example.group, config["holdout_percent"]) else "train"
        if dataset == "eval_holdout":
            split = "eval"
        files[split].append(example.record)
        split_counts[split].append(example)
    if dataset == "eval_holdout":
        files.pop("train")
        split_counts.pop("train")

    manifest: dict[str, Any] = {
        "dataset": dataset,
        "created_at": now.isoformat(),
        "pipeline_commit": _pipeline_commit(),
        "silver_snapshot_ids": view.snapshot_ids,
        "redaction_version": REDACTION_VERSION,
        "current_terms_version": governance.current_terms_version,
        "eligible_workspaces": len(governance.eligible_tenants),
        "config": {key: value for key, value in config.items() if key != "datasets"}
        | {"dataset_options": (config.get("datasets") or {}).get(dataset) or {}},
        "selection": {
            "found": found,
            "near_duplicates_dropped": duplicates,
            "tenant_cap": {
                "applied": capped.applied,
                "cap": capped.cap,
                "dropped": capped.dropped,
                "note": capped.note,
            },
        },
        "splits": {split: _counts(items) for split, items in split_counts.items()},
    }

    if dry_run:
        return BuildResult(dataset, None, None, manifest, files)

    version = _next_version(store, gold_prefix, dataset)
    prefix = f"{gold_prefix}/{dataset}/v{version}"
    manifest["version"] = version
    manifest["files"] = {}
    for split, records in files.items():
        payload = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records).encode()
        store.write(f"{prefix}/{split}.jsonl", payload)
        manifest["files"][f"{split}.jsonl"] = {"rows": len(records), "sha256": hashlib.sha256(payload).hexdigest()}
    # Written last: a version without a manifest is incomplete.
    store.write(f"{prefix}/manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode())
    return BuildResult(dataset, version, prefix, manifest, files)


def _counts(examples: list[Example]) -> dict[str, Any]:
    return {
        "rows": len(examples),
        "by_tenant": dict(Counter(tenant_hash(item.tenant_id) for item in examples)),
        "by_language": dict(Counter(item.language for item in examples)),
        "by_use_case": dict(Counter(item.use_case_id or "unknown" for item in examples)),
        "by_label_source": dict(Counter(item.label_source for item in examples)),
    }


def _next_version(store: BronzeStore, gold_prefix: str, dataset: str) -> int:
    versions = [
        int(match.group(1))
        for key in store.list_keys(f"{gold_prefix}/{dataset}/")
        if (match := re.match(rf"^{re.escape(gold_prefix)}/{re.escape(dataset)}/v(\d+)/", key))
    ]
    return max(versions, default=0) + 1


def _pipeline_commit() -> str:
    """LAKE_GIT_COMMIT in the container image; the checkout's HEAD (+ "-dirty") when run from source."""
    if commit := os.environ.get("LAKE_GIT_COMMIT"):
        return commit
    root = Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
        return f"{head}-dirty" if dirty else head
    except (OSError, subprocess.SubprocessError):
        return "unknown"
