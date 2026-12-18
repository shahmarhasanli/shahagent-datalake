"""``run.json``: what produced an adapter. The exact gold version, base model commit, settings, library
versions and hardware, so any adapter can be traced back to its data and rebuilt."""

from __future__ import annotations

import json
import platform
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from lake.gold.build import _pipeline_commit
from train.config import TrainConfig
from train.gold import GoldVersion

LIBRARIES = ("torch", "transformers", "peft", "trl", "bitsandbytes", "accelerate", "shahagent-datalake")


def library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def new_run_id(gold: GoldVersion, now: datetime | None = None) -> str:
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{gold.dataset}-v{gold.version}"


def run_record(
    *,
    run_id: str,
    gold: GoldVersion,
    config: TrainConfig,
    base_model: str,
    revision_resolved: str | None,
    fallback_used: bool,
    examples: dict[str, dict[str, int]],
    gpu: dict[str, Any] | None,
    log_history: list[dict[str, Any]],
    status: str,
    error: str | None = None,
    runtime_seconds: float | None = None,
) -> dict[str, Any]:
    manifest = gold.manifest
    return {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "status": status,
        "error": error,
        "gold": {
            "source": gold.source,
            "dataset": gold.dataset,
            "version": gold.version,
            "manifest_sha256": gold.manifest_sha256,
            "files": manifest["files"],
            "pipeline_commit": manifest.get("pipeline_commit"),
            "redaction_version": manifest.get("redaction_version"),
            "current_terms_version": manifest.get("current_terms_version"),
        },
        "base_model": {
            "name": base_model,
            "revision_requested": config.revision,
            "revision_resolved": revision_resolved,
            "fallback_used": fallback_used,
        },
        # The commit of this repo that trained it (LAKE_GIT_COMMIT in the image, else git).
        "trainer_commit": _pipeline_commit(),
        "config": config.model_dump(mode="json"),
        "examples": examples,
        "libraries": library_versions(),
        "python": platform.python_version(),
        "gpu": gpu,
        "runtime_seconds": runtime_seconds,
        # Numbers only: step, epoch, loss, eval_loss, learning rate.
        "loss_curve": [
            {key: entry[key] for key in ("step", "epoch", "loss", "eval_loss", "learning_rate") if key in entry}
            for entry in log_history
            if "loss" in entry or "eval_loss" in entry
        ],
        "adapter": "adapter/" if status == "succeeded" else None,
    }


def write_run_record(run_dir: Path, record: dict[str, Any]) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "run.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
