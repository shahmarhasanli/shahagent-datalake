"""Reads one gold version (``gold/<dataset>/v<N>``) and checks every file against its manifest.

The source is either a local folder holding ``manifest.json`` and the split files, or a key prefix in
the gold store (``LAKE_GOLD_BUCKET`` in R2 mode, else the lake store; see ``lake.storage``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class GoldError(Exception):
    """The gold version is missing or does not match its manifest. Messages hold names and counts only."""


@dataclass(frozen=True)
class GoldVersion:
    source: str
    manifest: dict[str, Any]
    manifest_sha256: str
    splits: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    @property
    def dataset(self) -> str:
        return self.manifest["dataset"]

    @property
    def version(self) -> int:
        return self.manifest["version"]


def _reader(source: str) -> Callable[[str], bytes]:
    folder = Path(source)
    if folder.is_dir():
        return lambda name: (folder / name).read_bytes()

    from lake.config import get_settings
    from lake.storage import open_gold_store

    store = open_gold_store(get_settings())
    prefix = source.strip("/")
    return lambda name: store.read(f"{prefix}/{name}")


def load_gold(source: str, read: Callable[[str], bytes] | None = None) -> GoldVersion:
    read = read or _reader(source)
    try:
        raw_manifest = read("manifest.json")
    except (FileNotFoundError, OSError) as error:
        raise GoldError(f"no manifest.json at {source}") from error

    manifest = json.loads(raw_manifest)
    if "version" not in manifest or "files" not in manifest:
        raise GoldError(f"{source} is a dry-run manifest or not a gold version")

    splits: dict[str, list[dict[str, Any]]] = {}
    for name, expected in manifest["files"].items():
        payload = read(name)
        if hashlib.sha256(payload).hexdigest() != expected["sha256"]:
            raise GoldError(f"{name} in {source} does not match its manifest checksum")
        records = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
        if len(records) != expected["rows"]:
            raise GoldError(f"{name} in {source} has {len(records)} rows, the manifest says {expected['rows']}")
        splits[name.removesuffix(".jsonl")] = records

    return GoldVersion(source, manifest, hashlib.sha256(raw_manifest).hexdigest(), splits)
