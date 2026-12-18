"""Bronze object access, the same for a local folder and the R2 bucket.

Key layout written by the backend (ShahAgent-BE docs/ai-data-lake.md §3):

    <prefix>/<dataset>/tenant_id=<guid>/dt=<yyyy-mm-dd>/part-....jsonl.gz
    <prefix>/governance/consent_snapshots/dt=<yyyy-mm-dd>/consent-....jsonl.gz   (no tenant: all workspaces)
"""

from __future__ import annotations

import gzip
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Protocol
from uuid import UUID

from pyarrow import fs

from lake.config import LakeMode, Settings

# Every dataset the backend writes, relative to the bronze prefix.
DATASETS: tuple[str, ...] = (
    "ai_traces",
    "feedback",
    "ai_message_links",
    "governance/consent_snapshots",
    "governance/consent_changes",
    "governance/deletions",
    "entities/conversations",
    "entities/messages",
    "entities/ai_activities",
)

_KEY = re.compile(
    r"^(?P<prefix>[^/]+)/(?P<dataset>.+?)/"
    r"(?:tenant_id=(?P<tenant>[0-9a-fA-F-]{36})/)?"
    r"dt=(?P<day>\d{4}-\d{2}-\d{2})/(?P<file>[^/]+\.jsonl\.gz)$"
)


@dataclass(frozen=True)
class BronzeObject:
    key: str
    size: int
    dataset: str
    tenant_id: UUID | None
    day: date


def parse_key(key: str, size: int = 0) -> BronzeObject | None:
    """The parts of a bronze key, or None for a key that isn't in the bronze layout."""
    match = _KEY.match(key)
    if not match or match["dataset"] not in DATASETS:
        return None
    try:
        day = date.fromisoformat(match["day"])
        tenant = UUID(match["tenant"]) if match["tenant"] else None
    except ValueError:
        return None
    return BronzeObject(key=key, size=size, dataset=match["dataset"], tenant_id=tenant, day=day)


class BronzeStore(Protocol):
    def list_objects(self, dataset: str) -> list[BronzeObject]: ...

    def read(self, key: str) -> bytes: ...

    def delete(self, keys: Iterable[str]) -> int: ...

    def write(self, key: str, payload: bytes) -> None: ...

    def list_keys(self, prefix: str) -> list[str]: ...


class _FileSystemStore:
    """Bronze on any pyarrow filesystem; ``root`` is the path that holds the prefix folder."""

    def __init__(self, filesystem: fs.FileSystem, root: str, prefix: str) -> None:
        self._fs = filesystem
        self._root = root.rstrip("/")
        self._prefix = prefix

    def _path(self, key: str) -> str:
        return f"{self._root}/{key}" if self._root else key

    def list_objects(self, dataset: str) -> list[BronzeObject]:
        base = self._path(f"{self._prefix}/{dataset}")
        infos = self._fs.get_file_info(fs.FileSelector(base, recursive=True, allow_not_found=True))
        objects = []
        root_len = len(self._root) + 1 if self._root else 0
        for info in infos:
            if info.type != fs.FileType.File:
                continue
            parsed = parse_key(info.path[root_len:].replace("\\", "/"), info.size or 0)
            if parsed and parsed.dataset == dataset:
                objects.append(parsed)
        return sorted(objects, key=lambda item: item.key)

    def read(self, key: str) -> bytes:
        # compression=None: pyarrow would otherwise un-gzip ".gz" files itself.
        with self._fs.open_input_stream(self._path(key), compression=None) as stream:
            return stream.read()

    def delete(self, keys: Iterable[str]) -> int:
        count = 0
        for key in keys:
            self._fs.delete_file(self._path(key))
            count += 1
        return count

    def write(self, key: str, payload: bytes) -> None:
        path = self._path(key)
        self._fs.create_dir(path.rsplit("/", 1)[0], recursive=True)
        with self._fs.open_output_stream(path, compression=None) as stream:
            stream.write(payload)

    def list_keys(self, prefix: str) -> list[str]:
        """Every file key under ``prefix`` (relative to the bucket or local root)."""
        base = self._path(prefix.rstrip("/"))
        infos = self._fs.get_file_info(fs.FileSelector(base, recursive=True, allow_not_found=True))
        root_len = len(self._root) + 1 if self._root else 0
        return sorted(info.path[root_len:].replace("\\", "/") for info in infos if info.type == fs.FileType.File)


def _r2(settings: Settings) -> fs.S3FileSystem:
    return fs.S3FileSystem(
        access_key=settings.r2_access_key_id,
        secret_key=settings.r2_secret_access_key.get_secret_value() if settings.r2_secret_access_key else None,
        endpoint_override=settings.r2_endpoint,
        region="auto",
    )


def open_store(settings: Settings) -> BronzeStore:
    if settings.gold_only:
        raise PermissionError("LAKE_GOLD_ONLY is set: this machine reads gold only (open_gold_store)")
    if settings.mode is LakeMode.r2:
        return _FileSystemStore(_r2(settings), settings.r2_bucket or "", settings.bronze_prefix)

    root = Path(settings.local_root).resolve()
    return _FileSystemStore(fs.LocalFileSystem(), root.as_posix(), settings.bronze_prefix)


def open_gold_store(settings: Settings) -> BronzeStore:
    """Where gold is written and read: ``LAKE_GOLD_BUCKET`` when set (R2 mode), else the lake store."""
    if settings.mode is LakeMode.r2 and settings.gold_bucket:
        return _FileSystemStore(_r2(settings), settings.gold_bucket, settings.bronze_prefix)
    if settings.gold_only and settings.mode is LakeMode.local:
        return _FileSystemStore(
            fs.LocalFileSystem(), Path(settings.local_root).resolve().as_posix(), settings.bronze_prefix
        )
    return open_store(settings)


def iter_lines(payload: bytes) -> Iterator[bytes]:
    """The JSON lines of one gzipped bronze object; blank lines skipped."""
    for line in gzip.decompress(payload).split(b"\n"):
        if line.strip():
            yield line
