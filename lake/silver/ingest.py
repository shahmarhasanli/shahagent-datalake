"""Bronze -> silver, incremental and safe to re-run.

- ``ingested_objects`` lists every bronze object already in silver; a run reads only the others.
- Rows are written first and the object is marked after. A crash in between is harmless: on the
  next run event rows are skipped by ``id`` and entity rows by version, so nothing is doubled.
- An object with a line that can't be used (an unknown schema version, bad JSON) is ingested for
  its good lines but not marked, so a later pipeline version picks up the rest.
- Entity tables keep the latest version per ``(tenant_id, row_id)``.

Run one ingest at a time.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pyarrow as pa
from pyiceberg.catalog import Catalog
from pyiceberg.expressions import And, EqualTo, In, LessThan
from pyiceberg.table import Table

from lake.schemas import ParseFailure, parse_line
from lake.silver import tables
from lake.silver.redact import REDACTION_VERSION, Redactor
from lake.silver.rows import RowBuilder
from lake.storage import DATASETS, BronzeObject, BronzeStore, iter_lines

OBJECTS_PER_COMMIT = 200
_IN_CHUNK = 500


@dataclass
class DatasetIngest:
    dataset: str
    objects: int = 0
    lines: int = 0
    rows_written: int = 0
    objects_to_retry: int = 0
    skipped: Counter[str] = field(default_factory=Counter)


@dataclass
class IngestReport:
    datasets: list[DatasetIngest] = field(default_factory=list)
    stale_objects: int = 0  # ingested with an older REDACTION_VERSION

    @property
    def rows_written(self) -> int:
        return sum(item.rows_written for item in self.datasets)


def ingest(
    store: BronzeStore,
    catalog: Catalog,
    redactor: Redactor,
    datasets: Iterable[str] = DATASETS,
    now: datetime | None = None,
) -> IngestReport:
    tables.ensure_tables(catalog)
    markers = tables.load(catalog, tables.INGESTED_OBJECTS_NAME)
    done = set(markers.scan(selected_fields=("key",)).to_arrow().column("key").to_pylist())
    report = IngestReport(stale_objects=_count_stale(markers))
    now = now or datetime.now(UTC)

    for dataset in datasets:
        table_def = tables.TABLE_BY_DATASET[dataset]
        table = tables.load(catalog, table_def.name)
        summary = DatasetIngest(dataset)
        pending = [obj for obj in store.list_objects(dataset) if obj.key not in done]
        for chunk in _chunks(pending, OBJECTS_PER_COMMIT):
            rows, complete = _read_chunk(store, chunk, redactor, now, summary)
            summary.rows_written += write_rows(table_def, table, rows)
            _mark_ingested(markers, complete, now)
            summary.objects_to_retry += len(chunk) - len(complete)
        report.datasets.append(summary)
    return report


def _read_chunk(
    store: BronzeStore, chunk: list[BronzeObject], redactor: Redactor, now: datetime, summary: DatasetIngest
) -> tuple[list[dict[str, Any]], list[tuple[BronzeObject, int, int]]]:
    rows: list[dict[str, Any]] = []
    complete: list[tuple[BronzeObject, int, int]] = []
    for obj in chunk:
        summary.objects += 1
        try:
            lines = list(iter_lines(store.read(obj.key)))
        except (OSError, EOFError):
            summary.skipped["unreadable_object"] += 1
            continue

        builder = RowBuilder(redactor, obj.key, now)
        object_rows = 0
        usable = True
        for line in lines:
            summary.lines += 1
            try:
                record = parse_line(line, obj.dataset)
            except ParseFailure as failure:
                summary.skipped[failure.reason] += 1
                usable = False
                continue
            if obj.tenant_id is not None and record.tenant_id != obj.tenant_id:
                summary.skipped["tenant_mismatch"] += 1
                continue
            rows.append(builder.build(record))
            object_rows += 1
        if usable:
            complete.append((obj, len(lines), object_rows))
    return rows, complete


def write_rows(table_def: tables.TableDef, table: Table, rows: list[dict[str, Any]]) -> int:
    """Writes the rows that are new to the table; returns how many were written."""
    if not rows:
        return 0
    if table_def.key == "id":
        return _append_new_events(table_def, table, rows)
    return _upsert_latest(table_def, table, rows)


def _append_new_events(table_def: tables.TableDef, table: Table, rows: list[dict[str, Any]]) -> int:
    unique = {(row["tenant_id"], row["id"]): row for row in rows}
    existing = _existing(table, "id", unique.keys(), ("tenant_id", "id"))
    new = [row for key, row in unique.items() if key not in existing]
    if new:
        table.append(pa.Table.from_pylist(new, schema=table_def.arrow_schema()))
    return len(new)


def _version(row: dict[str, Any]) -> tuple:
    return (row["updated_at"], row["created_at"], row["id"])


def _upsert_latest(table_def: tables.TableDef, table: Table, rows: list[dict[str, Any]]) -> int:
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (row["tenant_id"], row["row_id"])
        if key not in latest or _version(row) > _version(latest[key]):
            latest[key] = row

    existing = _existing(table, "row_id", latest.keys(), ("tenant_id", "row_id", "updated_at", "created_at", "id"))
    winners = [row for key, row in latest.items() if key not in existing or _version(row) > existing[key]]
    if not winners:
        return 0

    replaced: dict[str, list[str]] = defaultdict(list)
    for row in winners:
        if (row["tenant_id"], row["row_id"]) in existing:
            replaced[row["tenant_id"]].append(row["row_id"])

    with table.transaction() as transaction:
        for tenant_id, row_ids in replaced.items():
            for chunk in _chunks(row_ids, _IN_CHUNK):
                transaction.delete(And(EqualTo("tenant_id", tenant_id), In("row_id", chunk)))
        transaction.append(pa.Table.from_pylist(winners, schema=table_def.arrow_schema()))
    return len(winners)


def _existing(table: Table, column: str, keys: Iterable[tuple[str, str]], fields: tuple[str, ...]) -> dict:
    """For each ``(tenant_id, value)`` already in the table: its version (entities) or True (events)."""
    by_tenant: dict[str, list[str]] = defaultdict(list)
    for tenant_id, value in keys:
        by_tenant[tenant_id].append(value)

    found: dict[tuple[str, str], Any] = {}
    for tenant_id, values in by_tenant.items():
        for chunk in _chunks(values, _IN_CHUNK):
            scan = table.scan(
                row_filter=And(EqualTo("tenant_id", tenant_id), In(column, chunk)), selected_fields=fields
            )
            for item in scan.to_arrow().to_pylist():
                key = (item["tenant_id"], item[column])
                version = (item["updated_at"], item["created_at"], item["id"]) if "updated_at" in item else True
                if key not in found or (version is not True and version > found[key]):
                    found[key] = version
    return found


def _mark_ingested(markers: Table, complete: list[tuple[BronzeObject, int, int]], now: datetime) -> None:
    if not complete:
        return
    rows = [
        {
            "key": obj.key,
            "dataset": obj.dataset,
            "size": obj.size,
            "lines": lines,
            "rows": object_rows,
            "redaction_version": REDACTION_VERSION,
            "ingested_at": now,
        }
        for obj, lines, object_rows in complete
    ]
    markers.append(pa.Table.from_pylist(rows, schema=tables.ingested_objects_schema().as_arrow()))


def _count_stale(markers: Table) -> int:
    return markers.scan(row_filter=LessThan("redaction_version", REDACTION_VERSION), selected_fields=("key",)).count()


def rebuild(
    store: BronzeStore, catalog: Catalog, redactor: Redactor, table_names: Iterable[str], now: datetime | None = None
) -> IngestReport:
    """Drops the named silver tables and ingests their bronze again, with the current redaction."""
    tables.ensure_tables(catalog)
    markers = tables.load(catalog, tables.INGESTED_OBJECTS_NAME)
    datasets: list[str] = []
    for name in table_names:
        table_def = tables.TABLES[name]
        tables.drop_if_exists(catalog, name)
        markers.delete(In("dataset", list(table_def.datasets)))
        datasets.extend(table_def.datasets)
    return ingest(store, catalog, redactor, datasets=datasets, now=now)


def _chunks[T](items: list[T], size: int) -> Iterator[list[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]
