"""`lake doctor`: parse every bronze line and count what is usable. Reports counts only, never content."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import date

from lake.schemas import ParseFailure, parse_line
from lake.storage import DATASETS, BronzeStore, iter_lines


@dataclass
class DatasetReport:
    dataset: str
    objects: int = 0
    bytes: int = 0
    lines: int = 0
    valid: int = 0
    failures: Counter[str] = field(default_factory=Counter)
    unknown_schemas: Counter[str] = field(default_factory=Counter)
    unreadable_objects: int = 0
    tenant_mismatches: int = 0
    first_day: date | None = None
    last_day: date | None = None

    @property
    def ok(self) -> bool:
        return not self.failures and not self.unreadable_objects and not self.tenant_mismatches


def check(store: BronzeStore, since: date | None = None, datasets: tuple[str, ...] = DATASETS) -> list[DatasetReport]:
    reports = []
    for dataset in datasets:
        report = DatasetReport(dataset)
        for obj in store.list_objects(dataset):
            if since and obj.day < since:
                continue
            report.objects += 1
            report.bytes += obj.size
            report.first_day = min(filter(None, (report.first_day, obj.day)))
            report.last_day = max(filter(None, (report.last_day, obj.day)))
            try:
                lines = list(iter_lines(store.read(obj.key)))
            except (OSError, EOFError):
                report.unreadable_objects += 1
                continue

            for line in lines:
                report.lines += 1
                try:
                    record = parse_line(line, dataset)
                except ParseFailure as failure:
                    report.failures[failure.reason] += 1
                    if failure.reason == "unknown_schema":
                        report.unknown_schemas[failure.schema or "<none>"] += 1
                    continue
                # A tenant-partitioned object must hold only that tenant's records.
                if obj.tenant_id is not None and record.tenant_id != obj.tenant_id:
                    report.tenant_mismatches += 1
                    continue
                report.valid += 1
        reports.append(report)
    return reports
