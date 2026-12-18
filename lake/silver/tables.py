"""Silver table definitions: one list of columns gives both the Iceberg schema and the Arrow schema.

Every table except ``ingested_objects`` carries ``tenant_id`` and is partitioned by it, plus the day of
``created_at`` for event tables. Entity tables keep one row per ``(tenant_id, row_id)``, their latest
version, so they are partitioned by tenant only: a newer version can come from any later day.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pyarrow as pa
from pyiceberg.catalog import Catalog
from pyiceberg.exceptions import NoSuchTableError
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema
from pyiceberg.table import Table
from pyiceberg.transforms import DayTransform, IdentityTransform
from pyiceberg.types import BooleanType, IcebergType, LongType, NestedField, StringType, TimestamptzType

from lake.catalog import SILVER

S, T, B, L = StringType(), TimestamptzType(), BooleanType(), LongType()

# Columns every row carries, after its own.
_META = [("redaction_version", L), ("bronze_key", S), ("ingested_at", T)]


@dataclass(frozen=True)
class TableDef:
    name: str
    datasets: tuple[str, ...]
    columns: tuple[tuple[str, IcebergType], ...]
    # "id": events, kept once per record id. "row_id": entities, latest version per (tenant_id, row_id).
    key: Literal["id", "row_id"] = "id"
    partition_by_day: bool = True

    @property
    def full_name(self) -> str:
        return f"{SILVER}.{self.name}"

    def iceberg_schema(self) -> Schema:
        # All columns optional: bronze fields are optional too, and Arrow writes stay simple.
        return Schema(
            *(
                NestedField(field_id=index, name=name, field_type=type_, required=False)
                for index, (name, type_) in enumerate(self.columns, start=1)
            )
        )

    def arrow_schema(self) -> pa.Schema:
        return self.iceberg_schema().as_arrow()

    def partition_spec(self) -> PartitionSpec:
        ids = {name: index for index, (name, _) in enumerate(self.columns, start=1)}
        fields = [PartitionField(ids["tenant_id"], 1000, IdentityTransform(), "tenant_id")]
        if self.partition_by_day:
            fields.append(PartitionField(ids["created_at"], 1001, DayTransform(), "created_day"))
        return PartitionSpec(*fields)


def _table(name: str, datasets: tuple[str, ...], columns: list[tuple[str, IcebergType]], **kwargs) -> TableDef:
    base = [("id", S), ("tenant_id", S), ("created_at", T)]
    return TableDef(name, datasets, tuple(base + columns + _META), **kwargs)


AI_TRACES = _table(
    "ai_traces",
    ("ai_traces",),
    [
        ("activity_id", S), ("conversation_id", S), ("run_id", S), ("task_id", S), ("use_case_id", S),
        ("source", S), ("model", S), ("response_model", S), ("prompt_message_count", L),
        # JSON: the OpenAI chat messages (redacted), the tools offered, the sampling settings.
        ("messages_json", S), ("tools_json", S), ("settings_json", S),
        ("completion", S),
        ("input_tokens", L), ("output_tokens", L), ("total_tokens", L), ("latency_ms", L),
        ("status", S), ("error_type", S), ("error", S),
    ],
)  # fmt: skip

FEEDBACK = _table(
    "feedback",
    ("feedback",),
    [
        ("kind", S), ("value", S), ("reason", S), ("conversation_id", S), ("message_id", S), ("run_id", S),
        ("actor_type", S), ("actor_id", S),
    ],
)  # fmt: skip

MESSAGE_LINKS = _table(
    "message_links",
    ("ai_message_links",),
    [("conversation_id", S), ("message_id", S), ("run_id", S)],
)

_CONSENT_COLUMNS = [
    ("ai_training_data_sharing", B), ("terms_version", S), ("changed_at", T),
    ("workspace_deleted_at", T), ("current_terms_version", S),
]  # fmt: skip

CONSENT_SNAPSHOTS = _table("consent_snapshots", ("governance/consent_snapshots",), _CONSENT_COLUMNS)
CONSENT_CHANGES = _table("consent_changes", ("governance/consent_changes",), _CONSENT_COLUMNS)

DELETIONS = _table(
    "deletions",
    ("governance/deletions",),
    # conversation_ids: JSON array of ids.
    [("scope", S), ("contact_id", S), ("conversation_ids", S)],
)

_ENTITY = [("row_id", S), ("updated_at", T)]

CONVERSATIONS = _table(
    "conversations",
    ("entities/conversations",),
    _ENTITY
    + [
        ("conversation_id", S), ("channel_account_id", S), ("assigned_to_employee_id", S), ("created", T),
        ("last_activity_at", T), ("is_group", B), ("ai_muted", B), ("needs_human_since", T),
        ("handoff_reason", S), ("is_spam", B), ("is_deleted", B), ("ai_history_start_at", T),
        # JSON array of contact ids taking part as customers.
        ("contact_ids", S),
    ],
    key="row_id",
    partition_by_day=False,
)  # fmt: skip

MESSAGES = _table(
    "messages",
    ("entities/messages",),
    _ENTITY
    + [
        ("message_id", S), ("conversation_id", S), ("parent_message_id", S), ("channel", S), ("provider", S),
        ("direction", S), ("message_type", S), ("status", S), ("sender_type", S), ("sender_id", S),
        ("subject", S), ("text", S), ("is_deleted", B), ("error_code", S), ("created", T), ("sent_at", T),
        ("received_at", T), ("delivered_at", T),
    ],
    key="row_id",
    partition_by_day=False,
)  # fmt: skip

AI_ACTIVITIES = _table(
    "ai_activities",
    ("entities/ai_activities",),
    _ENTITY
    + [
        ("activity_id", S), ("conversation_id", S), ("task_id", S), ("employee_id", S), ("run_id", S),
        ("model", S), ("plugin", S), ("function", S), ("access_mode", S), ("status", S), ("triggered_by", S),
        ("input_tokens", L), ("output_tokens", L), ("total_tokens", L), ("error", S),
    ],
    key="row_id",
    partition_by_day=False,
)  # fmt: skip

TABLES: dict[str, TableDef] = {
    table.name: table
    for table in (
        AI_TRACES,
        FEEDBACK,
        MESSAGE_LINKS,
        CONSENT_SNAPSHOTS,
        CONSENT_CHANGES,
        DELETIONS,
        CONVERSATIONS,
        MESSAGES,
        AI_ACTIVITIES,
    )
}

TABLE_BY_DATASET: dict[str, TableDef] = {dataset: table for table in TABLES.values() for dataset in table.datasets}

# Which bronze objects are in silver. Not tenant data, so not partitioned.
INGESTED_OBJECTS_NAME = "ingested_objects"
INGESTED_OBJECTS_COLUMNS: tuple[tuple[str, IcebergType], ...] = (
    ("key", S), ("dataset", S), ("size", L), ("lines", L), ("rows", L), ("redaction_version", L), ("ingested_at", T),
)  # fmt: skip


def ingested_objects_schema() -> Schema:
    return Schema(
        *(
            NestedField(field_id=index, name=name, field_type=type_, required=False)
            for index, (name, type_) in enumerate(INGESTED_OBJECTS_COLUMNS, start=1)
        )
    )


def ensure_tables(catalog: Catalog) -> None:
    catalog.create_namespace_if_not_exists(SILVER)
    for table in TABLES.values():
        catalog.create_table_if_not_exists(
            table.full_name, schema=table.iceberg_schema(), partition_spec=table.partition_spec()
        )
    catalog.create_table_if_not_exists(f"{SILVER}.{INGESTED_OBJECTS_NAME}", schema=ingested_objects_schema())


def load(catalog: Catalog, name: str) -> Table:
    return catalog.load_table(f"{SILVER}.{name}")


def drop_if_exists(catalog: Catalog, name: str) -> None:
    try:
        catalog.purge_table(f"{SILVER}.{name}")
    except NoSuchTableError:
        pass
