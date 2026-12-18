"""Consent and deletion rules (ShahAgent-BE docs/ai-data-lake.md §7), in one place for every gold builder.

- A workspace's consent is its latest snapshot, overridden by any consent change written after it.
- A workspace is **eligible** for gold only when sharing is on, it agreed to the current terms
  version (from the snapshot's ``current_terms_version``), and it isn't deleted.
- A deleted workspace is excluded at once. Its silver rows (and, on request, its bronze objects)
  are purged once it has stayed deleted for 30 days.
- A contact ``deletion.v1`` removes the contact's conversations from every silver table.

Deletions are re-applied after every ingest, so a silver rebuild from bronze can't bring data back.
Output names workspaces by a short hash and reports counts only.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from pyiceberg.catalog import Catalog
from pyiceberg.expressions import And, BooleanExpression, EqualTo, In

from lake.silver import tables
from lake.storage import DATASETS, BronzeStore

PURGE_AFTER = timedelta(days=30)

# Silver tables that hold conversation data, by the column that names the conversation.
CONVERSATION_TABLES = ("ai_traces", "feedback", "message_links", "conversations", "messages", "ai_activities")
# Purged with a workspace. Consent and deletion records stay: they hold only ids and flags.
WORKSPACE_DATA_TABLES = CONVERSATION_TABLES

_IN_CHUNK = 500


def tenant_hash(tenant_id: str) -> str:
    return hashlib.sha256(tenant_id.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class WorkspaceStatus:
    tenant_id: str
    sharing: bool
    terms_version: str | None
    deleted_at: datetime | None
    eligible: bool
    # eligible | sharing_off | outdated_terms | unknown_current_terms | deleted
    reason: str
    purge_due: bool


@dataclass(frozen=True)
class Governance:
    current_terms_version: str | None
    workspaces: dict[str, WorkspaceStatus]

    @property
    def eligible_tenants(self) -> frozenset[str]:
        return frozenset(tenant for tenant, status in self.workspaces.items() if status.eligible)

    @property
    def purge_due_tenants(self) -> frozenset[str]:
        return frozenset(tenant for tenant, status in self.workspaces.items() if status.purge_due)


def resolve(catalog: Catalog, now: datetime | None = None, fallback_terms_version: str | None = None) -> Governance:
    """Every known workspace's consent state. ``fallback_terms_version`` is used only when no
    snapshot carries ``current_terms_version`` (snapshots written before the backend added it)."""
    now = now or datetime.now(UTC)
    tables.ensure_tables(catalog)
    snapshots = tables.load(catalog, "consent_snapshots").scan().to_arrow().to_pylist()
    changes = tables.load(catalog, "consent_changes").scan().to_arrow().to_pylist()

    latest_snapshot: dict[str, dict] = {}
    for row in snapshots:
        tenant = row["tenant_id"]
        if tenant not in latest_snapshot or (row["created_at"], row["id"]) > (
            latest_snapshot[tenant]["created_at"],
            latest_snapshot[tenant]["id"],
        ):
            latest_snapshot[tenant] = row

    newest = max(snapshots, key=lambda row: (row["created_at"], row["id"]), default=None)
    current_terms = (newest or {}).get("current_terms_version") or fallback_terms_version

    latest_change: dict[str, dict] = {}
    for row in changes:
        tenant = row["tenant_id"]
        snapshot = latest_snapshot.get(tenant)
        if snapshot and row["created_at"] <= snapshot["created_at"]:
            continue  # already reflected in the snapshot
        if tenant not in latest_change or (row["created_at"], row["id"]) > (
            latest_change[tenant]["created_at"],
            latest_change[tenant]["id"],
        ):
            latest_change[tenant] = row

    workspaces: dict[str, WorkspaceStatus] = {}
    for tenant in set(latest_snapshot) | set(latest_change):
        snapshot = latest_snapshot.get(tenant)
        state = latest_change.get(tenant) or snapshot
        assert state is not None
        sharing = bool(state["ai_training_data_sharing"])
        terms = state["terms_version"]
        deleted_at = snapshot["workspace_deleted_at"] if snapshot else None

        if deleted_at is not None:
            reason = "deleted"
        elif not sharing:
            reason = "sharing_off"
        elif current_terms is None:
            reason = "unknown_current_terms"
        elif terms != current_terms:
            reason = "outdated_terms"
        else:
            reason = "eligible"
        workspaces[tenant] = WorkspaceStatus(
            tenant_id=tenant,
            sharing=sharing,
            terms_version=terms,
            deleted_at=deleted_at,
            eligible=reason == "eligible",
            reason=reason,
            purge_due=deleted_at is not None and now - deleted_at >= PURGE_AFTER,
        )
    return Governance(current_terms, workspaces)


@dataclass
class DeletionReport:
    contact_deletions: int = 0
    rows_deleted: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    workspaces_purged: list[str] = field(default_factory=list)  # hashed ids
    bronze_objects: int = 0  # found (and deleted when confirmed) for purged workspaces
    bronze_deleted: bool = False


def apply_deletions(
    catalog: Catalog,
    store: BronzeStore | None = None,
    *,
    now: datetime | None = None,
    purge_bronze: bool = False,
    fallback_terms_version: str | None = None,
) -> DeletionReport:
    """Applies every contact deletion and purges workspaces deleted 30+ days ago. Idempotent.

    Bronze objects of purged workspaces are only counted unless ``purge_bronze`` is set.
    """
    report = DeletionReport()
    tables.ensure_tables(catalog)

    by_tenant: dict[str, set[str]] = defaultdict(set)
    for row in tables.load(catalog, "deletions").scan().to_arrow().to_pylist():
        if row["scope"] != "contact":
            continue
        report.contact_deletions += 1
        by_tenant[row["tenant_id"]].update(json.loads(row["conversation_ids"] or "[]"))

    for tenant_id, conversation_ids in by_tenant.items():
        ids = sorted(item.lower() for item in conversation_ids)
        for name in CONVERSATION_TABLES:
            for chunk in _chunks(ids, _IN_CHUNK):
                report.rows_deleted[name] += _delete(
                    catalog, name, And(EqualTo("tenant_id", tenant_id), In("conversation_id", chunk))
                )

    governance = resolve(catalog, now, fallback_terms_version)
    for tenant_id in sorted(governance.purge_due_tenants):
        for name in WORKSPACE_DATA_TABLES:
            report.rows_deleted[name] += _delete(catalog, name, EqualTo("tenant_id", tenant_id))
        report.workspaces_purged.append(tenant_hash(tenant_id))

        if store is not None:
            keys = [
                obj.key
                for dataset in DATASETS
                for obj in store.list_objects(dataset)
                if obj.tenant_id is not None and str(obj.tenant_id) == tenant_id
            ]
            report.bronze_objects += len(keys)
            if purge_bronze and keys:
                store.delete(keys)
                markers = tables.load(catalog, tables.INGESTED_OBJECTS_NAME)
                for chunk in _chunks(keys, _IN_CHUNK):
                    markers.delete(In("key", chunk))
                report.bronze_deleted = True
    return report


def _delete(catalog: Catalog, name: str, row_filter: BooleanExpression) -> int:
    table = tables.load(catalog, name)
    count = table.scan(row_filter=row_filter, selected_fields=("id",)).count()
    if count:
        table.delete(row_filter)
    return count


def _chunks(items: list[str], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]
