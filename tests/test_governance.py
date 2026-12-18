"""Consent and deletion rules (backend doc §7): one test or more per rule."""

from datetime import timedelta

import pytest
from typer.testing import CliRunner

from lake.catalog import open_catalog
from lake.cli import app
from lake.governance import apply_deletions, resolve
from lake.silver import tables
from lake.silver.ingest import ingest, rebuild
from lake.silver.redact import Redactor
from tests import bronze_factory as bf
from tests.conftest import NOW

TERMS = "2026-12"
DAY = "2026-12-17"
AT = NOW - timedelta(days=1)


@pytest.fixture(scope="session")
def redactor() -> Redactor:
    return Redactor(b"test-key")


@pytest.fixture
def catalog(settings):
    return open_catalog(settings)


def snapshot(bronze, *lines, day: str = DAY) -> None:
    bronze.write("governance/consent_snapshots", list(lines), day)


def snap(tenant: str, *, sharing=True, terms=TERMS, at=AT, deleted_at=None, current=TERMS) -> dict:
    return bf.consent(
        tenant, sharing=sharing, terms_version=terms, at=at, snapshot=True, deleted_at=deleted_at,
        current_terms_version=current,
    )  # fmt: skip


def status(catalog, tenant: str, **kwargs):
    return resolve(catalog, now=NOW, **kwargs).workspaces[tenant]


def count(catalog, name: str, tenant: str | None = None) -> int:
    rows = tables.load(catalog, name).scan().to_arrow().to_pylist()
    return sum(1 for row in rows if tenant is None or row["tenant_id"] == tenant)


# --- consent -------------------------------------------------------------------------------------


def test_sharing_on_the_current_terms_is_eligible(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    snapshot(bronze, snap(tenant))
    ingest(store, catalog, redactor)

    assert status(catalog, tenant).eligible


def test_sharing_on_outdated_terms_is_not_eligible(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    snapshot(bronze, snap(tenant, terms="2026-06"))
    ingest(store, catalog, redactor)

    assert status(catalog, tenant).reason == "outdated_terms"


def test_sharing_off_is_not_eligible(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    snapshot(bronze, snap(tenant, sharing=False, terms=None))
    ingest(store, catalog, redactor)

    assert status(catalog, tenant).reason == "sharing_off"


def test_revoking_after_the_snapshot_is_not_eligible(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    snapshot(bronze, snap(tenant))
    revoke = bf.consent(tenant, sharing=False, terms_version=TERMS, at=AT + timedelta(hours=1))
    bronze.write("governance/consent_changes", [revoke], DAY, tenant)
    ingest(store, catalog, redactor)

    assert status(catalog, tenant).reason == "sharing_off"


def test_a_change_older_than_the_snapshot_is_already_in_it(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    old_revoke = bf.consent(tenant, sharing=False, terms_version=None, at=AT - timedelta(days=2))
    bronze.write("governance/consent_changes", [old_revoke], "2026-12-15", tenant)
    snapshot(bronze, snap(tenant))
    ingest(store, catalog, redactor)

    assert status(catalog, tenant).eligible


def test_opting_in_after_the_snapshot_is_eligible(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    snapshot(bronze, snap(tenant, sharing=False, terms=None))
    bronze.write(
        "governance/consent_changes",
        [bf.consent(tenant, sharing=True, terms_version=TERMS, at=AT + timedelta(hours=1))],
        DAY,
        tenant,
    )
    ingest(store, catalog, redactor)

    assert status(catalog, tenant).eligible


def test_without_a_known_current_terms_version_nobody_is_eligible(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    snapshot(bronze, snap(tenant, current=None))  # written before the backend added the field
    ingest(store, catalog, redactor)

    assert status(catalog, tenant).reason == "unknown_current_terms"
    assert status(catalog, tenant, fallback_terms_version=TERMS).eligible


def test_the_newest_snapshot_sets_the_current_terms_version(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    snapshot(bronze, snap(tenant, at=AT - timedelta(days=1)), day="2026-12-16")
    snapshot(bronze, snap(tenant, at=AT, current="2027-03"))
    ingest(store, catalog, redactor)

    assert status(catalog, tenant).reason == "outdated_terms"


# --- workspace deletion --------------------------------------------------------------------------


def _workspace_with_data(bronze, tenant: str, deleted_at) -> str:
    conversation = bf.new_id()
    snapshot(bronze, snap(tenant, deleted_at=deleted_at))
    bronze.write("ai_traces", [bf.trace(tenant, conversation_id=conversation, at=AT)], DAY, tenant)
    bronze.write("entities/messages", [bf.message(tenant, conversation, updated_at=AT, text="Salam")], DAY, tenant)
    return conversation


def test_a_deleted_workspace_is_excluded_at_once_but_kept_until_30_days(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    _workspace_with_data(bronze, tenant, deleted_at=NOW - timedelta(days=29))
    ingest(store, catalog, redactor)

    report = apply_deletions(catalog, store, now=NOW)

    assert status(catalog, tenant).reason == "deleted"
    assert not status(catalog, tenant).purge_due
    assert report.workspaces_purged == []
    assert count(catalog, "ai_traces", tenant) == 1


def test_a_workspace_deleted_30_days_ago_is_purged_from_silver_only(bronze, store, catalog, redactor):
    tenant, other = bf.new_id(), bf.new_id()
    _workspace_with_data(bronze, tenant, deleted_at=NOW - timedelta(days=30))
    _workspace_with_data(bronze, other, deleted_at=None)
    ingest(store, catalog, redactor)

    report = apply_deletions(catalog, store, now=NOW)

    assert len(report.workspaces_purged) == 1
    assert count(catalog, "ai_traces", tenant) == 0
    assert count(catalog, "messages", tenant) == 0
    assert count(catalog, "ai_traces", other) == 1
    assert count(catalog, "messages", other) == 1
    assert report.bronze_objects == 2
    assert not report.bronze_deleted
    assert len(store.list_objects("ai_traces")) == 2


def test_purging_bronze_deletes_only_that_workspaces_objects(bronze, store, catalog, redactor):
    tenant, other = bf.new_id(), bf.new_id()
    _workspace_with_data(bronze, tenant, deleted_at=NOW - timedelta(days=31))
    _workspace_with_data(bronze, other, deleted_at=None)
    ingest(store, catalog, redactor)

    report = apply_deletions(catalog, store, now=NOW, purge_bronze=True)

    assert report.bronze_deleted
    remaining = store.list_objects("ai_traces") + store.list_objects("entities/messages")
    assert {str(obj.tenant_id) for obj in remaining} == {other}
    # A rebuild can't bring the purged workspace back.
    rebuild(store, catalog, redactor, ["ai_traces", "messages"])
    assert count(catalog, "ai_traces", tenant) == 0


def test_purge_bronze_without_confirm_deletes_nothing(settings, bronze, monkeypatch):
    tenant = bf.new_id()
    _workspace_with_data(bronze, tenant, deleted_at=NOW - timedelta(days=60))
    monkeypatch.setenv("LAKE_LOCAL_ROOT", str(settings.local_root))
    from lake.config import get_settings

    get_settings.cache_clear()
    runner = CliRunner()
    runner.invoke(app, ["ingest"])
    result = runner.invoke(app, ["apply-deletions", "--purge-bronze"])
    get_settings.cache_clear()

    assert result.exit_code == 2
    assert "2 bronze objects" in result.output
    assert tenant not in result.output  # hashed ids only
    from lake.storage import open_store

    assert len(open_store(settings).list_objects("ai_traces")) == 1


# --- contact deletion ----------------------------------------------------------------------------


def test_a_contact_deletion_removes_its_conversations_from_every_silver_table(bronze, store, catalog, redactor):
    tenant, contact = bf.new_id(), bf.new_id()
    deleted_conversation, kept_conversation, run, message_id = bf.new_id(), bf.new_id(), bf.new_id(), bf.new_id()
    for conversation in (deleted_conversation, kept_conversation):
        bronze.write(
            "ai_traces",
            [
                bf.trace(
                    tenant,
                    conversation_id=conversation,
                    run_id=run if conversation == deleted_conversation else None,
                    at=AT,
                )
            ],
            DAY,
            tenant,
        )
        bronze.write(
            "feedback", [bf.feedback(tenant, "thumbs", "up", at=AT, conversation_id=conversation)], DAY, tenant
        )
        bronze.write(
            "entities/conversations",
            [bf.conversation(tenant, conversation, updated_at=AT, contact_ids=[contact])],
            DAY,
            tenant,
        )
        bronze.write("entities/messages", [bf.message(tenant, conversation, updated_at=AT, text="Salam")], DAY, tenant)
        bronze.write(
            "entities/ai_activities", [bf.ai_activity(tenant, created_at=AT, conversation_id=conversation)], DAY, tenant
        )
    bronze.write(
        "ai_message_links", [bf.message_link(tenant, deleted_conversation, message_id, run, at=AT)], DAY, tenant
    )
    bronze.write(
        "governance/deletions",
        [bf.contact_deletion(tenant, contact, [deleted_conversation], at=NOW)],
        "2026-12-18",
        tenant,
    )
    ingest(store, catalog, redactor)

    report = apply_deletions(catalog, store, now=NOW)

    assert report.contact_deletions == 1
    for name in ("ai_traces", "feedback", "conversations", "messages", "ai_activities"):
        conversations = {row["conversation_id"] for row in tables.load(catalog, name).scan().to_arrow().to_pylist()}
        assert conversations == {kept_conversation}, name
    assert count(catalog, "message_links") == 0


def test_a_contact_deletion_never_touches_another_workspace(bronze, store, catalog, redactor):
    tenant_a, tenant_b, shared_conversation = bf.new_id(), bf.new_id(), bf.new_id()
    for tenant in (tenant_a, tenant_b):
        bronze.write(
            "entities/messages", [bf.message(tenant, shared_conversation, updated_at=AT, text="Salam")], DAY, tenant
        )
    bronze.write(
        "governance/deletions",
        [bf.contact_deletion(tenant_a, bf.new_id(), [shared_conversation], at=NOW)],
        DAY,
        tenant_a,
    )
    ingest(store, catalog, redactor)

    apply_deletions(catalog, store, now=NOW)

    assert count(catalog, "messages", tenant_a) == 0
    assert count(catalog, "messages", tenant_b) == 1


def test_deletions_hold_after_silver_is_rebuilt_from_bronze(bronze, store, catalog, redactor):
    tenant, conversation = bf.new_id(), bf.new_id()
    bronze.write("entities/messages", [bf.message(tenant, conversation, updated_at=AT, text="Salam")], DAY, tenant)
    bronze.write(
        "governance/deletions", [bf.contact_deletion(tenant, bf.new_id(), [conversation], at=NOW)], DAY, tenant
    )
    ingest(store, catalog, redactor)
    apply_deletions(catalog, store, now=NOW)

    rebuild(store, catalog, redactor, ["messages"])
    apply_deletions(catalog, store, now=NOW)

    assert count(catalog, "messages") == 0
