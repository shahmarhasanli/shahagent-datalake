"""Reading bronze as the backend writes it, and `lake doctor`."""

from datetime import UTC, date, timedelta
from uuid import UUID

import pytest
from typer.testing import CliRunner

from lake import doctor
from lake.cli import app
from lake.config import Settings
from lake.schemas import AiTraceV1, ConversationV1, ParseFailure, parse_line
from lake.storage import parse_key
from tests import bronze_factory as bf
from tests.conftest import NOW

TENANT = bf.new_id()
CONVERSATION = bf.new_id()


def write_one_of_each(bronze: bf.BronzeWriter) -> None:
    day = "2026-12-17"
    at = NOW - timedelta(days=1)
    run = bf.new_id()
    message = bf.new_id()
    bronze.write("ai_traces", [bf.trace(TENANT, conversation_id=CONVERSATION, run_id=run, at=at)], day, TENANT)
    bronze.write(
        "feedback",
        [bf.feedback(TENANT, "thumbs", "up", at=at, message_id=message, conversation_id=CONVERSATION)],
        day,
        TENANT,
    )
    bronze.write("ai_message_links", [bf.message_link(TENANT, CONVERSATION, message, run, at=at)], day, TENANT)
    bronze.write(
        "governance/consent_snapshots",
        [bf.consent(TENANT, sharing=True, terms_version="2026-12", at=at, snapshot=True)],
        day,
    )
    bronze.write(
        "governance/consent_changes", [bf.consent(TENANT, sharing=True, terms_version="2026-12", at=at)], day, TENANT
    )
    bronze.write("governance/deletions", [bf.contact_deletion(TENANT, bf.new_id(), [CONVERSATION], at=at)], day, TENANT)
    bronze.write("entities/conversations", [bf.conversation(TENANT, CONVERSATION, updated_at=at)], day, TENANT)
    bronze.write("entities/messages", [bf.message(TENANT, CONVERSATION, updated_at=at, text="Salam")], day, TENANT)
    bronze.write("entities/ai_activities", [bf.ai_activity(TENANT, created_at=at, run_id=run)], day, TENANT)


def test_every_backend_schema_parses_and_doctor_is_clean(bronze, store):
    write_one_of_each(bronze)

    reports = doctor.check(store)

    assert all(report.ok for report in reports)
    assert {report.dataset: report.valid for report in reports} == {
        "ai_traces": 1,
        "feedback": 1,
        "ai_message_links": 1,
        "governance/consent_snapshots": 1,
        "governance/consent_changes": 1,
        "governance/deletions": 1,
        "entities/conversations": 1,
        "entities/messages": 1,
        "entities/ai_activities": 1,
    }


def test_bad_lines_are_counted_by_reason_not_raised(bronze, store):
    good = bf.trace(TENANT, at=NOW)
    missing_status = {key: value for key, value in bf.trace(TENANT, at=NOW).items() if key != "status"}
    bronze.write(
        "ai_traces",
        [good, missing_status, {**good, "schema": "ai_trace.v9"}, bf.feedback(TENANT, "thumbs", "up", at=NOW)],
        "2026-12-18",
        TENANT,
        raw=[b"{not json"],
    )

    report = doctor.check(store, datasets=("ai_traces",))[0]

    assert report.lines == 5
    assert report.valid == 1
    assert report.failures == {"invalid_fields": 1, "unknown_schema": 1, "wrong_dataset": 1, "invalid_json": 1}
    assert report.unknown_schemas == {"ai_trace.v9": 1}
    assert not report.ok


def test_a_record_in_another_tenants_partition_is_flagged(bronze, store):
    bronze.write("feedback", [bf.feedback(bf.new_id(), "thumbs", "up", at=NOW)], "2026-12-18", TENANT)

    report = doctor.check(store, datasets=("feedback",))[0]

    assert report.tenant_mismatches == 1
    assert report.valid == 0


def test_since_skips_older_days(bronze, store):
    bronze.write("ai_traces", [bf.trace(TENANT, at=NOW - timedelta(days=3))], "2026-12-15", TENANT)
    bronze.write("ai_traces", [bf.trace(TENANT, at=NOW)], "2026-12-18", TENANT)

    report = doctor.check(store, since=date(2026, 12, 17), datasets=("ai_traces",))[0]

    assert report.objects == 1
    assert report.first_day == report.last_day == date(2026, 12, 18)


@pytest.mark.parametrize(
    ("key", "dataset", "tenant"),
    [
        (
            f"bronze/ai_traces/tenant_id={TENANT}/dt=2026-12-18/part-20261218T101500123Z-0f2c.jsonl.gz",
            "ai_traces",
            TENANT,
        ),
        (
            "bronze/governance/consent_snapshots/dt=2026-12-18/consent-20261218T020000000Z.jsonl.gz",
            "governance/consent_snapshots",
            None,
        ),
        (
            f"bronze/entities/messages/tenant_id={TENANT}/dt=2026-12-17/part-20261218T020000000Z-0001.jsonl.gz",
            "entities/messages",
            TENANT,
        ),
    ],
)
def test_backend_key_layout_is_understood(key, dataset, tenant):
    parsed = parse_key(key, 10)

    assert parsed is not None
    assert parsed.dataset == dataset
    assert parsed.tenant_id == (UUID(tenant) if tenant else None)


@pytest.mark.parametrize(
    "key",
    [
        "bronze/ai_traces/tenant_id=x/dt=2026-12-18/part-1.jsonl.gz",
        "bronze/unknown/dt=2026-12-18/part-1.jsonl.gz",
        "bronze/ai_traces/tenant_id=00000000-0000-0000-0000-000000000000/dt=2026-13-40/part-1.jsonl.gz",
        "bronze/ai_traces/notes.txt",
    ],
)
def test_keys_outside_the_layout_are_ignored(key):
    assert parse_key(key) is None


def test_times_without_offset_are_read_as_utc():
    record = parse_line(bf.json_line(bf.conversation(TENANT, CONVERSATION, updated_at=NOW)))

    assert isinstance(record, ConversationV1)
    assert record.updated_at.tzinfo is UTC
    assert record.updated_at == NOW


def test_new_backend_fields_do_not_break_parsing():
    record = parse_line(bf.json_line({**bf.trace(TENANT, at=NOW), "locale": "az"}))

    assert isinstance(record, AiTraceV1)
    assert record.model_extra == {"locale": "az"}


def test_unknown_schema_reason_never_includes_content():
    with pytest.raises(ParseFailure) as error:
        parse_line(b'{"schema":"secret.v1","text":"+994501234567"}')

    assert "+994" not in str(error.value)


def test_doctor_command_exits_1_on_bad_data(settings: Settings, bronze, monkeypatch):
    bronze.write("ai_traces", [], "2026-12-18", TENANT, raw=[b"{not json"])
    monkeypatch.setenv("LAKE_MODE", "local")
    monkeypatch.setenv("LAKE_LOCAL_ROOT", str(settings.local_root))
    from lake.config import get_settings

    get_settings.cache_clear()
    result = CliRunner().invoke(app, ["doctor"])
    get_settings.cache_clear()

    assert result.exit_code == 1
    assert "invalid_json: 1" in result.output


def test_gold_goes_to_its_own_bucket_only_when_one_is_set():
    from lake.storage import open_gold_store, open_store

    r2 = {
        "mode": "r2",
        "r2_account_id": "acc",
        "r2_bucket": "lake",
        "r2_access_key_id": "id",
        "r2_secret_access_key": "secret",
        "catalog_uri": "https://catalog.example",
        "catalog_warehouse": "wh",
        "catalog_token": "token",
        "redaction_key": "key",
    }

    assert open_gold_store(Settings(**r2, gold_bucket="lake-gold"))._root == "lake-gold"
    assert open_gold_store(Settings(**r2))._root == open_store(Settings(**r2))._root == "lake"


def test_a_training_machine_needs_only_the_gold_token_and_never_opens_the_lake():
    from lake.storage import open_gold_store, open_store

    gold_only = Settings(
        mode="r2", gold_only=True, r2_account_id="acc", r2_access_key_id="id", r2_secret_access_key="secret",
        gold_bucket="lake-gold",
    )  # fmt: skip

    assert open_gold_store(gold_only)._root == "lake-gold"
    with pytest.raises(PermissionError):
        open_store(gold_only)
    with pytest.raises(ValueError, match="LAKE_GOLD_BUCKET"):
        Settings(mode="r2", gold_only=True, r2_account_id="acc", r2_access_key_id="id", r2_secret_access_key="s")
