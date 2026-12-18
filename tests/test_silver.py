"""Bronze -> silver: incremental ingest, latest versions, personal-detail removal."""

import json
from datetime import timedelta

import pytest

from lake.catalog import open_catalog, silver_duckdb
from lake.silver import ingest as ingest_module
from lake.silver import tables
from lake.silver.ingest import ingest, rebuild
from lake.silver.redact import Redactor
from tests import bronze_factory as bf
from tests.conftest import NOW

DAY = "2026-12-17"
AT = NOW - timedelta(days=1)

# Personal details planted in the fixtures. None may appear in silver.
RAW = {
    "phone_intl": "+994 50 123 45 67",
    "phone_local": "050 123 45 67",
    "phone_tr": "0532 123 45 67",
    "email": "elvin.m@gmail.com",
    "iban": "AZ21NABZ00000000137010001944",
    "card": "4111 1111 1111 1111",
    "fin": "5ZK3H9P",
    "passport": "AA1234567",
    "ip": "192.168.1.10",
    "url_token": "token=abc123secret",
    "name_az": "Elvin Məmmədov",
    "name_az2": "Nigar Həsənova",
    "name_tr": "Ayşe Yılmaz",
    "name_en": "John Smith",
}


@pytest.fixture(scope="session")
def redactor() -> Redactor:
    return Redactor(b"test-key")


@pytest.fixture
def catalog(settings):
    return open_catalog(settings)


def rows(catalog, name: str) -> list[dict]:
    return tables.load(catalog, name).scan().to_arrow().to_pylist()


def all_silver_text(catalog) -> str:
    return json.dumps([rows(catalog, name) for name in tables.TABLES], default=str, ensure_ascii=False)


def test_second_ingest_of_the_same_objects_adds_nothing(bronze, store, catalog, redactor):
    tenant, conversation = bf.new_id(), bf.new_id()
    bronze.write("ai_traces", [bf.trace(tenant, conversation_id=conversation, at=AT) for _ in range(3)], DAY, tenant)
    bronze.write("feedback", [bf.feedback(tenant, "thumbs", "up", at=AT, conversation_id=conversation)], DAY, tenant)

    first = ingest(store, catalog, redactor)
    second = ingest(store, catalog, redactor)

    assert first.rows_written == 4
    assert second.rows_written == 0
    assert all(item.objects == 0 for item in second.datasets)
    assert len(rows(catalog, "ai_traces")) == 3


def test_entity_tables_keep_only_the_latest_version(bronze, store, catalog, redactor):
    tenant, conversation, message_id = bf.new_id(), bf.new_id(), bf.new_id()
    newer = bf.message(tenant, conversation, updated_at=AT + timedelta(hours=2), text="edited", message_id=message_id)
    older = bf.message(tenant, conversation, updated_at=AT, text="original", message_id=message_id)
    bronze.write("entities/messages", [newer], DAY, tenant)
    ingest(store, catalog, redactor)
    # An older version that arrives later must not win.
    bronze.write("entities/messages", [older], DAY, tenant)
    ingest(store, catalog, redactor)
    newest = bf.message(tenant, conversation, updated_at=AT + timedelta(hours=5), text="final", message_id=message_id)
    bronze.write("entities/messages", [newest], DAY, tenant)
    ingest(store, catalog, redactor)

    messages = rows(catalog, "messages")

    assert [row["text"] for row in messages] == ["final"]


def test_another_workspace_with_the_same_row_id_is_a_different_row(bronze, store, catalog, redactor):
    tenant_a, tenant_b, shared_row = bf.new_id(), bf.new_id(), bf.new_id()
    bronze.write(
        "entities/messages",
        [bf.message(tenant_a, bf.new_id(), updated_at=AT, text="a", message_id=shared_row)],
        DAY,
        tenant_a,
    )
    ingest(store, catalog, redactor)
    later = bf.message(tenant_b, bf.new_id(), updated_at=AT + timedelta(hours=1), text="b", message_id=shared_row)
    bronze.write("entities/messages", [later], DAY, tenant_b)
    ingest(store, catalog, redactor)

    by_tenant = {row["tenant_id"]: row["text"] for row in rows(catalog, "messages")}

    assert by_tenant == {tenant_a: "a", tenant_b: "b"}


def test_no_planted_personal_detail_reaches_silver(bronze, store, catalog, redactor):
    tenant, conversation, run = bf.new_id(), bf.new_id(), bf.new_id()
    user_az = f"Salam, mən {RAW['name_az']}. Nömrəm {RAW['phone_intl']}, email {RAW['email']}. FİN {RAW['fin']}, vəsiqə {RAW['passport']}."
    user_tr = f"Merhaba, ben {RAW['name_tr']}. Telefonum {RAW['phone_tr']}."
    user_en = f"Hi, this is {RAW['name_en']}. Card {RAW['card']}, IBAN {RAW['iban']}, from {RAW['ip']}."
    system = f"You are the clinic assistant. Customer: {RAW['name_az2']}."
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_az},
        {"role": "user", "content": user_tr},
        {"role": "user", "content": user_en},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "c1", "name": "crm-find_contact", "arguments": json.dumps({"phone": RAW["phone_local"]})}
            ],
        },
        {
            "role": "tool",
            "name": "crm-find_contact",
            "tool_call_id": "c1",
            "content": json.dumps({"name": RAW["name_az"], "email": RAW["email"]}),
        },
    ]
    completion = f"Hörmətli {RAW['name_az']}, ödəniş linki: https://pay.example.az/c?{RAW['url_token']}"
    bronze.write(
        "ai_traces",
        [bf.trace(tenant, conversation_id=conversation, run_id=run, at=AT, messages=messages, completion=completion)],
        DAY,
        tenant,
    )
    bronze.write(
        "feedback",
        [
            bf.feedback(
                tenant,
                "draft_sent",
                f"Salam {RAW['name_az']}, zəng edin {RAW['phone_local']}",
                at=AT,
                conversation_id=conversation,
                run_id=run,
            )
        ],
        DAY,
        tenant,
    )
    bronze.write("entities/messages", [bf.message(tenant, conversation, updated_at=AT, text=user_az)], DAY, tenant)

    report = ingest(store, catalog, redactor)
    silver = all_silver_text(catalog)

    assert report.rows_written == 3
    for label, value in RAW.items():
        assert value not in silver, label
        assert value.replace(" ", "") not in silver.replace(" ", ""), label
    assert "<PHONE_" in silver and "<PERSON_" in silver and "<EMAIL_" in silver
    # Ordinary words stay readable.
    assert "Salam" in silver and "Merhaba" in silver and "ödəniş linki" in silver


def test_a_value_keeps_one_placeholder_within_a_conversation_but_not_across(bronze, store, catalog, redactor):
    tenant, conversation, other = bf.new_id(), bf.new_id(), bf.new_id()
    phone_text = f"Nömrəm {RAW['phone_intl']}"
    bronze.write(
        "ai_traces",
        [bf.trace(tenant, conversation_id=conversation, at=AT, messages=[{"role": "user", "content": phone_text}])],
        DAY,
        tenant,
    )
    # Same number written the local way, in the chat message export.
    bronze.write(
        "entities/messages",
        [
            bf.message(tenant, conversation, updated_at=AT, text=f"Zəng: {RAW['phone_local']}"),
            bf.message(tenant, other, updated_at=AT, text=phone_text),
        ],
        DAY,
        tenant,
    )

    ingest(store, catalog, redactor)
    trace_messages = json.loads(rows(catalog, "ai_traces")[0]["messages_json"])
    texts = {row["conversation_id"]: row["text"] for row in rows(catalog, "messages")}

    placeholder = trace_messages[0]["content"].removeprefix("Nömrəm ")
    assert placeholder.startswith("<PHONE_")
    assert texts[conversation] == f"Zəng: {placeholder}"
    assert placeholder not in texts[other]


def test_an_object_with_an_unknown_schema_is_retried_without_doubling_its_good_lines(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    bronze.write(
        "ai_traces", [bf.trace(tenant, at=AT), {**bf.trace(tenant, at=AT), "schema": "ai_trace.v2"}], DAY, tenant
    )

    first = ingest(store, catalog, redactor)
    second = ingest(store, catalog, redactor)

    assert first.datasets[0].objects_to_retry == 1
    assert first.datasets[0].skipped == {"unknown_schema": 1}
    assert second.datasets[0].objects == 1  # tried again
    assert len(rows(catalog, "ai_traces")) == 1


def test_a_record_outside_its_tenant_partition_is_skipped(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    bronze.write("feedback", [bf.feedback(bf.new_id(), "thumbs", "up", at=AT)], DAY, tenant)

    report = ingest(store, catalog, redactor)

    assert report.datasets[1].skipped == {"tenant_mismatch": 1}
    assert rows(catalog, "feedback") == []


def test_a_crash_after_writing_rows_does_not_double_them_on_the_next_run(bronze, store, catalog, redactor, monkeypatch):
    tenant, conversation = bf.new_id(), bf.new_id()
    bronze.write("feedback", [bf.feedback(tenant, "thumbs", "up", at=AT)], DAY, tenant)
    bronze.write("entities/messages", [bf.message(tenant, conversation, updated_at=AT, text="Salam")], DAY, tenant)

    def crash(*args, **kwargs):
        raise RuntimeError("crash before marking")

    monkeypatch.setattr(ingest_module, "_mark_ingested", crash)
    with pytest.raises(RuntimeError):
        ingest(store, catalog, redactor)
    monkeypatch.undo()
    ingest(store, catalog, redactor)
    ingest(store, catalog, redactor)

    assert len(rows(catalog, "feedback")) == 1
    assert len(rows(catalog, "messages")) == 1


def test_rebuild_ingests_a_table_again_from_bronze(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    bronze.write("ai_traces", [bf.trace(tenant, at=AT), bf.trace(tenant, at=AT)], DAY, tenant)
    bronze.write("feedback", [bf.feedback(tenant, "thumbs", "up", at=AT)], DAY, tenant)
    ingest(store, catalog, redactor)

    report = rebuild(store, catalog, redactor, ["ai_traces"])

    assert report.rows_written == 2
    assert len(rows(catalog, "ai_traces")) == 2
    assert len(rows(catalog, "feedback")) == 1


def test_duckdb_can_query_silver(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    bronze.write("ai_traces", [bf.trace(tenant, at=AT), bf.trace(tenant, at=AT, status="Failed")], DAY, tenant)
    ingest(store, catalog, redactor)

    connection = silver_duckdb(catalog, ["ai_traces"])

    assert connection.execute("select status, count(*) from ai_traces group by 1 order by 1").fetchall() == [
        ("Failed", 1),
        ("Succeeded", 1),
    ]
