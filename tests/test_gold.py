"""Gold datasets: consent, labels, DPO pairs, holdout, dedupe, per-workspace cap, versioned output."""

import json
import re
from datetime import timedelta

import pytest

from lake.catalog import open_catalog
from lake.gold.build import build, load_config
from lake.gold.select import in_holdout
from lake.governance import tenant_hash
from lake.silver.ingest import ingest
from lake.silver.redact import Redactor
from tests import bronze_factory as bf
from tests.conftest import NOW

DAY = "2026-12-17"
AT = NOW - timedelta(days=1)
TERMS = "2026-12"


@pytest.fixture(scope="session")
def redactor() -> Redactor:
    return Redactor(b"test-key")


@pytest.fixture
def catalog(settings):
    return open_catalog(settings)


@pytest.fixture
def config():
    return load_config()


class Lake:
    """Writes realistic bronze for one or more workspaces, then ingests it."""

    def __init__(self, bronze, store, catalog, redactor):
        self.bronze, self.store, self.catalog, self.redactor = bronze, store, catalog, redactor
        self.snapshot_lines: list[dict] = []
        self.employee = bf.new_id()
        self._n = 0

    def workspace(self, *, sharing=True, terms=TERMS) -> str:
        tenant = bf.new_id()
        self.snapshot_lines.append(
            bf.consent(tenant, sharing=sharing, terms_version=terms, at=AT, snapshot=True, current_terms_version=TERMS)
        )
        return tenant

    def reply(self, tenant, *, conversation=None, user=None, answer=None, sent_by_ai=True, tools=False,
              at=None) -> dict:  # fmt: skip
        self._n += 1
        conversation = conversation or bf.new_id()
        run, message = bf.new_id(), bf.new_id()
        at = at or AT + timedelta(minutes=self._n)
        user = user or f"Sual nömrə {self._n}: sabah saat {self._n % 12 + 1}-də qəbul var? Kod {self._n * 7919}."
        answer = answer or f"Bəli, sabah saat {self._n % 12 + 1}-də yer var. Sifariş {self._n * 104729}."
        messages = [{"role": "system", "content": "You are the clinic assistant."}, {"role": "user", "content": user}]
        tool_defs = None
        if tools:
            messages += [
                {"role": "assistant", "tool_calls": [{"id": f"c{self._n}", "name": "booking-find_slots", "arguments": '{"day":"tomorrow"}'}]},
                {"role": "tool", "name": "booking-find_slots", "tool_call_id": f"c{self._n}", "content": '["10:00","11:00"]'},
            ]  # fmt: skip
            tool_defs = [{"name": "booking-find_slots", "description": "Free slots", "parameters": {"type": "object"}}]
        self.bronze.write("ai_traces", [bf.trace(tenant, conversation_id=conversation, run_id=run, at=at, messages=messages,
                                                 completion=answer, tools=tool_defs)], DAY, tenant)  # fmt: skip
        if sent_by_ai:
            self.bronze.write(
                "ai_message_links", [bf.message_link(tenant, conversation, message, run, at=at)], DAY, tenant
            )
        return {"tenant": tenant, "conversation": conversation, "run": run, "message": message, "at": at,
                "answer": answer, "user": user}  # fmt: skip

    def label(self, reply, kind, value, **kwargs):
        self._n += 1  # each label later than the one before
        record = bf.feedback(reply["tenant"], kind, value, at=reply["at"] + timedelta(seconds=self._n),
                             conversation_id=reply["conversation"], **kwargs)  # fmt: skip
        self.bronze.write("feedback", [record], DAY, reply["tenant"])

    def vote(self, reply, value, employee=None):
        # One employee per test unless named: a vote is replaced or cleared only by the same person.
        self.label(reply, "thumbs", value, message_id=reply["message"], actor_id=employee or self.employee)

    def ingest(self):
        if self.snapshot_lines:
            self.bronze.write("governance/consent_snapshots", self.snapshot_lines, DAY)
            self.snapshot_lines = []
        ingest(self.store, self.catalog, self.redactor)

    def build(self, dataset, config, dry_run=True, **kwargs):
        return build(dataset, self.catalog, self.store, "gold", config=config, dry_run=dry_run, now=NOW, **kwargs)


@pytest.fixture
def lake(bronze, store, catalog, redactor):
    return Lake(bronze, store, catalog, redactor)


def rows(result) -> list[dict]:
    return [record for records in result.files.values() for record in records]


def answers(result) -> set[str]:
    return {record["messages"][-1]["content"] for record in rows(result)}


def test_a_workspace_without_consent_never_reaches_any_dataset(lake, config):
    consented, silent, outdated = (
        lake.workspace(),
        lake.workspace(sharing=False, terms=None),
        lake.workspace(terms="2026-06"),
    )
    for tenant in (consented, silent, outdated):
        good = lake.reply(tenant, tools=True)
        lake.vote(good, "up")
        drafted = lake.reply(tenant, sent_by_ai=False)
        lake.label(drafted, "draft_sent", "Tamamilə fərqli cavab yazdıq, sabah gəlin.", run_id=drafted["run"])
    lake.ingest()

    for dataset in ("sft_chat", "tool_calls", "dpo_pairs", "eval_holdout"):
        tenants = {record["meta"]["tenant"] for record in rows(lake.build(dataset, config | {"holdout_percent": 50}))}
        assert tenants <= {tenant_hash(consented)}, dataset
    assert rows(lake.build("sft_chat", config)) and rows(lake.build("dpo_pairs", config))


def test_sft_keeps_good_replies_and_drops_negative_ones(lake, config):
    tenant = lake.workspace()
    up = lake.reply(tenant)
    lake.vote(up, "up")
    down = lake.reply(tenant)
    lake.vote(down, "down")
    changed_mind = lake.reply(tenant)
    lake.vote(changed_mind, "down")
    lake.vote(changed_mind, "cleared")
    before_handoff = lake.reply(tenant)
    lake.label(before_handoff, "handoff", "Customer asked for a person", reason="ai_chat", actor_type="ai")
    rejected = lake.reply(tenant)
    lake.label(rejected, "tool_action_rejected", "booking-cancel", run_id=rejected["run"])
    unedited = lake.reply(tenant, sent_by_ai=False)
    lake.label(unedited, "draft_sent", unedited["answer"] + "  ", run_id=unedited["run"])
    edited = lake.reply(tenant, sent_by_ai=False)
    lake.label(edited, "draft_sent", "Salam! Sabah saat 10-da gəlin, həkim sizi gözləyəcək.", run_id=edited["run"])
    never_sent = lake.reply(tenant, sent_by_ai=False)
    lake.ingest()

    result = lake.build("sft_chat", config | {"holdout_percent": 0})
    labels = {record["messages"][-1]["content"]: record["meta"]["label_source"] for record in rows(result)}

    assert labels[up["answer"]] == "thumbs_up"
    assert labels[unedited["answer"]] == "draft_unedited"
    assert labels[changed_mind["answer"]] == "sent"
    for excluded in (down, before_handoff, rejected, edited, never_sent):
        assert excluded["answer"] not in labels
    without_unlabelled = config | {"holdout_percent": 0, "datasets": {"sft_chat": {"include_unlabelled": False}}}
    assert changed_mind["answer"] not in answers(lake.build("sft_chat", without_unlabelled))


def test_a_dpo_pair_needs_a_real_edit(lake, config):
    tenant = lake.workspace()
    edited = lake.reply(tenant, sent_by_ai=False)
    staff_text = "Salam! Sabah saat 10-da gəlin, həkim sizi gözləyəcək."
    lake.label(edited, "draft_sent", staff_text, run_id=edited["run"])
    punctuation_only = lake.reply(tenant, sent_by_ai=False)
    lake.label(
        punctuation_only, "draft_sent", punctuation_only["answer"].upper() + "!!", run_id=punctuation_only["run"]
    )
    lake.ingest()

    pairs = rows(lake.build("dpo_pairs", config | {"holdout_percent": 0}))

    assert len(pairs) == 1
    assert pairs[0]["chosen"] == [{"role": "assistant", "content": staff_text}]
    assert pairs[0]["rejected"][0]["content"] == edited["answer"]
    assert pairs[0]["prompt"][-1]["role"] == "user"
    assert pairs[0]["meta"]["label_source"] == "draft_edit"


def test_thumbs_up_and_down_on_the_same_prompt_make_a_pair(lake, config):
    tenant = lake.workspace()
    question = "Qiymət nə qədərdir?"
    good = lake.reply(tenant, user=question, answer="Müayinə 40 AZN-dir.")
    bad = lake.reply(tenant, user=question, answer="Bilmirəm.")
    lake.vote(good, "up")
    lake.vote(bad, "down")
    lake.ingest()

    pairs = [record for record in rows(lake.build("dpo_pairs", config | {"holdout_percent": 0}))
             if record["meta"]["label_source"] == "thumbs_pair"]  # fmt: skip

    assert len(pairs) == 1
    assert pairs[0]["chosen"][0]["content"] == "Müayinə 40 AZN-dir."
    assert pairs[0]["rejected"][0]["content"] == "Bilmirəm."


def test_tool_calls_keep_only_runs_whose_tools_all_succeeded(lake, config):
    tenant = lake.workspace()
    ok = lake.reply(tenant, tools=True)
    failed = lake.reply(tenant, tools=True)
    lake.bronze.write("entities/ai_activities", [bf.ai_activity(tenant, created_at=failed["at"], run_id=failed["run"],
                                                                status="Failed", function="find_slots")], DAY, tenant)  # fmt: skip
    plain = lake.reply(tenant)
    lake.ingest()

    result = lake.build("tool_calls", config | {"holdout_percent": 0})
    record = rows(result)[0]

    assert answers(result) == {ok["answer"]}
    assert plain["answer"] not in answers(result)
    assert record["tools"][0]["function"]["name"] == "booking-find_slots"
    assert record["messages"][2]["tool_calls"][0]["function"]["name"] == "booking-find_slots"
    assert record["messages"][3] == {
        "role": "tool",
        "content": '["10:00","11:00"]',
        "tool_call_id": record["messages"][2]["tool_calls"][0]["id"],
    }


def test_holdout_conversations_never_reach_train_and_stay_held_out(lake, config, store):
    tenant = lake.workspace()
    replies = [lake.reply(tenant) for _ in range(30)]
    lake.ingest()
    settings = config | {"holdout_percent": 30}

    first = lake.build("sft_chat", settings, dry_run=False)
    second = lake.build("sft_chat", settings, dry_run=False)

    held_out = {reply["answer"] for reply in replies if in_holdout(reply["conversation"], 30)}
    assert held_out  # the fixture puts some conversations in the holdout
    for result in (first, second):
        train = {record["messages"][-1]["content"] for record in result.files["train"]}
        evaluation = {record["messages"][-1]["content"] for record in result.files["eval"]}
        assert evaluation == held_out
        assert not train & held_out
    holdout_only = lake.build("eval_holdout", settings)
    assert set(holdout_only.files) == {"eval"}
    assert answers(holdout_only) == held_out


def test_near_duplicates_are_dropped(lake, config):
    tenant = lake.workspace()
    lake.reply(tenant, user="Salam, sabah qəbul var?", answer="Bəli, sabah saat 10-da yer var.")
    lake.reply(tenant, user="Salam, sabah qəbul var??", answer="Bəli, sabah saat 10-da yer var.")
    lake.reply(tenant, user="Ünvanınız haradadır?", answer="Nizami küçəsi 5, ikinci mərtəbə.")
    lake.ingest()

    result = lake.build("sft_chat", config | {"holdout_percent": 0})

    assert len(rows(result)) == 2
    assert result.manifest["selection"]["near_duplicates_dropped"] == 1


def test_no_workspace_exceeds_its_share_once_there_are_enough_workspaces(lake, config):
    big = lake.workspace()
    small = [lake.workspace() for _ in range(4)]
    for _ in range(10):
        lake.reply(big)
    for tenant in small:
        lake.reply(tenant)
        lake.reply(tenant)
    lake.ingest()

    result = lake.build("sft_chat", config | {"holdout_percent": 0})
    by_tenant = result.manifest["splits"]["train"]["by_tenant"]
    total = sum(by_tenant.values())

    assert result.manifest["selection"]["tenant_cap"]["applied"]
    assert max(by_tenant.values()) <= 0.2 * total + 1e-9
    assert by_tenant[tenant_hash(big)] == 2


def test_the_cap_is_skipped_with_too_few_workspaces(lake, config):
    big, small = lake.workspace(), lake.workspace()
    for _ in range(5):
        lake.reply(big)
    lake.reply(small)
    lake.ingest()

    result = lake.build("sft_chat", config | {"holdout_percent": 0})

    assert len(rows(result)) == 6
    assert "skipped" in result.manifest["selection"]["tenant_cap"]["note"]


def test_placeholders_are_renumbered_per_example(lake, config):
    tenant = lake.workspace()
    lake.reply(
        tenant,
        user="Nömrəm +994 50 123 45 67, email elvin.m@gmail.com",
        answer="Sizə +994 50 123 45 67 nömrəsinə zəng edəcəyik.",
    )
    lake.ingest()

    record = rows(lake.build("sft_chat", config | {"holdout_percent": 0}))[0]
    text = json.dumps(record, ensure_ascii=False)

    assert record["messages"][1]["content"] == "Nömrəm <PHONE_1>, email <EMAIL_1>"
    assert record["messages"][-1]["content"] == "Sizə <PHONE_1> nömrəsinə zəng edəcəyik."
    assert not re.search(r"<[A-Z]+_[0-9a-f]{8}>", text)


def test_a_deleted_contacts_conversation_is_left_out_even_before_deletions_are_applied(lake, config):
    tenant = lake.workspace()
    gone, kept = lake.reply(tenant), lake.reply(tenant)
    lake.bronze.write(
        "governance/deletions", [bf.contact_deletion(tenant, bf.new_id(), [gone["conversation"]], at=NOW)], DAY, tenant
    )
    lake.ingest()  # silver still has the rows: deletions run as a separate step

    assert answers(lake.build("sft_chat", config | {"holdout_percent": 0})) == {kept["answer"]}


def test_versions_are_written_side_by_side_and_load_as_training_data(lake, config, store):
    from datasets import load_dataset

    tenant = lake.workspace()
    for _ in range(6):
        lake.vote(lake.reply(tenant), "up")
    edited = lake.reply(tenant, sent_by_ai=False)
    lake.label(edited, "draft_sent", "Salam! Sabah saat 10-da gəlin, həkim sizi gözləyəcək.", run_id=edited["run"])
    lake.ingest()
    settings = config | {"holdout_percent": 0}

    v1 = lake.build("sft_chat", settings, dry_run=False)
    v1_files = {key: store.read(key) for key in store.list_keys("gold/sft_chat/v1/")}
    lake.vote(lake.reply(tenant), "up")
    lake.ingest()
    v2 = lake.build("sft_chat", settings, dry_run=False)
    pairs = lake.build("dpo_pairs", settings, dry_run=False)

    assert (v1.version, v2.version, pairs.version) == (1, 2, 1)
    assert {key: store.read(key) for key in store.list_keys("gold/sft_chat/v1/")} == v1_files
    manifest = json.loads(store.read("gold/sft_chat/v2/manifest.json"))
    assert manifest["files"]["train.jsonl"]["rows"] == manifest["splits"]["train"]["rows"] == 7
    assert manifest["silver_snapshot_ids"]["ai_traces"] is not None
    assert manifest["current_terms_version"] == TERMS

    root = lake.store._root  # local mode folder
    sft = load_dataset("json", data_files=f"{root}/gold/sft_chat/v2/train.jsonl", split="train")
    dpo = load_dataset("json", data_files=f"{root}/gold/dpo_pairs/v1/train.jsonl", split="train")
    assert sft.num_rows == 7 and sft[0]["messages"][-1]["role"] == "assistant"
    assert dpo.num_rows == 1 and set(dpo.column_names) >= {"prompt", "chosen", "rejected"}
