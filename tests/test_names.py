"""How many person names the redaction misses, and how much ordinary text it hides.

When a test here fails, improve the rules. Don't raise a limit, and don't add a CHECK name to the lists.
"""

import json
from datetime import timedelta

import pytest

from lake.silver.ingest import ingest
from lake.silver.names import is_first_name, words
from tests import bronze_factory as bf
from tests import name_samples as samples
from tests.conftest import NOW
from tests.test_silver import all_silver_text

AT = NOW - timedelta(days=1)
DAY = "2026-12-17"

# Names the lists don't know, per language: (missed at most, of 150). Today's numbers.
RARE_NAME_LIMITS = {"en": 11, "az": 10, "tr": 11, "ru": 0}


@pytest.mark.parametrize("language", samples.LANGUAGES)
def test_common_names_are_always_removed(redactor, language):
    left = [
        text
        for sentences in ("build", "check")
        for text in samples.missed(lambda text: redactor.redact(text, "c"), "build", sentences, language)[2]
    ]

    assert left == []


@pytest.mark.parametrize("language", samples.LANGUAGES)
def test_rare_names_are_missed_no_more_often_than_today(redactor, language):
    left = [
        text
        for sentences in ("build", "check")
        for text in samples.missed(lambda text: redactor.redact(text, "c"), "check", sentences, language)[2]
    ]

    assert len(left) <= RARE_NAME_LIMITS[language], left


def test_rare_names_are_not_in_the_lists():
    known = [
        name
        for language in samples.LANGUAGES
        for name in samples.NAMES["check"][language]
        if is_first_name(words(name)[0].folded)
    ]

    assert known == []


@pytest.mark.parametrize("language", samples.LANGUAGES)
def test_messages_without_a_name_stay_as_they_are(redactor, language):
    changed = [text for text in samples.NO_NAME[language] if redactor.redact(text, "c") != text]

    assert changed == []


@pytest.mark.parametrize("language", samples.LANGUAGES)
def test_messages_in_capitals_without_a_name_are_mostly_kept(redactor, language):
    texts = [samples.upper(text, language) for text in samples.NO_NAME[language]]
    changed = [text for text in texts if redactor.redact(text, "c") != text]

    assert len(changed) <= 2, changed


def test_a_name_found_in_one_message_is_removed_from_the_whole_conversation(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    messages = [
        {"role": "user", "content": "My name is Winifred Oakes."},
        {"role": "assistant", "content": "One moment."},
        {"role": "user", "content": "is the visit under Winifred or under Oakes?"},
    ]
    completion = "It is under Winifred."
    bronze.write("ai_traces", [bf.trace(tenant, at=AT, messages=messages, completion=completion)], DAY, tenant)

    ingest(store, catalog, redactor)

    text = all_silver_text(catalog)
    assert "Winifred" not in text
    assert "Oakes" not in text


def test_a_name_that_is_also_a_word_hides_only_the_name(redactor):
    result = redactor.redact("Mark, i can mark it as paid. Thanks, Mark", "c", known_names=("Mark",))

    assert "i can mark it as paid" in result
    assert "Mark" not in result


def test_the_first_name_of_a_chat_author_is_removed_too(bronze, store, catalog, redactor):
    tenant = bf.new_id()
    messages = [{"role": "user", "name": "Zülfüqar Cəbiyev", "content": "salam"}]
    bronze.write(
        "ai_traces",
        [bf.trace(tenant, at=AT, messages=messages, completion="Buyurun, sizə Zülfüqar deyə müraciət edim?")],
        DAY,
        tenant,
    )

    ingest(store, catalog, redactor)

    assert json.dumps("Zülfüqar", ensure_ascii=False).strip('"') not in all_silver_text(catalog)
