"""`lake readiness`: enough consented data for a smoke run, and clear reasons when there isn't."""

from lake.readiness import check, load_thresholds


def checks_by_name(result) -> dict:
    return {item.name: item for item in result.checks}


def small_thresholds() -> dict:
    return load_thresholds() | {"sft_chat": {"min_train": 6, "min_eval": 2}, "min_label_sources": 2}


def test_an_empty_lake_is_not_ready_and_says_why(lake, config):
    lake.ingest()

    result = check(lake.catalog, lake.store, "gold", gold_config=config)
    checks = checks_by_name(result)

    assert not result.ready
    assert checks["eligible workspaces"].passed is False
    assert checks["sft_chat train examples"].passed is False
    assert checks["sft_chat train examples"].detail.startswith("0 (need 300)")
    assert checks["sft_chat eval examples"].passed is False


def test_a_lake_over_the_thresholds_is_ready(lake, config):
    tenant = lake.workspace()
    replies = [lake.reply(tenant) for _ in range(20)]
    for reply in replies[:5]:
        lake.vote(reply, "up")
    lake.ingest()

    result = check(
        lake.catalog, lake.store, "gold", thresholds=small_thresholds(), gold_config=config | {"holdout_percent": 30}
    )
    checks = checks_by_name(result)

    assert result.ready, [(item.name, item.detail) for item in result.checks if item.passed is False]
    assert checks["sft_chat label sources"].detail.startswith("2 ")
    assert checks["languages"].passed is None and "az" in checks["languages"].detail
    assert "tokens" in checks["example length p95"].detail


def test_workspaces_without_consent_do_not_count(lake, config):
    silent = lake.workspace(sharing=False, terms=None)
    for _ in range(20):
        lake.vote(lake.reply(silent), "up")
    lake.ingest()

    result = check(
        lake.catalog, lake.store, "gold", thresholds=small_thresholds(), gold_config=config | {"holdout_percent": 30}
    )
    checks = checks_by_name(result)

    assert not result.ready
    assert checks["eligible workspaces"].detail.startswith("0 ")
    assert checks["sft_chat train examples"].detail.startswith("0 ")


def test_readiness_writes_nothing(lake, config, store):
    tenant = lake.workspace()
    for _ in range(5):
        lake.reply(tenant)
    lake.ingest()

    check(lake.catalog, lake.store, "gold", gold_config=config)

    assert store.list_keys("gold/") == []
