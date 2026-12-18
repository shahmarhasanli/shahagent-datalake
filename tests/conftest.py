from datetime import UTC, datetime
from pathlib import Path

import pytest

from lake.config import Settings
from lake.storage import open_store
from tests.bronze_factory import BronzeWriter

NOW = datetime(2026, 12, 18, 2, 0, tzinfo=UTC)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Local mode on a fresh temporary folder. No test touches the network."""
    return Settings(mode="local", local_root=tmp_path / "lake-data")


@pytest.fixture
def bronze(settings: Settings) -> BronzeWriter:
    return BronzeWriter(settings.local_root, settings.bronze_prefix)


@pytest.fixture
def store(settings: Settings):
    return open_store(settings)
