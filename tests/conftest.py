import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from lake.catalog import open_catalog
from lake.config import Settings
from lake.gold.build import load_config
from lake.silver.redact import Redactor
from lake.storage import open_store
from tests.bronze_factory import BronzeWriter

NOW = datetime(2026, 12, 18, 2, 0, tzinfo=UTC)


@pytest.fixture
def settings():
    """Local mode on a fresh temporary folder. No test touches the network.

    Not pytest's tmp_path: its long names plus Iceberg's partition folders pass Windows' 260-character
    path limit.
    """
    root = Path(tempfile.mkdtemp(prefix="lk"))
    yield Settings(mode="local", local_root=root)
    shutil.rmtree(root, ignore_errors=True)


@pytest.fixture
def bronze(settings: Settings) -> BronzeWriter:
    return BronzeWriter(settings.local_root, settings.bronze_prefix)


@pytest.fixture
def store(settings: Settings):
    return open_store(settings)


@pytest.fixture(scope="session")
def redactor() -> Redactor:
    """Loading the name model takes seconds: one per test session."""
    return Redactor(b"test-key")


@pytest.fixture
def catalog(settings: Settings):
    return open_catalog(settings)


@pytest.fixture
def config():
    """The gold config from config/gold.yaml; tests override keys with ``config | {...}``."""
    return load_config()


@pytest.fixture
def lake(bronze, store, catalog, redactor):
    from tests.lake_builder import Lake

    return Lake(bronze, store, catalog, redactor)
