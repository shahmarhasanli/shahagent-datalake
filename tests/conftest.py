import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from lake.config import Settings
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
