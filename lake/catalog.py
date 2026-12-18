"""The Iceberg catalog that holds the silver tables.

- Local mode: PyIceberg's SqlCatalog on ``<local_root>/catalog.db``, data under ``<local_root>/warehouse``.
- R2 mode: the R2 Data Catalog through the standard Iceberg REST API, so any REST catalog can replace it.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
from pyiceberg.catalog import Catalog, load_catalog
from pyiceberg.catalog.sql import SqlCatalog

from lake.config import LakeMode, Settings

SILVER = "silver"


def open_catalog(settings: Settings) -> Catalog:
    if settings.mode is LakeMode.r2:
        return load_catalog(
            "lake",
            type="rest",
            uri=settings.catalog_uri,
            warehouse=settings.catalog_warehouse,
            token=settings.catalog_token.get_secret_value() if settings.catalog_token else None,
        )

    root = Path(settings.local_root).resolve()
    (root / "warehouse").mkdir(parents=True, exist_ok=True)
    # A plain path, not a file:// URI: PyArrow can't open "/C:/..." on Windows.
    return SqlCatalog(
        "lake",
        uri=f"sqlite:///{(root / 'catalog.db').as_posix()}",
        warehouse=(root / "warehouse").as_posix(),
    )


def silver_duckdb(catalog: Catalog, tables: list[str]) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB connection with each named silver table registered as a view."""
    connection = duckdb.connect()
    for name in tables:
        arrow = catalog.load_table(f"{SILVER}.{name}").scan().to_arrow()
        connection.register(name, arrow)
    return connection
