"""Settings, from environment variables only (prefix ``LAKE_``). Never put credentials in a file."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LakeMode(StrEnum):
    local = "local"
    r2 = "r2"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LAKE_", extra="ignore")

    mode: LakeMode = LakeMode.local

    # Local mode: bronze files live under <local_root>/<bronze_prefix>/...
    local_root: Path = Path("lake-data")

    # R2 mode. The pipeline's own read/write token, never the backend's write-only one.
    r2_account_id: str | None = None
    r2_bucket: str | None = None
    r2_access_key_id: str | None = None
    r2_secret_access_key: SecretStr | None = None

    # Same as the backend's DataLake:Prefix.
    bronze_prefix: str = Field(default="bronze")
    # Where gold datasets are written, in the same bucket (or local root).
    gold_prefix: str = Field(default="gold")
    # R2 mode: put gold in its own bucket, so training machines can get a read-only token for gold
    # alone and never see bronze or silver. Empty: gold goes in the lake bucket.
    gold_bucket: str | None = None
    # A training machine: it reads gold only, with a read-only token for the gold bucket. R2 mode then
    # needs just the account, that token and LAKE_GOLD_BUCKET, and the lake bucket can't be opened.
    gold_only: bool = False

    # R2 mode: the Iceberg REST catalog (R2 Data Catalog) that holds the silver tables.
    catalog_uri: str | None = None
    catalog_warehouse: str | None = None
    catalog_token: SecretStr | None = None

    # Key for the redaction placeholders' hashes. Keep it secret and never change it: a new key
    # gives every value a new placeholder, so silver must then be rebuilt.
    redaction_key: SecretStr | None = None

    # Only for consent snapshots written before the backend added current_terms_version.
    current_terms_version: str | None = None

    @model_validator(mode="after")
    def _check_r2(self) -> "Settings":
        if self.mode is LakeMode.r2:
            required = (
                ("r2_account_id", "r2_access_key_id", "r2_secret_access_key", "gold_bucket")
                if self.gold_only
                else (
                    "r2_account_id",
                    "r2_bucket",
                    "r2_access_key_id",
                    "r2_secret_access_key",
                    "catalog_uri",
                    "catalog_warehouse",
                    "catalog_token",
                    "redaction_key",
                )
            )
            missing = [name for name in required if not getattr(self, name)]
            if missing:
                raise ValueError(f"LAKE_MODE=r2 needs: {', '.join('LAKE_' + m.upper() for m in missing)}")
        self.bronze_prefix = self.bronze_prefix.strip().strip("/") or "bronze"
        self.gold_prefix = self.gold_prefix.strip().strip("/") or "gold"
        return self

    @property
    def redaction_key_bytes(self) -> bytes:
        if self.redaction_key:
            return self.redaction_key.get_secret_value().encode()
        # Local mode only (r2 mode requires a key): fixed, so local placeholders stay stable.
        return b"local-development-only"

    @property
    def r2_endpoint(self) -> str:
        return f"https://{self.r2_account_id}.r2.cloudflarestorage.com"


@lru_cache
def get_settings() -> Settings:
    return Settings()
