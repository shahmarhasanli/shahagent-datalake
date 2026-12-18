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

    @model_validator(mode="after")
    def _check_r2(self) -> "Settings":
        if self.mode is LakeMode.r2:
            missing = [
                name
                for name in ("r2_account_id", "r2_bucket", "r2_access_key_id", "r2_secret_access_key")
                if not getattr(self, name)
            ]
            if missing:
                raise ValueError(f"LAKE_MODE=r2 needs: {', '.join('LAKE_' + m.upper() for m in missing)}")
        self.bronze_prefix = self.bronze_prefix.strip().strip("/") or "bronze"
        return self

    @property
    def r2_endpoint(self) -> str:
        return f"https://{self.r2_account_id}.r2.cloudflarestorage.com"


@lru_cache
def get_settings() -> Settings:
    return Settings()
