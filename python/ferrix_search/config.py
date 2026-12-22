"""Typed environment-backed settings validated at startup via pydantic-settings."""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Fail-fast configuration loaded from `FERRIX_*` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="FERRIX_",
        env_file=".env",
        extra="ignore",
    )

    index_dir: str = Field(default="./data/index", min_length=1)
    dim: int = Field(default=384, ge=1, le=8192)
    bm25_k1: float = Field(default=1.2, gt=0.0, le=10.0)
    bm25_b: float = Field(default=0.75, ge=0.0, le=1.0)
    hnsw_m: int = Field(default=16, ge=2, le=128)
    hnsw_ef_construction: int = Field(default=200, ge=8, le=2048)
    hnsw_ef_search: int = Field(default=64, ge=1, le=2048)
    quantization: Literal["f32", "sq8"] = "sq8"
    rrf_k: float = Field(default=60.0, gt=0.0)
    checkpoint_threshold: int = Field(default=1024, ge=1)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
