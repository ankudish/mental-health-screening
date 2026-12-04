"""Central configuration. Values come from environment variables (.env supported)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: load .env when running locally
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"

RANDOM_STATE = 42
TARGET_RECALL = 0.85   # business requirement: Recall >= 0.85
MAX_FPR = 0.15         # business requirement: FPR < 0.15
MAX_LATENCY_MS = 300   # business requirement: inference < 300 ms

RAW_FILES = {
    "unbalanced": "mental_health_unbalanced.csv",
    "combined_test": "mental_health_combined_test.csv",
}


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    pg_user: str = field(default_factory=lambda: _env("POSTGRES_USER", "mh_user"))
    pg_password: str = field(default_factory=lambda: _env("POSTGRES_PASSWORD", "mh_password"))
    pg_db: str = field(default_factory=lambda: _env("POSTGRES_DB", "mental_health"))
    pg_host: str = field(default_factory=lambda: _env("POSTGRES_HOST", "localhost"))
    pg_port: int = field(default_factory=lambda: int(_env("POSTGRES_PORT", "5433")))
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://localhost:6379/0"))
    kafka_bootstrap: str = field(default_factory=lambda: _env("KAFKA_BOOTSTRAP_SERVERS", "localhost:9094"))
    topic_priority: str = field(default_factory=lambda: _env("KAFKA_TOPIC_PRIORITY", "anamnesis.incoming.priority"))
    topic_standard: str = field(default_factory=lambda: _env("KAFKA_TOPIC_STANDARD", "anamnesis.incoming.standard"))
    consumer_group: str = field(default_factory=lambda: _env("KAFKA_CONSUMER_GROUP", "mh-scoring-consumers"))
    model_dir: Path = field(default_factory=lambda: PROJECT_ROOT / _env("MODEL_DIR", "models"))

    @property
    def pg_dsn(self) -> str:
        return (
            f"postgresql+psycopg2://{self.pg_user}:{self.pg_password}"
            f"@{self.pg_host}:{self.pg_port}/{self.pg_db}"
        )


def get_settings() -> Settings:
    return Settings()
