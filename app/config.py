"""Centralized config. Read once from env, surfaced to the rest of the app."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = Path(__file__).resolve().parent.parent


def _abspath(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    groq_model: str
    catalog_path: Path
    index_dir: Path
    top_k_retrieve: int
    max_recommendations: int
    llm_timeout_seconds: float
    llm_max_retries: int
    lexical_only: bool
    cors_allow_origins: list[str]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    cors_raw = os.getenv("CORS_ALLOW_ORIGINS", "*")
    origins = [o.strip() for o in cors_raw.split(",") if o.strip()] or ["*"]
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", ""),
        groq_model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        catalog_path=_abspath(os.getenv("CATALOG_PATH", "data/catalog.json")),
        index_dir=_abspath(os.getenv("INDEX_DIR", "data/index")),
        top_k_retrieve=int(os.getenv("TOP_K_RETRIEVE", "30")),
        max_recommendations=int(os.getenv("MAX_RECOMMENDATIONS", "10")),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "20")),
        llm_max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
        lexical_only=os.getenv("LEXICAL_ONLY", "0") == "1",
        cors_allow_origins=origins,
    )
