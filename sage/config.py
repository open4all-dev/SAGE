"""Central configuration. Every knob is overridable through SAGE_* environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for the S.A.G.E. pipeline.

    Values are read from the environment (prefixed ``SAGE_``) and optionally
    from a ``.env`` file at the project root.
    """

    model_config = SettingsConfigDict(
        env_prefix="SAGE_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Paths -------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    cache_dir: Path = PROJECT_ROOT / ".cache"
    index_path: Path | None = None  # defaults to cache_dir / "index.npz"

    # --- Inference backend (Ollama) ---------------------------------------
    ollama_host: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:3b"
    embed_model: str = "nomic-embed-text"
    request_timeout_s: float = 120.0
    embed_batch_size: int = 32

    # --- Generation --------------------------------------------------------
    temperature: float = 0.2
    seed: int = 7
    max_tokens: int = 512
    num_ctx: int = 4096
    max_words: int = 180
    min_words: int = 15

    # --- Retrieval ---------------------------------------------------------
    top_k: int = 6
    candidate_k: int = 20
    rrf_k: int = 60
    # Below this dense-cosine the query is treated as out of corpus and refused.
    min_dense_similarity: float = 0.32
    # Below this BM25 score the lexical branch contributes nothing useful.
    min_bm25_score: float = 1.0

    # --- Metrics -----------------------------------------------------------
    # Lexical grounding threshold for a sentence to count as supported.
    grounding_support_threshold: float = 0.35
    # Prices are for reporting hosted-equivalent cost. Local inference is free.
    price_input_per_mtok: float = 0.0
    price_output_per_mtok: float = 0.0

    # --- Service -----------------------------------------------------------
    history_turns: int = 6
    rate_limit_per_minute: int = 60

    primary_gita_translation: str = Field(default="Swami Sivananda")

    @property
    def resolved_index_path(self) -> Path:
        return self.index_path or (self.cache_dir / "index.npz")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
