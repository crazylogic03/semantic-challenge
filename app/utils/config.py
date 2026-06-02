"""
Application configuration — loads settings from .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    """Central configuration for the application."""

    # Gemini
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = "gemini-2.5-flash"

    # Database
    DB_PATH: str = os.getenv("DB_PATH", "data/test.db")

    # Embeddings
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # Retrieval
    TOP_K: int = int(os.getenv("TOP_K", "5"))

    # Logging
    LOG_DIR: str = os.getenv("LOG_DIR", "logs")

    # Data paths
    BEAVER_QUERY_DIR: str = str(PROJECT_ROOT / "beaver-query")
    BEAVER_TABLE_DIR: str = str(PROJECT_ROOT / "beaver-table")

    # Benchmark
    DEFAULT_BENCHMARK_SAMPLES: int = 25


settings = Settings()
