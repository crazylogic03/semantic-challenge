"""
SQL Generator — calls Gemini 2.5 Flash to produce SQL from a question + schema.

Handles API configuration, response cleaning (strips markdown fences,
extracts raw SQL), and error handling with structured logging.
"""

import re
import time

from google import genai
from google.genai import types

from app.llm.prompts import build_sql_prompt
from app.utils.config import settings
from app.utils.logger import logger


class SQLGenerator:
    """Generates SQL queries using Gemini 2.5 Flash."""

    def __init__(self):
        self._client = None
        self._configured = False

    def _ensure_configured(self):
        """Lazily configure the Gemini client on first use."""
        if self._configured:
            return

        if not settings.GEMINI_API_KEY or settings.GEMINI_API_KEY == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is not configured. "
                "Please set it in the .env file. "
                "Get a free key at https://aistudio.google.com/apikey"
            )

        self._client = genai.Client(api_key=settings.GEMINI_API_KEY)
        self._configured = True
        logger.info(f"Gemini client ready (model: {settings.GEMINI_MODEL})")

    def generate_sql(self, question: str, schema_context: str) -> dict:
        """
        Send the question + schema to Gemini and return the generated SQL.

        Returns a dict with: sql, prompt, raw_response, latency_ms, error
        """
        self._ensure_configured()

        prompt = build_sql_prompt(question, schema_context)
        logger.info(f"Generating SQL for: '{question[:80]}'")
        logger.debug(f"Full prompt ({len(prompt)} chars):\n{prompt}")

        start = time.time()

        try:
            response = self._client.models.generate_content(
                model=settings.GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=4096,
                ),
            )

            raw = response.text
            latency_ms = round((time.time() - start) * 1000, 2)

            logger.debug(f"Raw Gemini response:\n{raw}")

            sql = self._extract_sql(raw)
            logger.info(f"SQL generated in {latency_ms}ms:\n  {sql[:150]}")

            return {
                "sql": sql,
                "prompt": prompt,
                "raw_response": raw,
                "latency_ms": latency_ms,
                "error": None,
            }

        except Exception as e:
            latency_ms = round((time.time() - start) * 1000, 2)
            error_msg = f"Gemini API error: {e}"
            logger.error(error_msg)
            return {
                "sql": "",
                "prompt": prompt,
                "raw_response": "",
                "latency_ms": latency_ms,
                "error": error_msg,
            }

    @staticmethod
    def _extract_sql(raw: str) -> str:
        """
        Extract the SQL query from Gemini's raw text output.

        Handles markdown code fences, leading prose, and trailing explanations.
        Preserves the full query including CTEs and subqueries.
        """
        text = raw.strip()

        # 1. If wrapped in markdown fences, extract the content inside them.
        fence_match = re.search(
            r"```(?:sql)?\s*\n(.*?)\n\s*```", text, re.DOTALL | re.IGNORECASE
        )
        if fence_match:
            text = fence_match.group(1).strip()
            # Already extracted — skip to cleanup
            return _finalize(text)

        # 2. Find where the SQL starts (first SQL keyword at start of a line).
        lines = text.split("\n")
        sql_start_idx = None
        sql_keywords = ("SELECT", "WITH", "INSERT", "CREATE", "EXPLAIN")

        for i, line in enumerate(lines):
            if line.strip().upper().startswith(sql_keywords):
                sql_start_idx = i
                break

        if sql_start_idx is not None:
            # Take everything from the SQL start onward
            sql_lines = lines[sql_start_idx:]
            text = "\n".join(sql_lines).strip()
        else:
            # No obvious SQL keyword — use the whole response
            text = text.strip()

        return _finalize(text)


def _finalize(sql: str) -> str:
    """Final cleanup: strip trailing prose after the last semicolon, ensure semicolon."""
    # If there's a semicolon, keep everything up to (and including) the LAST one.
    # This handles CTEs that have internal subqueries ending with commas, not semicolons.
    last_semi = sql.rfind(";")
    if last_semi != -1:
        sql = sql[: last_semi + 1]

    sql = sql.strip()

    # Ensure it ends with a semicolon
    if sql and not sql.endswith(";"):
        sql += ";"

    return sql


# Module-level singleton
sql_generator = SQLGenerator()
