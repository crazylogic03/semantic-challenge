"""
SQL Validator — checks syntax using sqlglot before execution.
"""

import sqlglot
from app.utils.logger import logger

BLOCKED_OPS = {"DROP TABLE", "DROP DATABASE", "TRUNCATE", "ALTER TABLE"}


def validate_sql(sql: str) -> dict:
    """
    Validate SQL syntax and check for dangerous operations.

    Returns dict with: is_valid_syntax, error, normalized_sql
    """
    if not sql or not sql.strip():
        return {"is_valid_syntax": False, "error": "Empty SQL query", "normalized_sql": None}

    # Check for dangerous operations
    sql_upper = sql.strip().upper()
    for op in BLOCKED_OPS:
        if op in sql_upper:
            return {
                "is_valid_syntax": True,
                "error": f"Blocked dangerous operation: {op}",
                "normalized_sql": None,
            }

    try:
        parsed = sqlglot.parse(sql)

        if not parsed or parsed[0] is None:
            return {
                "is_valid_syntax": False,
                "error": "Could not parse SQL",
                "normalized_sql": None,
            }

        # Try normalizing to SQLite dialect
        try:
            normalized = parsed[0].sql(dialect="sqlite")
        except Exception:
            normalized = sql

        logger.debug(f"SQL syntax valid: {sql[:80]}...")
        return {"is_valid_syntax": True, "error": None, "normalized_sql": normalized}

    except sqlglot.errors.ParseError as e:
        logger.warning(f"Syntax error: {e}")
        return {
            "is_valid_syntax": False,
            "error": f"Syntax error: {e}",
            "normalized_sql": None,
        }
    except Exception as e:
        logger.warning(f"Validation error: {e}")
        return {
            "is_valid_syntax": False,
            "error": f"Validation error: {e}",
            "normalized_sql": None,
        }
