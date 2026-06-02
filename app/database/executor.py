"""
SQL Executor — safely runs queries against the SQLite database.
"""

import sqlite3
import time
from app.database.db import get_connection
from app.utils.logger import logger

BLOCKED_KEYWORDS = {"DROP", "DELETE", "ALTER", "TRUNCATE", "UPDATE", "INSERT"}


def execute_sql(sql: str) -> dict:
    """
    Execute a SQL query and return the results.

    Blocks dangerous write operations. Limits output to 100 rows.
    Returns dict with: success, columns, rows, row_count, execution_time_ms, error
    """
    start = time.time()

    # Block dangerous operations
    first_word = sql.strip().split()[0].upper() if sql.strip() else ""
    if first_word in BLOCKED_KEYWORDS:
        return _error_result(start, f"Blocked operation: {first_word}")

    conn = None
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(sql)

        sql_upper = sql.strip().upper()
        if sql_upper.startswith(("SELECT", "WITH")):
            columns = [d[0] for d in cursor.description] if cursor.description else []
            rows = [list(r) for r in cursor.fetchmany(100)]
            result = _success_result(start, columns, rows)
        else:
            result = _success_result(start, [], [], cursor.rowcount)

        logger.debug(f"Executed in {result['execution_time_ms']}ms, {result['row_count']} rows")
        return result

    except sqlite3.Error as e:
        logger.error(f"SQLite error: {e} | SQL: {sql[:150]}")
        return _error_result(start, f"SQLite error: {e}")
    except Exception as e:
        logger.error(f"Execution error: {e}")
        return _error_result(start, str(e))
    finally:
        if conn:
            conn.close()


def _elapsed(start: float) -> float:
    return round((time.time() - start) * 1000, 2)


def _success_result(start, columns, rows, row_count=None):
    return {
        "success": True,
        "columns": columns,
        "rows": rows,
        "row_count": row_count if row_count is not None else len(rows),
        "execution_time_ms": _elapsed(start),
        "error": None,
    }


def _error_result(start, error_msg):
    return {
        "success": False,
        "columns": [],
        "rows": [],
        "row_count": 0,
        "execution_time_ms": _elapsed(start),
        "error": error_msg,
    }
