"""
Database Setup — creates SQLite database from Beaver table schemas.

Maps Beaver column types to SQLite types and creates all tables
with example data where available. Safe and robust connection handling.
"""

import json
import sqlite3
from pathlib import Path

import pandas as pd

from app.utils.config import settings
from app.utils.logger import logger

# Type mapping: Beaver types → SQLite types
TYPE_MAP = {
    "VARCHAR2": "TEXT",
    "VARCHAR": "TEXT",
    "TEXT": "TEXT",
    "CHAR": "TEXT",
    "NVARCHAR": "TEXT",
    "CLOB": "TEXT",
    "NUMBER": "REAL",
    "FLOAT": "REAL",
    "DOUBLE": "REAL",
    "DECIMAL": "REAL",
    "NUMERIC": "REAL",
    "INT": "INTEGER",
    "INTEGER": "INTEGER",
    "BIGINT": "INTEGER",
    "SMALLINT": "INTEGER",
    "TINYINT": "INTEGER",
    "DATE": "TEXT",
    "DATETIME": "TEXT",
    "TIMESTAMP": "TEXT",
    "BOOLEAN": "INTEGER",
    "BOOL": "INTEGER",
    "BLOB": "BLOB",
    "ENUM": "TEXT",
    "SET": "TEXT",
    "JSON": "TEXT",
    "MEDIUMTEXT": "TEXT",
    "LONGTEXT": "TEXT",
    "TINYTEXT": "TEXT",
    "MEDIUMINT": "INTEGER",
}


def _map_type(beaver_type: str) -> str:
    """Map a Beaver column type to a SQLite type."""
    normalized = beaver_type.strip().upper()
    base_type = normalized.split("(")[0].strip()
    return TYPE_MAP.get(base_type, "TEXT")


def create_database():
    """
    Create a SQLite database from Beaver dataset table schemas.

    Creates all tables and inserts example rows where available.
    """
    db_path = Path(settings.DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove existing db to start fresh
    if db_path.exists():
        try:
            db_path.unlink()
        except OSError as e:
            logger.warning(f"Could not remove old database file: {e}")

    conn = None
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()

        table_dir = Path(settings.BEAVER_TABLE_DIR)
        total_tables = 0

        for parquet_file in sorted(table_dir.glob("*.parquet")):
            df = pd.read_parquet(parquet_file)

            for _, row in df.iterrows():
                table_name = row["table_name"]

                columns = _safe_json_parse(row["column_names"], [])
                types = _safe_json_parse(row["column_types"], [])

                if not columns:
                    continue

                col_defs = []
                for i, col in enumerate(columns):
                    sqlite_type = _map_type(types[i]) if i < len(types) else "TEXT"
                    col_defs.append(f'"{col}" {sqlite_type}')

                create_sql = f'CREATE TABLE IF NOT EXISTS "{table_name}" ({", ".join(col_defs)})'

                try:
                    cursor.execute(create_sql)
                    total_tables += 1
                except sqlite3.Error as e:
                    logger.warning(f"Failed to create table {table_name}: {e}")
                    continue

                _insert_example_rows(cursor, table_name, columns, row)

        conn.commit()
        logger.info(f"SQLite database created at {db_path} with {total_tables} tables")

    except Exception as e:
        logger.error(f"Failed to create SQLite database: {e}")
        if conn:
            conn.rollback()
        raise e
    finally:
        if conn:
            conn.close()


def _insert_example_rows(cursor, table_name: str, columns: list, row):
    """Insert example rows from the dataset into the table."""
    example_rows = _safe_json_parse(row.get("example_rows", "[]"), [])

    if not example_rows or not isinstance(example_rows, list):
        return

    placeholders = ", ".join(["?"] * len(columns))
    insert_sql = f'INSERT INTO "{table_name}" VALUES ({placeholders})'

    for ex_row in example_rows:
        if not isinstance(ex_row, list):
            continue

        values = list(ex_row)
        while len(values) < len(columns):
            values.append(None)
        values = values[: len(columns)]

        cleaned = []
        for v in values:
            if isinstance(v, float) and (v != v):  # NaN check
                cleaned.append(None)
            else:
                cleaned.append(v)

        try:
            cursor.execute(insert_sql, cleaned)
        except sqlite3.Error:
            pass


def get_connection() -> sqlite3.Connection:
    """Get a connection to the SQLite database."""
    db_path = Path(settings.DB_PATH)
    if not db_path.exists():
        create_database()
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def _safe_json_parse(val, default):
    """Safely parse a JSON string."""
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            return json.loads(val)
        except (json.JSONDecodeError, TypeError):
            return default
    return default
