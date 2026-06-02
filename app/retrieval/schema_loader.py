"""
Schema Loader — reads Beaver dataset parquet files and builds schema structures.

Loads table definitions (columns, types) and query data (question, sql, tables)
from the Beaver dataset for use by the retrieval and benchmark systems.
"""

import json
from pathlib import Path

import pandas as pd

from app.utils.config import settings
from app.utils.logger import logger


class SchemaLoader:
    """Loads and manages Beaver dataset schemas."""

    def __init__(self):
        self.table_schemas: dict[str, dict] = {}  # {db: {table_name: {columns, types}}}
        self.table_texts: list[dict] = []  # [{db, table_name, text}]
        self.queries: dict[str, pd.DataFrame] = {}  # {db: DataFrame}
        self._loaded = False

    def load(self):
        """Load all table schemas and queries from parquet files."""
        if self._loaded:
            return

        logger.info("Loading Beaver dataset schemas...")

        # Load table schemas
        table_dir = Path(settings.BEAVER_TABLE_DIR)
        for parquet_file in sorted(table_dir.glob("*.parquet")):
            self._load_table_file(parquet_file)

        # Load queries
        query_dir = Path(settings.BEAVER_QUERY_DIR)
        for parquet_file in sorted(query_dir.glob("*.parquet")):
            self._load_query_file(parquet_file)

        self._loaded = True
        logger.info(
            f"Loaded {len(self.table_texts)} table schemas across "
            f"{len(self.table_schemas)} databases, "
            f"{sum(len(df) for df in self.queries.values())} queries"
        )

    def _load_table_file(self, path: Path):
        """Load a single table parquet file."""
        df = pd.read_parquet(path)

        for _, row in df.iterrows():
            db = row["db"]
            table_name = row["table_name"]

            # Parse JSON-encoded column names and types
            columns = self._safe_json_parse(row["column_names"], [])
            types = self._safe_json_parse(row["column_types"], [])

            # Store structured schema
            if db not in self.table_schemas:
                self.table_schemas[db] = {}

            self.table_schemas[db][table_name] = {
                "columns": columns,
                "types": types,
            }

            # Build text representation for embedding
            col_defs = ", ".join(
                f"{col} {typ}" for col, typ in zip(columns, types)
            ) if len(columns) == len(types) else ", ".join(columns)

            text = f"{table_name}({col_defs})"
            self.table_texts.append({
                "db": db,
                "table_name": table_name,
                "text": text,
            })

        logger.debug(f"Loaded table schemas from {path.name}")

    def _load_query_file(self, path: Path):
        """Load a single query parquet file."""
        df = pd.read_parquet(path)

        # Determine db name from filename (e.g., "dw-00000-of-00001.parquet" -> "dw")
        db_name = path.stem.split("-")[0]

        # Parse the 'tables' column from JSON strings to lists
        df["tables_parsed"] = df["tables"].apply(
            lambda x: self._safe_json_parse(x, [])
        )

        self.queries[db_name] = df
        logger.debug(f"Loaded {len(df)} queries from {path.name} (db={db_name})")

    def get_schema_text(self, db: str, table_name: str) -> str:
        """Get the text representation of a table schema."""
        if db in self.table_schemas and table_name in self.table_schemas[db]:
            schema = self.table_schemas[db][table_name]
            col_defs = ", ".join(
                f"{col} {typ}"
                for col, typ in zip(schema["columns"], schema["types"])
            )
            return f"{table_name}({col_defs})"
        return f"{table_name}()"

    def get_all_tables_for_db(self, db: str) -> list[str]:
        """Get all table names for a given database."""
        return list(self.table_schemas.get(db, {}).keys())

    def get_queries_for_db(self, db: str) -> pd.DataFrame | None:
        """Get the query DataFrame for a given database."""
        return self.queries.get(db)

    @staticmethod
    def _safe_json_parse(val, default):
        """Safely parse a JSON string, returning default on failure."""
        if isinstance(val, list):
            return val
        if isinstance(val, str):
            try:
                return json.loads(val)
            except (json.JSONDecodeError, TypeError):
                return default
        return default


# Singleton
schema_loader = SchemaLoader()
