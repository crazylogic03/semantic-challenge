"""
Enterprise Text-to-SQL System

A RAG-based pipeline that converts natural language questions into SQL queries.
Uses FAISS for schema retrieval, Gemini 2.5 Flash for generation,
sqlglot for validation, and SQLite for execution.

Dataset: Beaver (HuggingFace) — 381 tables, 7978 queries across 3 enterprise databases.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import retrieve, generate_sql, benchmark
from app.retrieval.schema_loader import schema_loader
from app.retrieval.retriever import retriever
from app.database.db import create_database
from app.utils.logger import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load schemas, build FAISS index, and create SQLite DB on startup."""
    logger.info("=" * 60)
    logger.info("Starting Enterprise Text-to-SQL System")
    logger.info("=" * 60)

    logger.info("[1/3] Loading Beaver dataset schemas...")
    schema_loader.load()

    logger.info("[2/3] Building FAISS retrieval index...")
    retriever.build_index()

    logger.info("[3/3] Creating SQLite database...")
    create_database()

    logger.info("=" * 60)
    logger.info("Ready → http://localhost:8000/docs")
    logger.info("=" * 60)

    yield

    logger.info("Shutting down.")


app = FastAPI(
    title="Enterprise Text-to-SQL System",
    description=(
        "RAG-based Text-to-SQL pipeline using FAISS retrieval, "
        "Gemini 2.5 Flash generation, sqlglot validation, and SQLite execution.\n\n"
        "**Dataset:** Beaver (HuggingFace) — MIT Data Warehouse, OpenStack Neutron/Nova\n\n"
        "**Endpoints:**\n"
        "- `POST /retrieve` — Find relevant tables for a question\n"
        "- `POST /generate-sql` — Full pipeline: retrieve → generate → validate → execute\n"
        "- `POST /benchmark` — Evaluate on Beaver dataset samples"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(retrieve.router)
app.include_router(generate_sql.router)
app.include_router(benchmark.router)


@app.get("/", tags=["Health"])
async def health():
    """Health check."""
    return {
        "status": "healthy",
        "service": "Enterprise Text-to-SQL System",
        "version": "1.0.0",
    }


@app.get("/stats", tags=["Health"])
async def stats():
    """System statistics."""
    return {
        "databases": list(schema_loader.table_schemas.keys()),
        "total_tables": sum(len(t) for t in schema_loader.table_schemas.values()),
        "total_queries": sum(len(df) for df in schema_loader.queries.values()),
        "faiss_vectors": retriever.index.ntotal if retriever.index else 0,
    }
