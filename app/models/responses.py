"""
Pydantic response models for the three API endpoints.
"""

from pydantic import BaseModel, Field


class RetrieveResponse(BaseModel):
    """Response for POST /retrieve."""

    retrieved_tables: list[str] = Field(
        description="Table names ranked by relevance to the question."
    )
    scores: list[float] = Field(
        description="Cosine similarity scores for each retrieved table."
    )
    confidence: float = Field(
        description="Overall confidence (mean of top scores)."
    )


class GenerateSQLResponse(BaseModel):
    """Response for POST /generate-sql."""

    sql: str = Field(description="Generated SQL query.")
    retrieved_tables: list[str] = Field(
        description="Tables used as schema context for generation."
    )
    is_valid_syntax: bool = Field(
        description="Whether the SQL passes sqlglot syntax validation."
    )
    execution_result: dict | None = Field(
        default=None,
        description="Query result (columns, rows, timing) if executed.",
    )
    error: str | None = Field(
        default=None,
        description="Error message, if any step failed.",
    )


class BenchmarkMetrics(BaseModel):
    """Metrics computed during benchmark evaluation."""

    retrieval_recall_at_5: float
    sql_syntax_validity_rate: float
    sql_exact_match_accuracy: float
    average_retrieval_latency_ms: float
    average_generation_latency_ms: float


class BenchmarkResponse(BaseModel):
    """Response for POST /benchmark."""

    total_queries: int = Field(description="Number of queries evaluated.")
    metrics: BenchmarkMetrics
    sample_results: list[dict] | None = Field(
        default=None,
        description="First 10 individual results for inspection.",
    )
