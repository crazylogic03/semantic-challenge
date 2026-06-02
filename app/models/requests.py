"""
Pydantic request models for the three API endpoints.
"""

from pydantic import BaseModel, Field


class RetrieveRequest(BaseModel):
    """Request body for POST /retrieve."""

    question: str = Field(
        ...,
        description="Natural language question to find relevant tables for.",
        min_length=1,
        examples=[
            "For each department, what is the total number of enrolled students?"
        ],
    )
    db: str = Field(
        default="dw",
        description="Database to search (dw, neutron, nova).",
    )
    top_k: int = Field(
        default=5,
        description="Number of top tables to retrieve.",
        ge=1,
        le=20,
    )


class GenerateSQLRequest(BaseModel):
    """Request body for POST /generate-sql."""

    question: str = Field(
        ...,
        description="Natural language question to generate SQL for.",
        min_length=1,
        examples=[
            "How many rooms with a square footage greater than 100 are in building 32?"
        ],
    )
    use_retrieved_context: bool = Field(
        default=True,
        description="Whether to use RAG-retrieved schema context.",
    )
    db: str = Field(
        default="dw",
        description="Database to target (dw, neutron, nova).",
    )
    execute: bool = Field(
        default=True,
        description="Whether to execute the generated SQL against the database.",
    )


class BenchmarkRequest(BaseModel):
    """Request body for POST /benchmark."""

    db: str = Field(
        default="dw",
        description="Database to benchmark against (dw, neutron, nova).",
    )
    num_samples: int = Field(
        default=25,
        description="Number of samples to evaluate.",
        ge=1,
        le=500,
    )
