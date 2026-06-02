"""
POST /generate-sql — full RAG pipeline for Text-to-SQL generation.

Pipeline: Question → Retrieve schema → Prompt Gemini → Validate SQL → Execute on SQLite
"""

import time
from fastapi import APIRouter, HTTPException
from app.models.requests import GenerateSQLRequest
from app.models.responses import GenerateSQLResponse
from app.retrieval.retriever import retriever
from app.llm.generator import sql_generator
from app.validation.validator import validate_sql
from app.database.executor import execute_sql
from app.utils.logger import logger

router = APIRouter(tags=["SQL Generation"])


@router.post(
    "/generate-sql",
    response_model=GenerateSQLResponse,
    summary="Generate SQL from natural language",
    description=(
        "Full RAG pipeline: retrieves relevant schema via FAISS, generates SQL "
        "using Gemini 2.5 Flash, validates syntax with sqlglot, and optionally "
        "executes on SQLite."
    ),
)
async def generate_sql(request: GenerateSQLRequest) -> GenerateSQLResponse:
    start = time.time()
    logger.info(
        f"POST /generate-sql | question='{request.question[:80]}' "
        f"db={request.db} context={request.use_retrieved_context}"
    )

    try:
        # Step 1: Retrieve relevant tables
        retrieved_tables = []
        schema_context = ""

        if request.use_retrieved_context:
            result = retriever.retrieve(
                question=request.question,
                db=request.db,
                top_k=5,
            )
            retrieved_tables = result["retrieved_tables"]
            schema_context = "\n".join(
                detail["schema_text"] for detail in result["details"]
            )
            logger.info(f"  Schema context: {retrieved_tables}")

        # Step 2: Generate SQL via Gemini
        gen = sql_generator.generate_sql(
            question=request.question,
            schema_context=schema_context,
        )

        if gen["error"]:
            return GenerateSQLResponse(
                sql="",
                retrieved_tables=retrieved_tables,
                is_valid_syntax=False,
                error=gen["error"],
            )

        generated_sql = gen["sql"]

        # Step 3: Validate SQL syntax
        validation = validate_sql(generated_sql)
        is_valid = validation["is_valid_syntax"]
        logger.info(f"  Syntax valid: {is_valid}")

        # Step 4: Execute (if requested and SQL is valid)
        execution_result = None
        if request.execute and is_valid:
            exec_result = execute_sql(generated_sql)
            if exec_result["success"]:
                execution_result = {
                    "columns": exec_result["columns"],
                    "rows": exec_result["rows"][:20],
                    "row_count": exec_result["row_count"],
                    "execution_time_ms": exec_result["execution_time_ms"],
                }
            else:
                execution_result = {
                    "error": exec_result["error"],
                    "execution_time_ms": exec_result["execution_time_ms"],
                }

        logger.info(f"  Pipeline completed in {round((time.time() - start) * 1000)}ms")

        return GenerateSQLResponse(
            sql=generated_sql,
            retrieved_tables=retrieved_tables,
            is_valid_syntax=is_valid,
            execution_result=execution_result,
            error=validation.get("error"),
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
