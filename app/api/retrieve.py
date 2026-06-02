"""
POST /retrieve — finds the most relevant tables for a natural language question.
"""

import time
from fastapi import APIRouter, HTTPException
from app.models.requests import RetrieveRequest
from app.models.responses import RetrieveResponse
from app.retrieval.retriever import retriever
from app.utils.logger import logger

router = APIRouter(tags=["Retrieval"])


@router.post(
    "/retrieve",
    response_model=RetrieveResponse,
    summary="Retrieve relevant tables",
    description=(
        "Given a natural language question, returns the top-K most relevant "
        "database tables using FAISS vector search over schema embeddings."
    ),
)
async def retrieve_tables(request: RetrieveRequest) -> RetrieveResponse:
    start = time.time()
    logger.info(f"POST /retrieve | question='{request.question[:80]}' db={request.db}")

    try:
        result = retriever.retrieve(
            question=request.question,
            db=request.db,
            top_k=request.top_k,
        )

        logger.info(
            f"  Retrieved {len(result['retrieved_tables'])} tables in "
            f"{round((time.time() - start) * 1000)}ms"
        )

        return RetrieveResponse(
            retrieved_tables=result["retrieved_tables"],
            scores=result["scores"],
            confidence=result["confidence"],
        )

    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
