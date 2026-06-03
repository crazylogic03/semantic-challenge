"""
POST /benchmark — evaluates the system on Beaver dataset samples.
"""

import time
from fastapi import APIRouter, HTTPException
from app.models.requests import BenchmarkRequest
from app.models.responses import BenchmarkResponse, BenchmarkMetrics
from app.benchmark.evaluator import run_benchmark
from app.utils.logger import logger

router = APIRouter(tags=["Benchmark"])


@router.post(
    "/benchmark",
    response_model=BenchmarkResponse,
    summary="Benchmark the system",
    description=(
        "Evaluates the full pipeline on a sample of Beaver dataset queries. "
        "Reports retrieval recall@5, SQL syntax validity, exact match accuracy, "
        "and latency metrics."
    ),
)
async def benchmark(request: BenchmarkRequest) -> BenchmarkResponse:
    start = time.time()
    logger.info(f"POST /benchmark | db={request.db} samples={request.num_samples}")

    try:
        result = run_benchmark(db=request.db, num_samples=request.num_samples)
        logger.info(f"  Benchmark done in {round((time.time() - start) * 1000)}ms")

        return BenchmarkResponse(
            total_queries=result["total_queries"],
            metrics=BenchmarkMetrics(**result["metrics"]),
            sample_results=result.get("sample_results"),
        )

    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
