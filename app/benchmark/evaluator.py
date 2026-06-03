"""
Benchmark Evaluator — measures retrieval recall, SQL validity, and generation quality.

Runs the full pipeline (retrieve → generate → validate) on a sample of
Beaver dataset queries and computes aggregate metrics.
"""

import re
import time

from app.retrieval.schema_loader import schema_loader, SchemaLoader
from app.retrieval.retriever import retriever
from app.llm.generator import sql_generator
from app.validation.validator import validate_sql
from app.utils.logger import logger

# Free-tier Gemini: 5 requests/minute. We add a delay to stay under the limit.
RATE_LIMIT_DELAY = 13  # seconds between Gemini calls


def normalize_sql(sql: str) -> str:
    """Normalize SQL for comparison: lowercase, collapse whitespace, strip semicolons."""
    if not sql:
        return ""
    s = sql.strip().lower()
    s = re.sub(r"--.*$", "", s, flags=re.MULTILINE)
    s = re.sub(r"/\*.*?\*/", "", s, flags=re.DOTALL)
    s = re.sub(r"\s+", " ", s).strip().rstrip(";").strip()
    return s


def run_benchmark(db: str = "dw", num_samples: int = 25) -> dict:
    """
    Evaluate the pipeline on a random sample of Beaver queries.

    Returns dict with: total_queries, metrics, sample_results
    """
    logger.info(f"Benchmark starting: db={db}, n={num_samples}")

    # Find the right query dataframe
    queries_df = schema_loader.get_queries_for_db(db)
    if queries_df is None or queries_df.empty:
        for key in schema_loader.queries:
            if key.startswith(db):
                queries_df = schema_loader.queries[key]
                break

    if queries_df is None or queries_df.empty:
        return _empty_result()

    sample_df = queries_df.sample(n=min(num_samples, len(queries_df)), random_state=42)

    # Accumulators
    recall_scores = []
    syntax_valid = 0
    exact_matches = 0
    retrieval_times = []
    generation_times = []
    samples = []

    for idx, (_, row) in enumerate(sample_df.iterrows()):
        question = row["question"]
        gt_sql = row["sql"]
        gt_tables = _parse_tables(row)

        logger.info(f"  [{idx + 1}/{len(sample_df)}] {question[:60]}...")

        # Retrieval
        t0 = time.time()
        ret = retriever.retrieve(question, db=db, top_k=5)
        retrieval_ms = (time.time() - t0) * 1000
        retrieval_times.append(retrieval_ms)

        retrieved = ret["retrieved_tables"]

        # Recall@5
        if gt_tables:
            gt_set = {t.upper() for t in gt_tables}
            ret_set = {t.upper() for t in retrieved}
            recall = len(gt_set & ret_set) / len(gt_set)
        else:
            recall = 0.0
        recall_scores.append(recall)

        # SQL Generation (with rate-limit delay for Gemini free tier)
        if idx > 0:
            logger.debug(f"  Rate limit delay: {RATE_LIMIT_DELAY}s")
            time.sleep(RATE_LIMIT_DELAY)

        schema_ctx = "\n".join(r["schema_text"] for r in ret["details"])

        try:
            gen = sql_generator.generate_sql(question, schema_ctx)
            generated_sql = gen["sql"]
            gen_ms = gen["latency_ms"]
        except Exception as e:
            logger.error(f"  Generation error: {e}")
            generated_sql = ""
            gen_ms = 0.0
        generation_times.append(gen_ms)

        # Validation
        valid = validate_sql(generated_sql)["is_valid_syntax"]
        if valid:
            syntax_valid += 1

        # Exact match
        match = normalize_sql(generated_sql) == normalize_sql(gt_sql)
        if match:
            exact_matches += 1

        samples.append({
            "question": question[:100],
            "ground_truth_tables": gt_tables,
            "retrieved_tables": retrieved,
            "recall": round(recall, 4),
            "generated_sql": generated_sql[:200],
            "is_valid_syntax": valid,
            "is_exact_match": match,
        })

    total = len(sample_df)
    metrics = {
        "retrieval_recall_at_5": round(sum(recall_scores) / total, 4),
        "sql_syntax_validity_rate": round(syntax_valid / total, 4),
        "sql_exact_match_accuracy": round(exact_matches / total, 4),
        "average_retrieval_latency_ms": round(sum(retrieval_times) / total, 2),
        "average_generation_latency_ms": round(sum(generation_times) / total, 2),
    }

    logger.info(f"Benchmark results: {metrics}")
    return {"total_queries": total, "metrics": metrics, "sample_results": samples[:10]}


def _parse_tables(row) -> list:
    """Extract ground-truth tables from a query row."""
    tables = row.get("tables_parsed", [])
    if not tables or isinstance(tables, float):
        tables = SchemaLoader._safe_json_parse(row.get("tables", "[]"), [])
    return tables


def _empty_result():
    return {
        "total_queries": 0,
        "metrics": {
            "retrieval_recall_at_5": 0.0,
            "sql_syntax_validity_rate": 0.0,
            "sql_exact_match_accuracy": 0.0,
            "average_retrieval_latency_ms": 0.0,
            "average_generation_latency_ms": 0.0,
        },
        "sample_results": [],
    }
