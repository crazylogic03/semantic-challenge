# 🏢 Enterprise Text-to-SQL System

A **RAG-based Text-to-SQL pipeline** that converts natural language questions into SQL queries using semantic schema retrieval, LLM-powered generation, syntax validation, and database execution.

Built on the **[Beaver Dataset](https://huggingface.co/datasets/beaver-ai/beaver)** — an enterprise-grade benchmark with 381 tables across 3 real-world databases (MIT Data Warehouse, OpenStack Neutron, OpenStack Nova) and 7,978 question-SQL pairs.

---

## Architecture

```
User Question
      │
      ▼
┌─────────────────────┐
│  Schema Retrieval    │  FAISS + sentence-transformers (all-MiniLM-L6-v2)
│  381 table vectors   │  Cosine similarity search
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  SQL Generation      │  Gemini 2.5 Flash
│  Few-shot prompting  │  Schema-grounded, no hallucination
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  SQL Validation      │  sqlglot syntax checker
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  Database Execution  │  SQLite (381 tables from Beaver)
└──────────┬──────────┘
           │
           ▼
      FastAPI Response
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | FastAPI |
| Vector Search | FAISS (IndexFlatIP) |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) |
| LLM | Gemini 2.5 Flash |
| SQL Validation | sqlglot |
| Database | SQLite |
| Dataset | Beaver (HuggingFace) |
| Logging | Python logging (console + file) |
| Models | Pydantic v2 |

---

## Project Structure

```
semantic-challenge/
├── app/
│   ├── main.py                  # FastAPI app + startup lifecycle
│   ├── api/
│   │   ├── retrieve.py          # POST /retrieve
│   │   ├── generate_sql.py      # POST /generate-sql
│   │   └── benchmark.py         # POST /benchmark
│   ├── models/
│   │   ├── requests.py          # Pydantic request schemas
│   │   └── responses.py         # Pydantic response schemas
│   ├── retrieval/
│   │   ├── schema_loader.py     # Parquet → schema dictionaries
│   │   ├── embedder.py          # Sentence-transformer wrapper
│   │   └── retriever.py         # FAISS index + search
│   ├── llm/
│   │   ├── prompts.py           # Few-shot prompt templates
│   │   └── generator.py         # Gemini API client
│   ├── validation/
│   │   └── validator.py         # sqlglot syntax checker
│   ├── database/
│   │   ├── db.py                # SQLite creation from Beaver schemas
│   │   └── executor.py          # Safe query execution
│   ├── benchmark/
│   │   └── evaluator.py         # Recall, validity, accuracy metrics
│   └── utils/
│       ├── config.py            # Environment configuration
│       └── logger.py            # Structured logging
├── beaver-query/                # Beaver query parquet files
├── beaver-table/                # Beaver table schema parquet files
├── data/                        # SQLite database (auto-created)
├── logs/                        # Application logs (auto-created)
├── screenshots/                 # API screenshots for submission
├── requirements.txt
├── .env                         # API keys
└── README.md
```

---

## Setup

### 1. Clone and enter the project

```bash
git clone <your-repo-url>
cd semantic-challenge
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Gemini API key

Edit `.env`:

```env
GEMINI_API_KEY=your_key_here
```

Get a free key: https://aistudio.google.com/apikey

### 5. Start the server

```bash
uvicorn app.main:app --reload
```

On startup, the system automatically:
1. Loads 381 table schemas from the Beaver dataset
2. Builds a FAISS index with sentence-transformer embeddings
3. Creates a SQLite database with all table schemas

**Open:** http://localhost:8000/docs

---

## API Endpoints

### 1. `POST /retrieve`

Retrieves the most relevant tables for a question.

**Request:**
```json
{
  "question": "For each department, what is the total number of enrolled students?",
  "db": "dw",
  "top_k": 5
}
```

**Response:**
```json
{
  "retrieved_tables": ["STUDENT_DEPARTMENT", "STUDENT_DEGREE_PROGRAM", ...],
  "scores": [0.4469, 0.3775, ...],
  "confidence": 0.3861
}
```

### 2. `POST /generate-sql`

Full pipeline: retrieve schema → prompt Gemini → validate → execute.

**Request:**
```json
{
  "question": "How many rooms with square footage greater than 100 are in building 32?",
  "use_retrieved_context": true,
  "db": "dw",
  "execute": true
}
```

**Response:**
```json
{
  "sql": "SELECT COUNT(*) FROM SPACE_DETAIL WHERE BUILDING_KEY = 32 AND ROOM_SQUARE_FOOTAGE > 100;",
  "retrieved_tables": ["SPACE_DETAIL", "BUILDINGS", ...],
  "is_valid_syntax": true,
  "execution_result": {
    "columns": ["COUNT(*)"],
    "rows": [[0]],
    "row_count": 1,
    "execution_time_ms": 2.5
  },
  "error": null
}
```

### 3. `POST /benchmark`

Evaluates the system on Beaver dataset samples.

**Request:**
```json
{
  "db": "dw",
  "num_samples": 25
}
```

**Response:**
```json
{
  "total_queries": 25,
  "metrics": {
    "retrieval_recall_at_5": 0.36,
    "sql_syntax_validity_rate": 0.52,
    "sql_exact_match_accuracy": 0.0,
    "average_retrieval_latency_ms": 15.3,
    "average_generation_latency_ms": 4200.0
  },
  "sample_results": [...]
}
```

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **FAISS IndexFlatIP** | Sub-millisecond retrieval over 381 schemas. Inner product on L2-normalized vectors = cosine similarity. |
| **Gemini 2.5 Flash** | Free tier, fast inference, strong SQL generation. |
| **Few-shot prompting** | 3 examples from Beaver data teach the model to use provided schema columns, not hallucinate. |
| **sqlglot validation** | Catches syntax errors before execution. Multi-dialect support. |
| **SQLite** | Zero-config, single-file database. Schema created from Beaver table definitions. |
| **Default db="dw"** | Beaver's DW database has the most queries (5,787) and richest schema (97 tables). |

---

## Logging

All pipeline activity is logged to `logs/app.log`:

- Questions received
- Retrieved tables and similarity scores
- Full prompts sent to Gemini
- Raw LLM responses
- SQL validation results
- Execution results and timing
- Errors with context

---

## Metrics

| Metric | What it measures |
|--------|-----------------|
| `retrieval_recall_at_5` | % of ground-truth tables found in top-5 |
| `sql_syntax_validity_rate` | % of generated SQL passing syntax check |
| `sql_exact_match_accuracy` | % matching ground truth (normalized) |
| `average_retrieval_latency_ms` | Mean FAISS search time |
| `average_generation_latency_ms` | Mean Gemini response time |
