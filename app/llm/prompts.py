"""
Prompt templates for SQL generation.

Uses few-shot examples from the Beaver dataset (MIT data warehouse)
to guide Gemini toward accurate, schema-grounded SQL.
"""

SYSTEM_PROMPT = """You are an expert SQL query generator for enterprise databases.
You will be given a database schema and a natural language question.
Your job is to write a single, correct SQL query that answers the question.

STRICT RULES — you MUST follow all of these:
1. Output ONLY the SQL query. No explanations. No markdown fences. No commentary.
2. Use ONLY the tables and columns listed in the schema below. Do NOT invent tables or columns.
3. Use standard SQL syntax compatible with SQLite.
4. Use table aliases for readability (e.g., sd for SPACE_DETAIL).
5. Use JOINs when the question requires data from multiple tables.
6. End the query with a semicolon.
7. If the question requires aggregation, use GROUP BY and HAVING correctly.
8. For string matching, use LIKE with appropriate wildcards.
9. Do NOT use functions that SQLite does not support (e.g., no STDDEV, no FILTER).
10. Write the COMPLETE query — do not truncate or abbreviate."""

FEW_SHOT_EXAMPLES = [
    {
        "schema": (
            "SPACE_DETAIL(BUILDING_KEY VARCHAR2, FLOOR_KEY VARCHAR2, "
            "ROOM_KEY VARCHAR2, ROOM_SQUARE_FOOTAGE NUMBER, BUILDING_ROOM VARCHAR2)\n"
            "SPACE_FLOOR(FLOOR_KEY VARCHAR2, FLOOR_NAME VARCHAR2, BUILDING_KEY VARCHAR2)"
        ),
        "question": (
            "How many rooms with a square footage greater than 100 are located "
            "on floors whose name contains the word 'Floor', and are in building 32?"
        ),
        "sql": (
            "SELECT COUNT(*) AS num_rooms "
            "FROM SPACE_DETAIL sd "
            "JOIN SPACE_FLOOR sf ON sd.FLOOR_KEY = sf.FLOOR_KEY "
            "WHERE sd.BUILDING_KEY = 32 "
            "AND sd.ROOM_SQUARE_FOOTAGE > 100 "
            "AND sf.FLOOR_NAME LIKE '%Floor%';"
        ),
    },
    {
        "schema": (
            "SIS_DEPARTMENT(DEPARTMENT_CODE VARCHAR2, DEPARTMENT_NAME VARCHAR2, "
            "SCHOOL_CODE VARCHAR2, SCHOOL_NAME VARCHAR2)\n"
            "LIBRARY_SUBJECT_OFFERED(OFFER_DEPT_CODE VARCHAR2, OFFER_DEPT_NAME VARCHAR2, "
            "SUBJECT_ID VARCHAR2, TERM_CODE VARCHAR2, NUM_ENROLLED_STUDENTS NUMBER, "
            "RESPONSIBLE_FACULTY_NAME VARCHAR2)"
        ),
        "question": (
            "For each department, what is the total number of enrolled students "
            "across all courses offered in terms starting with 2019?"
        ),
        "sql": (
            "SELECT sd.DEPARTMENT_NAME, SUM(lso.NUM_ENROLLED_STUDENTS) AS total_enrolled "
            "FROM SIS_DEPARTMENT sd "
            "JOIN LIBRARY_SUBJECT_OFFERED lso ON sd.DEPARTMENT_CODE = lso.OFFER_DEPT_CODE "
            "WHERE lso.TERM_CODE LIKE '2019%' "
            "GROUP BY sd.DEPARTMENT_NAME "
            "ORDER BY total_enrolled DESC;"
        ),
    },
    {
        "schema": (
            "AGENTS(id VARCHAR, agent_type VARCHAR, host TEXT, "
            "admin_state_up BOOLEAN, created_at DATETIME, heartbeat_timestamp DATETIME)"
        ),
        "question": "List all agents that are currently active, showing their type and host.",
        "sql": (
            "SELECT agent_type, host "
            "FROM AGENTS "
            "WHERE admin_state_up = 1;"
        ),
    },
]


def build_sql_prompt(question: str, schema_context: str) -> str:
    """
    Build the complete prompt for SQL generation.

    Combines the system instruction, few-shot examples, and the
    actual question with its retrieved schema context.
    """
    examples = ""
    for i, ex in enumerate(FEW_SHOT_EXAMPLES, 1):
        examples += (
            f"\n--- Example {i} ---\n"
            f"Schema:\n{ex['schema']}\n\n"
            f"Question: {ex['question']}\n\n"
            f"SQL: {ex['sql']}\n"
        )

    prompt = f"""{SYSTEM_PROMPT}

{examples}
--- Your Turn ---

Schema:
{schema_context}

Question: {question}

SQL:"""

    return prompt
