from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from data_agent_baseline.benchmark.schema import AnswerTable, PublicTask
from data_agent_baseline.tools.filesystem import (
    list_context_tree,
    read_csv_preview,
    read_doc_chunks,
    read_doc_preview,
    read_json_preview,
    resolve_context_path,
)
from data_agent_baseline.tools.python_exec import execute_python_code
from data_agent_baseline.tools.sqlite import execute_read_only_sql, inspect_sqlite_schema
from data_agent_baseline.tools.tabular import profile_tabular_file, query_tabular_file

EXECUTE_PYTHON_TIMEOUT_SECONDS = 30


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    ok: bool
    content: dict[str, Any]
    is_terminal: bool = False
    answer: AnswerTable | None = None


ToolHandler = Callable[[PublicTask, dict[str, Any]], ToolExecutionResult]


def _list_context(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    max_depth = int(action_input.get("max_depth", 4))
    return ToolExecutionResult(ok=True, content=list_context_tree(task, max_depth=max_depth))


def _read_csv(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_rows = int(action_input.get("max_rows", 20))
    return ToolExecutionResult(ok=True, content=read_csv_preview(task, path, max_rows=max_rows))


def _read_json(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = str(action_input["path"])
    max_chars = int(action_input.get("max_chars", 4000))
    return ToolExecutionResult(ok=True, content=read_json_preview(task, path, max_chars=max_chars))


def _read_doc(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    """Read a markdown / text document. For small docs (under ~6 KB) the full
    content is returned. For larger docs, top-K BM25-ranked sections are
    returned against the supplied `query` (defaults to the task question)
    so that the agent never carries the whole doc in its context."""
    path = str(action_input["path"])
    raw_query = action_input.get("query")
    query = str(raw_query).strip() if raw_query else task.question
    top_k = int(action_input.get("top_k", 3))
    max_chunk_chars = int(action_input.get("max_chunk_chars", 2000))
    return ToolExecutionResult(
        ok=True,
        content=read_doc_chunks(
            task, path, query=query, top_k=top_k, max_chunk_chars=max_chunk_chars,
        ),
    )


def _inspect_sqlite_schema(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = resolve_context_path(task, str(action_input["path"]))
    return ToolExecutionResult(ok=True, content=inspect_sqlite_schema(path))


def _execute_context_sql(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = resolve_context_path(task, str(action_input["path"]))
    sql = str(action_input["sql"])
    limit = int(action_input.get("limit", 200))
    return ToolExecutionResult(ok=True, content=execute_read_only_sql(path, sql, limit=limit))


def _execute_python(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    code = str(action_input["code"])
    content = execute_python_code(
        context_root=task.context_dir,
        code=code,
        timeout_seconds=EXECUTE_PYTHON_TIMEOUT_SECONDS,
    )
    return ToolExecutionResult(ok=bool(content.get("success")), content=content)


def _profile_tabular(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = resolve_context_path(task, str(action_input["path"]))
    max_columns = int(action_input.get("max_columns", 20))
    max_example_values = int(action_input.get("max_example_values", 5))
    table_name = action_input.get("table_name")
    return ToolExecutionResult(
        ok=True,
        content=profile_tabular_file(
            path,
            max_columns=max_columns,
            max_example_values=max_example_values,
            table_name=table_name,
        ),
    )


def _query_tabular(task: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    path = resolve_context_path(task, str(action_input["path"]))
    sql = str(action_input["sql"])
    limit = int(action_input.get("limit", 200))
    table_name = action_input.get("table_name")
    return ToolExecutionResult(ok=True, content=query_tabular_file(path, sql, limit=limit, table_name=table_name))


def _plan(_: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    """Record the agent's query plan with ambiguity detection."""
    term_mapping = action_input.get("term_mapping", {})
    aggregation = action_input.get("aggregation", "none")
    join_path = action_input.get("join_path", "")
    output_columns = action_input.get("output_columns", [])
    ambiguous_terms = action_input.get("ambiguous_terms", {})

    if not term_mapping:
        raise ValueError(
            "plan.term_mapping is required. Map each question term to table.column. "
            "Example: {\"cost\": \"budget.cost\", \"event\": \"event.event_name\"}"
        )

    has_ambiguity = bool(ambiguous_terms)

    if has_ambiguity:
        reminder = (
            "Plan recorded with AMBIGUOUS TERMS detected. Before running your main query, "
            "you MUST test each ambiguous mapping with a quick COUNT(*) or sample query to "
            "determine which interpretation is correct. Compare the result counts and pick "
            "the one that produces a reasonable number of rows for the question. "
            "Then proceed with the winning interpretation."
        )
    else:
        reminder = (
            "Plan recorded — all mappings are clear. Proceed with your query. "
            "If results are surprising, revisit the plan."
        )

    return ToolExecutionResult(
        ok=True,
        content={
            "status": "plan_recorded",
            "term_mapping": term_mapping,
            "ambiguous_terms": ambiguous_terms,
            "has_ambiguity": has_ambiguity,
            "aggregation": aggregation,
            "join_path": join_path,
            "output_columns": output_columns,
            "reminder": reminder,
        },
    )


def _answer(_: PublicTask, action_input: dict[str, Any]) -> ToolExecutionResult:
    columns = action_input.get("columns")
    rows = action_input.get("rows")
    if not isinstance(columns, list) or not columns or not all(isinstance(item, str) for item in columns):
        raise ValueError("answer.columns must be a non-empty list of strings.")
    if not isinstance(rows, list):
        raise ValueError("answer.rows must be a list.")

    normalized_rows: list[list[Any]] = []
    for row in rows:
        if not isinstance(row, list):
            raise ValueError("Each answer row must be a list.")
        if len(row) != len(columns):
            raise ValueError("Each answer row must match the number of columns.")
        normalized_rows.append(list(row))

    answer = AnswerTable(columns=list(columns), rows=normalized_rows)
    return ToolExecutionResult(
        ok=True,
        content={
            "status": "submitted",
            "column_count": len(columns),
            "row_count": len(normalized_rows),
        },
        is_terminal=True,
        answer=answer,
    )


@dataclass(slots=True)
class ToolRegistry:
    specs: dict[str, ToolSpec]
    handlers: dict[str, ToolHandler]

    def describe_for_prompt(self) -> str:
        lines = []
        for name in sorted(self.specs):
            spec = self.specs[name]
            lines.append(f"- {spec.name}: {spec.description}")
            lines.append(f"  input_schema: {spec.input_schema}")
        return "\n".join(lines)

    def execute(self, task: PublicTask, action: str, action_input: dict[str, Any]) -> ToolExecutionResult:
        if action not in self.handlers:
            raise KeyError(f"Unknown tool: {action}")
        return self.handlers[action](task, action_input)


def create_default_tool_registry() -> ToolRegistry:
    specs = {
        "answer": ToolSpec(
            name="answer",
            description="Submit the final answer table. This is the only valid terminating action.",
            input_schema={
                "columns": ["column_name"],
                "rows": [["value_1"]],
            },
        ),
        "execute_context_sql": ToolSpec(
            name="execute_context_sql",
            description="Run a read-only SQL query against a sqlite/db file inside context.",
            input_schema={"path": "relative/path/to/file.sqlite", "sql": "SELECT ...", "limit": 200},
        ),
        "execute_python": ToolSpec(
            name="execute_python",
            description=(
                "Execute arbitrary Python code with the task context directory as the "
                "working directory. The tool returns the code's captured stdout as `output`. "
                f"The execution timeout is fixed at {EXECUTE_PYTHON_TIMEOUT_SECONDS} seconds."
            ),
            input_schema={
                "code": "import os\nprint(sorted(os.listdir('.')))",
            },
        ),
        "inspect_sqlite_schema": ToolSpec(
            name="inspect_sqlite_schema",
            description="Inspect tables and columns in a sqlite/db file inside context.",
            input_schema={"path": "relative/path/to/file.sqlite"},
        ),
        "list_context": ToolSpec(
            name="list_context",
            description="List files and directories available under context.",
            input_schema={"max_depth": 4},
        ),
        "plan": ToolSpec(
            name="plan",
            description=(
                "Submit a query plan BEFORE writing any queries. You must call this after "
                "reading documentation and profiling the data, but before execute_context_sql, "
                "query_tabular, execute_python, or answer. The plan maps question terms to "
                "specific table.column references and flags any ambiguous mappings. "
                "If ambiguous_terms is non-empty, you MUST test each hypothesis with a quick "
                "COUNT(*) query before proceeding with the main query."
            ),
            input_schema={
                "term_mapping": {"<question_term>": "<table.column>"},
                "ambiguous_terms": {
                    "<term>": {
                        "hypothesis_a": "<table.column> — interpretation A",
                        "hypothesis_b": "<table.column> — interpretation B",
                    },
                },
                "aggregation": "none | AVG | SUM | COUNT | MIN | MAX (and what to group by)",
                "join_path": "table_a JOIN table_b ON a.id = b.id",
                "output_columns": ["column_1", "column_2"],
            },
        ),
        "read_csv": ToolSpec(
            name="read_csv",
            description="Read a preview of a CSV file inside context.",
            input_schema={"path": "relative/path/to/file.csv", "max_rows": 20},
        ),
        "read_doc": ToolSpec(
            name="read_doc",
            description=(
                "Read a text-like document inside context. Small docs (under ~6 KB) come back "
                "in full. For larger docs you get the top-K BM25-ranked sections against `query` "
                "(defaults to the task question if omitted) — the full doc never enters your "
                "message history. To retrieve by a specific key (e.g. a person's id or a code), "
                "pass that key as `query`."
            ),
            input_schema={
                "path": "relative/path/to/file.md",
                "query": "(optional) named entity, id, or key phrase to retrieve against",
                "top_k": 3,
                "max_chunk_chars": 2000,
            },
        ),
        "read_json": ToolSpec(
            name="read_json",
            description="Read a preview of a JSON file inside context.",
            input_schema={"path": "relative/path/to/file.json", "max_chars": 4000},
        ),
        "profile_tabular": ToolSpec(
            name="profile_tabular",
            description=(
                "Profile a CSV, tabular JSON, or SQLite .db file inside context. Returns row count, "
                "column types, null counts, distinct counts, and sample values. For .db files, profiles "
                "all tables unless table_name is specified."
            ),
            input_schema={
                "path": "relative/path/to/file.csv",
                "max_columns": 20,
                "max_example_values": 5,
                "table_name": "(optional) for .db files, profile a specific table",
            },
        ),
        "query_tabular": ToolSpec(
            name="query_tabular",
            description=(
                "Run a read-only SQL query over a CSV, tabular JSON, or SQLite .db file inside context. "
                "For CSV/JSON the file is exposed as table `t`. For .db files, use actual table names."
            ),
            input_schema={
                "path": "relative/path/to/file.csv",
                "sql": "SELECT * FROM t LIMIT 5",
                "limit": 200,
                "table_name": "(optional) for .db files with single-table queries",
            },
        ),
    }
    handlers = {
        "answer": _answer,
        "execute_context_sql": _execute_context_sql,
        "execute_python": _execute_python,
        "inspect_sqlite_schema": _inspect_sqlite_schema,
        "list_context": _list_context,
        "plan": _plan,
        "profile_tabular": _profile_tabular,
        "query_tabular": _query_tabular,
        "read_csv": _read_csv,
        "read_doc": _read_doc,
        "read_json": _read_json,
    }
    return ToolRegistry(specs=specs, handlers=handlers)
