from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from data_agent_baseline.agents.model import ModelAdapter, ModelMessage


CHALLENGER_PROMPT = """
You are reviewing another agent's work on a data analysis task. Your job is to
check the answer for common errors. You are NOT solving the task yourself.

Question: {question}

Agent's reasoning summary:
{reasoning_summary}

Agent's final answer:
- Columns: {columns}
- Rows ({row_count} total): {rows_preview}

Review for these common errors:
1. YEAR/DATE: If the question mentions a specific year or date, does the agent's
   data actually come from that year/date? A common error is selecting the wrong
   year (e.g., 2007 instead of 2008).
2. TIME FORMAT: If filtering by a time value, did the agent match the exact format
   stored in the database? (e.g., "1:54" vs "1:54.000" vs "0:01:54")
3. METRIC DEFINITION: Did the agent use the correct column/calculation for the
   metric? Check against the documentation if mentioned.
4. COMPLETENESS: Are there potentially more matching rows that the agent missed?
5. WRONG TABLE/COLUMN: Did the agent read from the correct table and column?

Respond with exactly one JSON object in a ```json fenced block:
- If the answer looks correct: {{"verdict": "accept"}}
- If you found a likely error: {{"verdict": "reject", "reason": "brief explanation of the error"}}

Do not attempt to solve the task yourself. Only review the given answer.
""".strip()


@dataclass(frozen=True, slots=True)
class ChallengerVerdict:
    accepted: bool
    reason: str | None


def _summarize_reasoning(steps: list[dict[str, Any]], *, max_steps: int = 6) -> str:
    """Summarize the agent's key reasoning steps for the challenger."""
    summary_lines = []
    for step in steps[-max_steps:]:
        action = step.get("action", "")
        thought = step.get("thought", "")
        if action == "__error__":
            continue
        line = f"- [{action}] {thought[:200]}"
        summary_lines.append(line)
    return "\n".join(summary_lines) if summary_lines else "(no reasoning steps)"


def _format_rows_preview(rows: list[list[Any]], *, max_rows: int = 10) -> str:
    """Format a preview of the answer rows."""
    if not rows:
        return "(empty)"
    preview = [str(row) for row in rows[:max_rows]]
    if len(rows) > max_rows:
        preview.append(f"... and {len(rows) - max_rows} more rows")
    return "\n".join(preview)


def run_challenger(
    *,
    challenger_model: ModelAdapter,
    question: str,
    steps: list[dict[str, Any]],
    answer_columns: list[str],
    answer_rows: list[list[Any]],
) -> ChallengerVerdict:
    """Run a challenger model to review the primary agent's answer."""
    reasoning_summary = _summarize_reasoning(steps)
    rows_preview = _format_rows_preview(answer_rows)

    prompt = CHALLENGER_PROMPT.format(
        question=question,
        reasoning_summary=reasoning_summary,
        columns=answer_columns,
        row_count=len(answer_rows),
        rows_preview=rows_preview,
    )

    messages = [ModelMessage(role="user", content=prompt)]
    raw_response = challenger_model.complete(messages)

    # Parse the response
    try:
        fence_match = re.search(r"```json\s*(.*?)\s*```", raw_response, flags=re.DOTALL)
        if fence_match:
            payload = json.loads(fence_match.group(1))
        else:
            payload = json.loads(raw_response.strip())

        verdict = payload.get("verdict", "accept")
        reason = payload.get("reason")
        return ChallengerVerdict(accepted=(verdict == "accept"), reason=reason)
    except (json.JSONDecodeError, AttributeError):
        # If we can't parse, default to accepting
        return ChallengerVerdict(accepted=True, reason=None)
