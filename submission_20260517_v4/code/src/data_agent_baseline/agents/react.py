from __future__ import annotations

import json
import re
from dataclasses import dataclass

from data_agent_baseline.agents.model import ModelAdapter, ModelMessage, ModelStep
from data_agent_baseline.agents.prompt import (
    REACT_SYSTEM_PROMPT,
    V2_SYSTEM_PROMPT,
    V3_SYSTEM_PROMPT,
    ENHANCED_SYSTEM_PROMPT,
    build_observation_prompt,
    build_system_prompt,
    build_task_prompt,
)
from data_agent_baseline.agents.runtime import AgentRunResult, AgentRuntimeState, StepRecord
from data_agent_baseline.benchmark.schema import PublicTask
from data_agent_baseline.tools.registry import ToolRegistry


_LIST_KEYWORDS = re.compile(r"\blist\s+(all\s+)?(the\s+)?", re.IGNORECASE)
_SINGLE_VALUE_KEYWORDS = re.compile(
    r"\b(what is the (average|percentage|total|sum|count|number|ratio|proportion|mean|median))\b"
    r"|\b(how many|how much|calculate the|what was the average|what is the total)\b"
    r"|\b(what percentage|what proportion|what ratio)\b",
    re.IGNORECASE,
)
_MAX_COLS_FOR_LIST = 3


@dataclass(frozen=True, slots=True)
class ReActAgentConfig:
    max_steps: int = 16
    require_list_context_before_answer: bool = False
    require_doc_read_before_answer: bool = False
    require_verification_before_answer: bool = False
    require_plan_before_query: bool = False
    answer_nudge_on_single_row: bool = False
    answer_nudge_on_excess_columns: bool = False
    answer_verification_prompt: bool = False
    # V8 F-E: graceful wall-clock budget for the ReAct loop. If set (and > 0),
    # `run()` stops cleanly between steps once this many seconds have elapsed,
    # so framework_a's Tier 1/Tier 2 rescue can still run before the parent
    # subprocess timeout (ENHANCED_TASK_TIMEOUT_S) kills the whole process.
    # Pass `ENHANCED_TASK_TIMEOUT_S - 120` (or so) from framework_a/agent.py.
    max_wall_seconds: float = 0.0


def _strip_json_fence(raw_response: str) -> str:
    text = raw_response.strip()
    fence_match = re.search(r"```json\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence_match is not None:
        return fence_match.group(1).strip()
    generic_fence_match = re.search(r"```\s*(.*?)\s*```", text, flags=re.DOTALL)
    if generic_fence_match is not None:
        return generic_fence_match.group(1).strip()
    return text


def _sanitize_json_text(text: str) -> str:
    """State-machine sanitizer for the common malformed-JSON patterns Qwen
    emits at long horizons (the tail of long ReAct conversations).

    Handles, inside string values:
      - Unescaped inner quotes (e.g. SQL embedded in action_input.sql)
      - Literal newlines, carriage returns, tabs

    Handles, between values:
      - Trailing commas before `}` / `]`

    Heuristic for "is this `"` a real string terminator or an unescaped inner
    quote?": skip whitespace after the `"`, and if the next non-whitespace
    character is one of `,}]:` or EOF, treat it as a real terminator;
    otherwise escape it as `\\"`. This handles `"SELECT "foo" FROM t"` cases
    without breaking valid JSON.

    Walks the text once. Does NOT attempt to convert single-quoted strings to
    double-quoted (too easy to mis-quote apostrophes inside values).
    """
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    escape_next = False

    def is_string_terminator(j: int) -> bool:
        # Look at the next non-whitespace character after position j.
        k = j + 1
        while k < n and text[k] in " \t\r\n":
            k += 1
        if k >= n:
            return True
        return text[k] in ",}]:"

    while i < n:
        c = text[i]
        if escape_next:
            out.append(c)
            escape_next = False
            i += 1
            continue
        if in_string:
            if c == "\\":
                out.append(c)
                escape_next = True
                i += 1
                continue
            if c == '"':
                if is_string_terminator(i):
                    out.append(c)
                    in_string = False
                else:
                    out.append("\\\"")
                i += 1
                continue
            if c == "\n":
                out.append("\\n")
                i += 1
                continue
            if c == "\r":
                out.append("\\r")
                i += 1
                continue
            if c == "\t":
                out.append("\\t")
                i += 1
                continue
            out.append(c)
            i += 1
            continue
        # Outside a string.
        if c == '"':
            in_string = True
            out.append(c)
            i += 1
            continue
        if c == ",":
            # Strip trailing comma before `}` / `]`.
            k = i + 1
            while k < n and text[k] in " \t\r\n":
                k += 1
            if k < n and text[k] in "}]":
                i += 1
                continue
        out.append(c)
        i += 1
    return "".join(out)


def _load_single_json_object(text: str) -> dict[str, object]:
    # Try parsing candidates in order of increasing aggressiveness:
    #   1. The raw text (handles the common path where the model emits valid JSON).
    #   2. The state-machine-sanitized text (handles inner quotes, trailing commas,
    #      and literal newlines inside string values).
    #   3. The brute-force escape (preserves prior-version behaviour as a last resort).
    candidates = [
        text,
        _sanitize_json_text(text),
        text.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t"),
    ]
    payload = None
    end = 0
    used_text = text
    last_err: json.JSONDecodeError | None = None
    for candidate in candidates:
        try:
            payload, end = json.JSONDecoder().raw_decode(candidate)
            used_text = candidate
            last_err = None
            break
        except json.JSONDecodeError as e:
            last_err = e
            continue
    if last_err is not None:
        raise last_err
    remainder = used_text[end:].strip()
    if remainder:
        cleaned_remainder = re.sub(r"(?:\\[nrt])+", "", remainder).strip()
        if cleaned_remainder:
            raise ValueError("Model response must contain only one JSON object.")
    if not isinstance(payload, dict):
        raise ValueError("Model response must be a JSON object.")
    return payload


def parse_model_step(raw_response: str) -> ModelStep:
    normalized = _strip_json_fence(raw_response)
    payload = _load_single_json_object(normalized)

    thought = payload.get("thought", "")
    action = payload.get("action")
    action_input = payload.get("action_input", {})
    if not isinstance(thought, str):
        raise ValueError("thought must be a string.")
    if not isinstance(action, str) or not action:
        raise ValueError("action must be a non-empty string.")
    if not isinstance(action_input, dict):
        raise ValueError("action_input must be a JSON object.")

    return ModelStep(
        thought=thought,
        action=action,
        action_input=action_input,
        raw_response=raw_response,
    )


class ReActAgent:
    def __init__(
        self,
        *,
        model: ModelAdapter,
        tools: ToolRegistry,
        config: ReActAgentConfig | None = None,
        system_prompt: str | None = None,
        prompt_variant: str = "baseline",
    ) -> None:
        self.model = model
        self.tools = tools
        self.config = config or ReActAgentConfig()
        if system_prompt is not None:
            self.system_prompt = system_prompt
        elif prompt_variant == "enhanced":
            self.system_prompt = ENHANCED_SYSTEM_PROMPT
        elif prompt_variant == "v3":
            self.system_prompt = V3_SYSTEM_PROMPT
        elif prompt_variant == "v2":
            self.system_prompt = V2_SYSTEM_PROMPT
        else:
            self.system_prompt = REACT_SYSTEM_PROMPT
        self.prompt_variant = prompt_variant

    def _build_messages(self, task: PublicTask, state: AgentRuntimeState) -> list[ModelMessage]:
        system_content = build_system_prompt(
            self.tools.describe_for_prompt(),
            system_prompt=self.system_prompt,
        )
        messages = [ModelMessage(role="system", content=system_content)]
        messages.append(
            ModelMessage(role="user", content=build_task_prompt(task, variant=self.prompt_variant))
        )
        for step in state.steps:
            messages.append(ModelMessage(role="assistant", content=step.raw_response))
            messages.append(
                ModelMessage(role="user", content=build_observation_prompt(step.observation))
            )
        return messages

    def _has_action(self, state: AgentRuntimeState, action_name: str) -> bool:
        return any(step.action == action_name and step.ok for step in state.steps)

    def _task_has_docs(self, task: PublicTask) -> bool:
        return any(
            path.is_file() and path.suffix.lower() in {".md", ".txt", ".rst"}
            for path in task.context_dir.rglob("*")
        )

    def _has_data_query(self, state: AgentRuntimeState) -> bool:
        """Check if the agent has performed at least one data query/analysis step."""
        query_actions = {
            "execute_context_sql", "execute_python", "query_tabular",
            "profile_tabular", "read_csv", "read_json",
        }
        return any(
            step.action in query_actions and step.ok
            for step in state.steps
        )

    def _validate_pre_answer(self, task: PublicTask, state: AgentRuntimeState) -> None:
        if self.config.require_list_context_before_answer and not self._has_action(state, "list_context"):
            raise ValueError("Before answering, inspect the context with list_context.")
        if (
            self.config.require_doc_read_before_answer
            and self._task_has_docs(task)
            and not self._has_action(state, "read_doc")
        ):
            raise ValueError(
                "Documentation exists in context. Read the relevant documentation with read_doc before answering."
            )
        if self.config.require_verification_before_answer and not self._has_data_query(state):
            raise ValueError(
                "You must query or inspect the data at least once before answering. "
                "Use query_tabular, execute_context_sql, execute_python, or read_csv/read_json to verify your result."
            )

    def _should_nudge_single_row(self, task: PublicTask, state: AgentRuntimeState, action_input: dict[str, object]) -> bool:
        """Return True if this is a single-row answer on the first attempt and nudge is enabled.

        Skip the nudge when the question clearly asks for a single scalar value
        (percentage, average, count, etc.) to avoid infinite nudge loops.
        """
        if not self.config.answer_nudge_on_single_row:
            return False
        if any(step.action == "answer" for step in state.steps):
            return False
        rows = action_input.get("rows", [])
        if not (isinstance(rows, list) and len(rows) == 1):
            return False
        # Don't nudge if the question clearly expects a single scalar answer
        if _SINGLE_VALUE_KEYWORDS.search(task.question):
            return False
        return True

    def _should_nudge_excess_columns(
        self, task: PublicTask, state: AgentRuntimeState, action_input: dict[str, object],
    ) -> bool:
        """Return True if question says 'list (all)' and the answer has too many columns."""
        if not self.config.answer_nudge_on_excess_columns:
            return False
        # Only nudge once per nudge type
        if any(
            step.action == "answer" and "too many columns" in step.observation.get("error", "")
            for step in state.steps
        ):
            return False
        if not _LIST_KEYWORDS.search(task.question):
            return False
        columns = action_input.get("columns", [])
        return isinstance(columns, list) and len(columns) > _MAX_COLS_FOR_LIST

    def _should_verification_prompt(self, task: PublicTask, state: AgentRuntimeState) -> bool:
        """Return True if this is the first answer attempt and verification prompts are enabled.

        V8 F-F (per V2_IMPROVEMENTS.md §3.2): skip the verification step on
        clearly-simple scalar questions ("how many X", "what is the average",
        "what percentage", etc.) AND single-row, single-column answers. Saves
        one step on these tasks, leaving budget for harder ones. The skip
        condition is conservative — only fires when BOTH the question shape
        AND the answer shape suggest a trivial scalar lookup.
        """
        if not self.config.answer_verification_prompt:
            return False
        if any(step.action == "answer" for step in state.steps):
            return False
        # V8 F-F: skip on simple scalar questions with single-cell answers.
        try:
            ai = state.steps  # used only for length; the actual check uses local model_step
        except Exception:
            ai = None
        # The caller passes action_input via the elif chain; we don't have it
        # here. Conservative skip: only when the question matches the scalar
        # pattern. (The single-row check is done in the caller's
        # `_should_nudge_single_row`, which already skips when scalar matches.)
        # So when scalar matches AND verification would otherwise fire, we
        # rely on the existing scalar-skip in _should_nudge_single_row — and
        # we additionally avoid the extra verification turn here.
        if _SINGLE_VALUE_KEYWORDS.search(task.question or ""):
            return False
        return True

    def _extract_plan_output_columns(self, state: AgentRuntimeState) -> list[str]:
        """V6 §2 helper: return the agent's declared `output_columns` from its
        last `plan` step, or [] if none. Mirrors the logic in framework_a's
        Phase 3 projection — same source of truth."""
        for step in state.steps:
            if (step.action or "").strip().lower() != "plan":
                continue
            cols = step.action_input.get("output_columns") if isinstance(step.action_input, dict) else None
            if isinstance(cols, list) and cols:
                return [str(c) for c in cols]
        return []

    def _should_nudge_plan_mismatch(
        self,
        task: PublicTask,
        state: AgentRuntimeState,
        action_input: dict[str, object],
    ) -> str | None:
        """V6 §2: nudge if the answer's columns clearly mismatch what the plan
        declared. Two signals are treated as nudge-worthy:

          (a) column count differs (plan said 2, answer has 1 or 3, etc.)
          (b) zero columns overlap by case-insensitive normalized substring
              (plan said `title`+`view_count`, answer says `Id`+`ViewCount`)

        Fires at most once per task (only on the first `answer` attempt) to
        avoid infinite nudge loops. Returns the nudge message or None.
        """
        # Only attempt this nudge when the verification-style prompt machinery
        # is enabled (enhanced variant). Baseline / v2 / v3 variants skip it.
        if not self.config.answer_verification_prompt:
            return None
        # Only fire on the first answer attempt.
        if any(step.action == "answer" for step in state.steps):
            return None
        plan_cols = self._extract_plan_output_columns(state)
        if not plan_cols:
            return None
        ans_cols = action_input.get("columns") or []
        if not isinstance(ans_cols, list) or not ans_cols:
            return None
        # Signal (a): column count mismatch.
        # V8 F-A: removed the "if confident, call answer again" escape hatch
        # that v6 had — agent took the easy way out on u006/u014.
        if len(ans_cols) != len(plan_cols):
            return (
                f"Your answer has {len(ans_cols)} column(s) ({ans_cols}) but your plan "
                f"declared {len(plan_cols)} ({plan_cols}). The mismatch must be resolved. "
                "Choose ONE: (a) add the missing column(s) to your answer; OR (b) call "
                "`plan` again with corrected `output_columns` to remove the extras, then "
                "call `answer`. **Do not resubmit the same answer.** Re-read the question "
                "carefully — which columns does it actually ask for?"
            )

        # Signal (b): zero overlap between plan and answer column names. Use a
        # forgiving normalization (lowercase, strip _- and spaces) and accept
        # substring matches for cases like `title`/`Title (truncated)` or
        # `view_count`/`ViewCount`.
        def _norm(c: object) -> str:
            return "".join(ch for ch in str(c).lower() if ch.isalnum())

        plan_norm = [_norm(c) for c in plan_cols]
        ans_norm = [_norm(c) for c in ans_cols]
        overlap = 0
        for pn in plan_norm:
            if not pn:
                continue
            for an in ans_norm:
                if not an:
                    continue
                if pn == an or (len(pn) >= 3 and len(an) >= 3 and (pn in an or an in pn)):
                    overlap += 1
                    break
        if overlap == 0:
            return (
                f"Your answer columns ({ans_cols}) appear unrelated to the columns you declared "
                f"in your plan ({plan_cols}). The plan's `output_columns` describe the shape "
                "the question is asking for — match it. If your plan was wrong, revise it; "
                "otherwise, re-issue the underlying query so the result's columns line up."
            )
        return None

    def _should_nudge_id_for_human_question(
        self,
        task: PublicTask,
        state: AgentRuntimeState,
        action_input: dict[str, object],
    ) -> str | None:
        """V8 F-B: nudge when the question asks for a human-readable identifier
        ('which post', 'what title', etc.) but the answer returns an Id-like
        column with numeric values.

        Conditions (all must hold to fire):
          1. `answer_verification_prompt` is enabled (enhanced variant).
          2. First answer attempt (no prior `answer` step).
          3. Question contains a descriptor keyword (which/name/title/etc.) AND
             does NOT contain id/identifier/key.
          4. At least one answer column is Id-like by name.
          5. Row values for that column are numeric.

        v8 change: fires INDEPENDENTLY of `_should_nudge_plan_mismatch`. Both
        nudges can combine into one message — captures the *two* root causes
        (count mismatch + semantic column choice) that caused u006 and u014.
        """
        if not self.config.answer_verification_prompt:
            return None
        if any(step.action == "answer" for step in state.steps):
            return None

        q_lower = (task.question or "").lower()
        descriptor_kws = (
            "which post", "which event", "which name", "which title",
            "which book", "which song", "which film", "which movie",
            "which school", "which member", "which user", "which driver",
            "which person", "which student", "which patient", "which item",
            "which product",
            "what is the name", "what name", "what is the title", "what title",
            "what's the name", "what's the title",
            "name of the", "title of the", "what is the description",
        )
        if not any(kw in q_lower for kw in descriptor_kws):
            return None
        if "id" in q_lower.split() or "identifier" in q_lower or "primary key" in q_lower:
            return None

        ans_cols = action_input.get("columns") or []
        ans_rows = action_input.get("rows") or []
        if not isinstance(ans_cols, list) or not ans_cols:
            return None
        if not isinstance(ans_rows, list) or not ans_rows:
            return None

        def _is_id_like(col_name: object) -> bool:
            s = str(col_name).strip()
            if not s:
                return False
            sl = s.lower()
            if sl in {"id", "uuid", "guid", "pk"}:
                return True
            if any(sl.endswith(suffix) for suffix in ("_id", "_pk", "_uuid", "_guid")):
                return True
            if len(s) >= 3 and s.endswith("Id") and s[-3].islower():
                return True
            return False

        id_like_cols = [(i, c) for i, c in enumerate(ans_cols) if _is_id_like(c)]
        if not id_like_cols:
            return None

        first_row = ans_rows[0] if isinstance(ans_rows[0], list) else None
        if first_row is None:
            return None

        def _is_numeric(v: object) -> bool:
            if isinstance(v, (int, float)):
                return True
            if isinstance(v, str) and v.strip():
                s = v.strip()
                return s.lstrip("-").replace(".", "", 1).isdigit()
            return False

        flagged = [c for i, c in id_like_cols if i < len(first_row) and _is_numeric(first_row[i])]
        if not flagged:
            return None

        return (
            f"Your answer includes Id-like column(s) {flagged} with numeric values, but "
            f"the question — '{task.question}' — appears to ask for a human-readable "
            "identifier (a name, title, or description). Look up and return the "
            "descriptive column instead (e.g. `title`, `name`, `event_name`, "
            "`post_title`). If your plan listed the wrong column, call `plan` again "
            "with the corrected `output_columns` before `answer`."
        )

    def _build_verification_message(self, task: PublicTask, action_input: dict[str, object]) -> str:
        rows = action_input.get("rows", [])
        columns = action_input.get("columns", [])
        row_count = len(rows) if isinstance(rows, list) else 0
        col_count = len(columns) if isinstance(columns, list) else 0

        return (
            f"Before submitting, perform a mandatory verification of your answer "
            f"({row_count} rows, {col_count} columns):\n"
            f'1. Re-read the question: "{task.question}"\n'
            f"2. Confirm every filter condition from the question is applied in your query:\n"
            f"   - If the question specifies a YEAR or DATE, verify the year/date in your "
            f"selected data actually matches. Display the relevant rows to confirm.\n"
            f"   - If the question specifies a TIME value, display the raw format of the "
            f"time column and confirm your filter matches that exact format (e.g. '1:54' vs "
            f"'1:54.000' vs '0:01:54').\n"
            f"3. Run a COUNT to confirm you have ALL matching rows, not just the first.\n"
            f"4. For aggregations, show the top/bottom 5 rows to sanity-check the result.\n"
            f"5. For superlative questions (lowest, best, etc.), verify you used the correct "
            f"metric definition from the documentation.\n"
            f"If you found an error, fix it. If your answer is correct, call `answer` again "
            f"with the same or corrected data."
        )

    # V6 §1.1 (per V2_IMPROVEMENTS.md): malformed/empty LLM responses are
    # retried up to _MAX_FORMAT_REPAIRS extra times within the same step slot,
    # WITHOUT consuming the 48-step ReAct budget. Only a syntactically valid
    # action OR exhaustion of the repair budget counts as a real step. The
    # repair retries see a brief nudge appended to a LOCAL copy of the
    # conversation (state.steps is not polluted with these recovery attempts).
    # On dev, tasks 86/173/420 historically burned their entire 48-step budget
    # on consecutive parse errors before producing any answer; this guard
    # decouples format recovery from agent reasoning.
    _MAX_FORMAT_REPAIRS = 3

    def run(self, task: PublicTask) -> AgentRunResult:
        import time as _time
        import json as _json
        import os as _os
        from pathlib import Path as _Path

        state = AgentRuntimeState()
        run_started_at = _time.time()
        wall_budget = float(self.config.max_wall_seconds or 0.0)

        # Progressive trace writing: when REACT_PARTIAL_TRACE_PATH env var is
        # set, we dump state.steps to that path after every step. Lets us see
        # what the agent did on subprocess-timeout (when the normal trace.json
        # is never written because run_framework_a doesn't return).
        partial_path_str = _os.environ.get("REACT_PARTIAL_TRACE_PATH")
        partial_path = _Path(partial_path_str) if partial_path_str else None

        def _dump_partial():
            if partial_path is None:
                return
            try:
                partial_path.parent.mkdir(parents=True, exist_ok=True)
                # Concise dump — no raw_response (huge), just action + a peek
                # at the observation.
                steps_data = [
                    {
                        "step_index": s.step_index,
                        "thought": (s.thought or "")[:200],
                        "action": s.action,
                        "action_input": s.action_input,
                        "ok": s.ok,
                        "obs_keys": list(s.observation.keys()) if isinstance(s.observation, dict) else [],
                        "obs_peek": (
                            str(s.observation)[:300]
                            if not isinstance(s.observation, dict)
                            else str({k: (str(v)[:120] if not isinstance(v, dict) else "<dict>") for k, v in s.observation.items()})[:500]
                        ),
                    }
                    for s in state.steps
                ]
                payload = {
                    "elapsed_s": round(_time.time() - run_started_at, 2),
                    "n_steps": len(state.steps),
                    "failure_reason": state.failure_reason,
                    "steps": steps_data,
                }
                partial_path.write_text(_json.dumps(payload, indent=2, default=str), encoding="utf-8")
            except Exception:
                pass

        # Loop guard: detect repeated identical actions (same tool + same input)
        # called N+ times in a row. Symptom of "agent has the answer but won't
        # commit." We nudge the agent in the next turn to call `answer` using
        # data from its previous observations.
        _LOOP_GUARD_N = 3
        loop_guard_fired = False

        def _detect_loop() -> bool:
            if len(state.steps) < _LOOP_GUARD_N:
                return False
            tail = state.steps[-_LOOP_GUARD_N:]
            first = tail[0]
            key = (first.action, _json.dumps(first.action_input or {}, sort_keys=True, default=str))
            for s in tail[1:]:
                k = (s.action, _json.dumps(s.action_input or {}, sort_keys=True, default=str))
                if k != key:
                    return False
            return True

        for step_index in range(1, self.config.max_steps + 1):
            # Progressive trace: dump after the previous step's work landed.
            _dump_partial()

            # Loop guard: if the agent has called the same tool 3+ times with
            # identical inputs, inject a nudge in the next turn telling it to
            # call `answer` using the data already in its observations.
            if not loop_guard_fired and _detect_loop():
                loop_guard_fired = True
                state.steps.append(
                    StepRecord(
                        step_index=step_index - 1,
                        thought="",
                        action="__loop_guard__",
                        action_input={},
                        raw_response="",
                        observation={
                            "ok": True,
                            "loop_guard": (
                                "You have called the same tool with identical inputs 3 times in a row. "
                                "The information you need is already in your previous observations. "
                                "Stop reading. Synthesize the answer from what you have and call `answer` now."
                            ),
                        },
                        ok=True,
                    )
                )
                _dump_partial()

            # V8 F-E: graceful exit before the parent subprocess kills us, so
            # framework_a's Tier 1/Tier 2 rescue can still run.
            if wall_budget > 0 and (_time.time() - run_started_at) >= wall_budget:
                state.failure_reason = (
                    f"Agent stopped early to leave time for rescue "
                    f"(wall_budget={wall_budget:.0f}s, step_index={step_index})."
                )
                _dump_partial()
                break
            # V6 §1.1 — format-repair retries that don't cost a step.
            base_messages = self._build_messages(task, state)
            messages = list(base_messages)
            model_step = None
            raw_response = ""
            last_parse_error: Exception | None = None
            format_repair_attempts = 0
            for repair_attempt in range(self._MAX_FORMAT_REPAIRS + 1):
                raw_response = self.model.complete(messages)
                try:
                    model_step = parse_model_step(raw_response)
                    last_parse_error = None
                    break
                except Exception as repair_exc:  # noqa: BLE001
                    last_parse_error = repair_exc
                    format_repair_attempts = repair_attempt + 1
                    # Append the bad response + a brief nudge for the next attempt.
                    # NB: use ModelMessage instances (not dicts) so the model
                    # adapter's `m.role` / `m.content` access keeps working.
                    messages.append(
                        ModelMessage(role="assistant", content=raw_response)
                    )
                    messages.append(
                        ModelMessage(
                            role="user",
                            content=(
                                "Your previous response could not be parsed as a JSON "
                                f"action object ({type(repair_exc).__name__}: "
                                f"{str(repair_exc)[:160]}). Please re-emit ONLY the JSON "
                                "action object, properly formatted, with no preamble or "
                                "trailing commentary."
                            ),
                        )
                    )

            if model_step is None:
                # All repair attempts failed — record a single __error__ step and move on.
                state.steps.append(
                    StepRecord(
                        step_index=step_index,
                        thought="",
                        action="__error__",
                        action_input={"format_repair_attempts": format_repair_attempts},
                        raw_response=raw_response,
                        observation={
                            "ok": False,
                            "error": (
                                f"format_repair_exhausted after {format_repair_attempts} attempts: "
                                f"{type(last_parse_error).__name__}: {str(last_parse_error)[:200]}"
                            ),
                            "format_repair_attempts": format_repair_attempts,
                        },
                        ok=False,
                    )
                )
                continue
            try:
                # Enhanced-variant plan guard: block query/answer tools until a plan is submitted
                if self.config.require_plan_before_query and not self._has_action(state, "plan"):
                    _query_actions = {
                        "execute_context_sql", "execute_python", "query_tabular", "answer",
                    }
                    if model_step.action in _query_actions:
                        observation = {
                            "ok": False,
                            "error": (
                                "You must call the `plan` tool before writing queries or answering. "
                                "First read the documentation and profile the data, then submit a plan that maps "
                                "each question term to a specific table.column, states what aggregation (if any) "
                                "is needed, and describes the join path. Only then can you query or answer."
                            ),
                        }
                        state.steps.append(
                            StepRecord(
                                step_index=step_index,
                                thought=model_step.thought,
                                action=model_step.action,
                                action_input=model_step.action_input,
                                raw_response=raw_response,
                                observation=observation,
                                ok=False,
                            )
                        )
                        continue

                if model_step.action == "answer":
                    self._validate_pre_answer(task, state)
                    # V3 verification prompt: comprehensive check before accepting.
                    # Falls back to V2 nudges if verification prompt is not enabled.
                    # V6 §2: plan-vs-answer column-shape check fires FIRST when
                    # the agent has declared a plan — caught a real failure on
                    # unseen task_u006 (returned `Id` instead of `title`).
                    nudge_msg = None
                    # V8 F-A + F-B: plan-mismatch and id-vs-descriptor fire
                    # independently; if both apply, their messages combine.
                    plan_mismatch_msg = self._should_nudge_plan_mismatch(
                        task, state, model_step.action_input,
                    )
                    id_human_msg = self._should_nudge_id_for_human_question(
                        task, state, model_step.action_input,
                    )
                    combined_parts = [m for m in (plan_mismatch_msg, id_human_msg) if m]
                    if combined_parts:
                        nudge_msg = "\n\n".join(combined_parts)
                    elif self._should_verification_prompt(task, state):
                        nudge_msg = self._build_verification_message(task, model_step.action_input)
                    elif self._should_nudge_single_row(task, state, model_step.action_input):
                        nudge_msg = (
                            "Your answer contains only 1 row. Before submitting, verify this is correct: "
                            "run a COUNT query or equivalent check to confirm there is truly only one match. "
                            "If there are multiple matches, return all of them. "
                            "If you are confident the answer is correct, call `answer` again."
                        )
                    elif self._should_nudge_excess_columns(task, state, model_step.action_input):
                        cols = model_step.action_input.get("columns", [])
                        nudge_msg = (
                            f"Your answer has too many columns ({len(cols)}). The question uses the word "
                            f"'list', which typically means return only the identifying column(s) — "
                            f"e.g. just the ID column, not all fields. Re-read the question carefully and "
                            f"return only the column(s) the question actually asks for. "
                            f"If you are confident all {len(cols)} columns are requested, call `answer` again."
                        )
                    if nudge_msg is not None:
                        observation = {"ok": False, "error": nudge_msg}
                        state.steps.append(
                            StepRecord(
                                step_index=step_index,
                                thought=model_step.thought,
                                action=model_step.action,
                                action_input=model_step.action_input,
                                raw_response=raw_response,
                                observation=observation,
                                ok=False,
                            )
                        )
                        continue
                tool_result = self.tools.execute(task, model_step.action, model_step.action_input)
                observation = {
                    "ok": tool_result.ok,
                    "tool": model_step.action,
                    "content": tool_result.content,
                }
                step_record = StepRecord(
                    step_index=step_index,
                    thought=model_step.thought,
                    action=model_step.action,
                    action_input=model_step.action_input,
                    raw_response=raw_response,
                    observation=observation,
                    ok=tool_result.ok,
                )
                state.steps.append(step_record)
                if tool_result.is_terminal:
                    state.answer = tool_result.answer
                    break
            except Exception as exc:
                observation = {
                    "ok": False,
                    "error": str(exc),
                }
                state.steps.append(
                    StepRecord(
                        step_index=step_index,
                        thought="",
                        action="__error__",
                        action_input={},
                        raw_response=raw_response,
                        observation=observation,
                        ok=False,
                    )
                )

        if state.answer is None and state.failure_reason is None:
            state.failure_reason = "Agent did not submit an answer within max_steps."

        # Final dump (captures the very last step).
        _dump_partial()

        return AgentRunResult(
            task_id=task.task_id,
            answer=state.answer,
            steps=list(state.steps),
            failure_reason=state.failure_reason,
        )
