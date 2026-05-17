"""Framework A — enhanced-ReAct-based agent (adapter).

Historically this was a hand-rolled ReAct loop. We replaced it with the
enhanced variant of the production `src/data_agent_baseline/` harness because
its JSON-structured tool-use, observation/nudge loop, and richer tool library
(list_context, read_doc, profile_tabular, query_tabular, execute_python,
execute_context_sql) beat our custom parser by ~10-15 tasks on this benchmark.

This adapter preserves the public signature
    run_framework_a(task_dir, out_dir, llm, literal_flag)
so `run_experiment.py` needs no changes, and layers a small set of
generic polishes around the enhanced ReAct loop:

  - Phase 0 (pre-loop): long-context read — if the task is doc-heavy and the
    full doc fits in one prompt, answer directly and short-circuit the loop.
  - Phase 1 (pre-loop): filtered task copy with run-local guidance —
    drop scratch/leftover files, add `source_guidance.md` (provenance policy)
    and `data_study.md` (heuristic join report), then optionally chunk-extract
    long markdown into synthetic CSVs (shared/doc_extract.py) so the agent's
    tools can query them normally.
  - Phase 3 (post-loop): output-column projection — if the agent's answer has
    more columns than the plan declared, project down to the planned columns
    (the eval penalises extras).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

# Make the production harness importable.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from data_agent_baseline.agents.model import ModelMessage  # noqa: E402
from data_agent_baseline.config import AgentConfig, AppConfig, DatasetConfig, RunConfig  # noqa: E402
from data_agent_baseline.run.runner import run_single_task  # noqa: E402

from experiments.shared.doc_extract import maybe_extract_docs
from experiments.shared.doc_read import maybe_cheap_preflight, maybe_long_context_read
from experiments.shared.data_study import study_data
from experiments.shared.enrichment import enrich_task
from experiments.shared.llm import LLM
from experiments.shared.enhanced_tools import build_framework_a_tool_registry

# Tunables — pulled out of the function bodies so they're greppable.
MAX_TOKENS = 4000               # JSON tool-call output ceiling for the model adapter
MAX_ENHANCED_STEPS = 48         # ReAct loop budget per task
ENHANCED_TASK_TIMEOUT_S = 1500  # per-task wall clock for the enhanced ReAct loop


class _CountingAdapter:
    """Wraps our `LLM` wrapper so it satisfies the harness's ModelAdapter protocol while
    preserving the token-accounting counter across internal `complete()` calls."""

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def complete(self, messages: list[ModelMessage]) -> str:
        conv = [{"role": m.role, "content": m.content} for m in messages]
        # The harness's OpenAIModelAdapter doesn't pass max_tokens. Give the
        # model enough headroom that the fenced JSON tool-call object isn't
        # truncated mid-write.
        return self._llm.chat(conv, max_tokens=MAX_TOKENS)


def _project_result(columns: list, rows: list, expected_cols: list) -> tuple[list, list] | None:
    """Project (columns, rows) down to expected_cols by fuzzy name match.
    Returns (new_cols, new_rows) or None if projection doesn't reduce the column count."""
    if not expected_cols or not isinstance(expected_cols, list):
        return None
    if len(expected_cols) >= len(columns):
        return None
    used: set[int] = set()
    keep: list[int] = []
    for exp in expected_cols:
        exp_l = str(exp).lower().strip()
        if not exp_l:
            continue
        best = None
        for i, c in enumerate(columns):
            if i in used:
                continue
            if str(c).lower().strip() == exp_l:
                best = i
                break
        if best is None:
            for i, c in enumerate(columns):
                if i in used:
                    continue
                cl = str(c).lower().strip()
                if exp_l in cl or cl in exp_l:
                    best = i
                    break
        if best is None:
            return None
        used.add(best)
        keep.append(best)
    if len(keep) == len(columns):
        return None
    new_cols = [columns[i] for i in keep]
    new_rows = [[r[i] for i in keep] for r in rows]
    return new_cols, new_rows


def _extract_plan_output_columns(trace: dict) -> list[str]:
    """Scan the agent's step records for the `plan` tool call and extract its output_columns."""
    for step in trace.get("steps") or []:
        action = (step.get("action") or "").strip().lower()
        if action == "plan":
            action_input = step.get("action_input") or {}
            cols = action_input.get("output_columns") or []
            if isinstance(cols, list) and cols:
                return [str(c) for c in cols]
    return []


def _rewrite_prediction_csv(pred_path: Path, columns: list, rows: list) -> None:
    """Re-write prediction.csv using pandas to avoid quoting discrepancies."""
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(pred_path, index=False, encoding="utf-8")


def _try_tier2_consolidation(
    trace: dict,
    pred_path: Path,
    llm: "LLM",
    plan_cols: list[str],
) -> dict:
    """V6 §3 (per V2_IMPROVEMENTS.md §1.3 Tier 2): when Tier 1 rescue couldn't
    produce a usable answer, make ONE LLM call that consolidates the task's
    question + last few successful tool outputs + plan-declared output_columns
    into a final CSV. Parses the response and writes it as the prediction if
    successful. Fires only when Tier 1 missed entirely (i.e. no recoverable
    structured tool result), so it can never overwrite a Tier 1 success.
    """
    import io as _io

    question = trace.get("question") or ""
    if not question:
        return {"applied": False, "reason": "no_question"}

    # Gather up to 4 most-recent successful tool outputs.
    recent: list[dict] = []
    for step in reversed(trace.get("steps") or []):
        if not step.get("ok"):
            continue
        action = (step.get("action") or "").strip().lower()
        if action not in ("query_tabular", "execute_context_sql", "execute_python"):
            continue
        obs = step.get("observation") or {}
        content = obs.get("content")
        if not isinstance(content, dict):
            continue
        if action == "execute_python":
            stdout = content.get("output") or ""
            if not isinstance(stdout, str) or not stdout.strip():
                continue
            recent.append({"tool": action, "stdout": stdout[:1200]})
        else:
            cols = content.get("columns")
            rows = content.get("rows")
            if not isinstance(cols, list) or not cols or not isinstance(rows, list):
                continue
            recent.append({
                "tool": action,
                "columns": cols,
                "row_count": len(rows),
                "first_rows": rows[:5],
            })
        if len(recent) >= 4:
            break

    if not recent:
        return {"applied": False, "reason": "no_recent_tool_results"}

    cols_hint = repr(plan_cols) if plan_cols else "(unspecified)"
    prompt = (
        "You are consolidating intermediate results for a question that an agent could not finish.\n\n"
        f"Question: {question}\n\n"
        f"Required answer columns (from the agent's plan): {cols_hint}\n\n"
        "Recent successful tool outputs (most-recent first):\n"
        f"{json.dumps(recent, indent=2, default=str)[:3500]}\n\n"
        "Based on these results, produce the final answer as a CSV. Output ONLY the CSV "
        "(no preamble, no commentary, no markdown fences). The first line is the column "
        "header; subsequent lines are data rows. Match the plan's columns if specified. "
        "If the question expects a single value, output one column with one row."
    )
    try:
        response = llm.chat([{"role": "user", "content": prompt}], max_tokens=2000)
    except Exception as exc:
        return {"applied": False, "reason": f"llm_error: {type(exc).__name__}: {exc}"[:300]}
    if not response or not response.strip():
        return {"applied": False, "reason": "empty_llm_response"}

    # Strip code fences if present (LLM sometimes ignores the "no markdown" instruction).
    csv_text = response.strip()
    if csv_text.startswith("```"):
        lines = csv_text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        while lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        csv_text = "\n".join(lines).strip()

    try:
        df_t2 = pd.read_csv(_io.StringIO(csv_text), dtype=str, keep_default_na=False)
    except Exception as exc:
        return {
            "applied": False,
            "reason": f"csv_parse_error: {type(exc).__name__}: {str(exc)[:200]}",
            "response_preview": response[:200],
        }
    if df_t2.shape[1] == 0 or df_t2.shape[0] == 0:
        return {"applied": False, "reason": "csv_empty_or_no_rows", "response_preview": response[:200]}

    try:
        _rewrite_prediction_csv(pred_path, list(df_t2.columns), df_t2.values.tolist())
    except Exception as exc:
        return {"applied": False, "reason": f"write_failed: {type(exc).__name__}: {exc}"[:200]}

    return {
        "applied": True,
        "source": "llm_consolidation",
        "columns": list(df_t2.columns),
        "rowcount": int(df_t2.shape[0]),
        "input_tool_outputs": len(recent),
        "response_chars": len(response),
    }


def _try_trace_rescue(trace: dict, pred_path: Path) -> dict:
    """V4 Tier 1 trace rescue (per `V2_IMPROVEMENTS.md` §1.3).

    Walks `trace["steps"]` in reverse looking for a recoverable tool result.
    Two sources accepted, both gated on `ok=True`:

      1. `query_tabular` / `execute_context_sql` — `observation.content` is a
         dict with `columns: [...]` and `rows: [[...]]`; written directly.
      2. `execute_python` — `observation.content` is a dict with
         `success: True` and `output: <stdout text>`. If the stdout parses as
         a non-empty CSV (header + ≥1 data row), we use that. Otherwise we
         skip this step and try earlier ones.

    Returns a small dict describing what happened (rescued / source / step
    index / columns / rowcount, or `reason` if no candidate). The caller
    stores this in the trace as `tier1_rescue_applied`.
    """
    import io  # local import: keeps the module import surface small

    steps = trace.get("steps") or []
    for step in reversed(steps):
        if not step.get("ok"):
            continue
        action = (step.get("action") or "").strip().lower()
        obs = step.get("observation") or {}
        content = obs.get("content")
        if not isinstance(content, dict):
            continue

        # Source 1: structured tabular tool output.
        if action in ("query_tabular", "execute_context_sql"):
            columns = content.get("columns")
            rows = content.get("rows")
            if not isinstance(columns, list) or not columns:
                continue
            if not isinstance(rows, list) or not rows:
                continue
            try:
                _rewrite_prediction_csv(pred_path, list(columns), [list(r) for r in rows])
            except Exception as exc:
                return {"error": f"rescue_write_failed: {type(exc).__name__}: {exc}"[:300]}
            return {
                "rescued": True,
                "from_step_index": step.get("step_index"),
                "from_action": action,
                "source": "tabular",
                "columns": list(columns),
                "rowcount": len(rows),
            }

        # Source 2: execute_python stdout that parses as CSV. The agent is
        # prompted to print CSV-shaped output; a successful run that printed
        # such output is a credible last-resort answer. Non-CSV stdout is
        # silently skipped so earlier candidates can still be found.
        if action == "execute_python":
            if not content.get("success"):
                continue
            stdout = content.get("output")
            if not isinstance(stdout, str) or not stdout.strip():
                continue
            try:
                df_py = pd.read_csv(io.StringIO(stdout), dtype=str, keep_default_na=False)
            except Exception:
                continue
            if df_py.shape[1] == 0 or df_py.shape[0] == 0:
                continue
            try:
                _rewrite_prediction_csv(pred_path, list(df_py.columns), df_py.values.tolist())
            except Exception as exc:
                return {"error": f"rescue_write_failed_python: {type(exc).__name__}: {exc}"[:300]}
            return {
                "rescued": True,
                "from_step_index": step.get("step_index"),
                "from_action": action,
                "source": "python_stdout",
                "columns": list(df_py.columns),
                "rowcount": int(df_py.shape[0]),
            }
    return {"rescued": False, "reason": "no_candidate_tool_step"}


def _should_copy_into_enhanced_context(file_info: dict[str, Any]) -> bool:
    """Predicate: should this manifest file be copied into the agent's filtered context?

    Note: source-tree `_extracted_*` files are skipped *before* this predicate
    is consulted (see `_make_enhanced_task_copy`); that rule lives there because
    fresh extractions are written directly into the filtered copy.
    """
    rel_path = str(file_info.get("rel_path") or "")
    stem = Path(rel_path).stem.lower()

    if file_info.get("is_scratch"):
        return False
    # Helper tables that look like alternate joins/parses often drag the agent toward
    # benchmark-specific leftovers instead of the smaller canonical sources.
    if file_info.get("is_derived_helper"):
        if "extracted" in stem or "parsed" in stem or "_with_" in stem:
            return False
    return True


def _make_enhanced_task_copy(task_dir: Path, manifest: dict[str, Any], temp_root: Path) -> tuple[Path, dict[str, list[str]]]:
    """Create a filtered task copy so the agent only sees preferred context files."""
    copied: list[str] = []
    skipped: list[str] = []
    task_copy_dir = temp_root / task_dir.name
    context_copy_dir = task_copy_dir / "context"
    context_copy_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(task_dir / "task.json", task_copy_dir / "task.json")

    knowledge_src = task_dir / "context" / "knowledge.md"
    if knowledge_src.exists():
        shutil.copyfile(knowledge_src, context_copy_dir / "knowledge.md")
        copied.append("knowledge.md")

    for file_info in manifest.get("files") or []:
        rel_path = str(file_info.get("rel_path") or "")
        if not rel_path:
            continue
        src = Path(file_info["path"])
        # Never copy prior-run synthetic extraction artifacts from the source task
        # tree. If we want extracted helpers for this run, we will regenerate them
        # directly inside the filtered task copy.
        if src.stem.lower().startswith("_extracted_"):
            skipped.append(rel_path)
            continue
        if not _should_copy_into_enhanced_context(file_info):
            skipped.append(rel_path)
            continue
        dst = context_copy_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        copied.append(rel_path)

    return task_copy_dir, {"copied": copied, "skipped": skipped}


def _write_source_guidance(context_dir: Path, manifest: dict[str, Any]) -> str:
    """Write a run-local provenance guide to help the agent prefer better sources."""
    lines = [
        "# Source Guidance",
        "",
        "Use the highest-trust source available before relying on derived helpers.",
        "",
        "Priority order:",
        "1. Canonical tables/databases shipped with the task.",
        "2. Raw JSON/CSV source files directly describing the requested entities.",
        "3. Narrative markdown only when structured source data is absent or incomplete.",
        "4. Derived helper files only as cross-checks, not as primary truth unless no higher-trust source exists.",
        "",
        "Cautions:",
        "- If multiple files disagree, prefer the least-derived source and explain the choice.",
        "- Do not assume files with convenient joined/aggregated answers are authoritative.",
        "- If a file looks like a prior run artifact or synthetic extraction, treat it as provisional unless corroborated.",
        "- If a small structured join already defines the cohort requested by the question, do not widen that cohort with narrative documents.",
        "- Use narrative documents to fill missing attributes for already-selected IDs, not to introduce additional IDs unless the structured source is clearly incomplete for the asked entity set.",
        "- For any derived classification filter, use an explicit rule from task context before filtering. Do not invent a threshold, symmetric range, or proxy definition.",
        "- If multiple candidate rules exist for the same derived filter, prefer the rule stated most directly in the canonical source and reject weaker inferred variants.",
        "- For any derived time-based attribute (such as age, tenure, or elapsed time), anchor the calculation to an explicit reference date from the same task context.",
        "- Do not substitute the current year, document creation year, or a guessed study year unless the task explicitly says to do so.",
        "- For exact literals such as times, dates, IDs, quoted names, or codes, normalize formats first and then require exact matching.",
        "- Do not choose the nearest value, closest timestamp, or approximate string unless the question explicitly asks for nearest/closest/around/about.",
        "- If the question contains quoted or exact entity literals, a candidate bridge must contain those literals in the relevant key/name column before you use it for mapping.",
        "",
        "Vague-term grounding protocol:",
        "- First identify query terms that are not already explicit field names or literal values.",
        "- For each vague term, write down the concrete thing it must become: a column, predicate, threshold, aggregation rule, entity mapping, or reference date.",
        "- Search task context first for an explicit definition or boundary.",
        "- If task context is incomplete, derive candidate interpretations from the available schema and documentation, then test them with cheap probes.",
        "- Use external/world knowledge only as a weak fallback, and only when the task context does not define the term.",
        "- If an inferred rule is used, prefer the narrowest defensible interpretation and state that it was inferred rather than directly given.",
        "- For business measure terms such as budget, amount, cost, price, revenue, balance, spent, total, or rate, enumerate the concrete candidate columns before choosing one.",
        "- Prefer the column whose name matches the question term most literally. Do not substitute a nearby measure just because it produces a plausible answer.",
        "- Before treating a question word as ambiguous, check whether it appears verbatim as a column name in the schema. If so, test that exact column with a cheap probe first; only fall through to inferred interpretations if the literal column does not fit the answer shape.",
        "",
        "Ambiguity protocol:",
        "- If a question term could map to multiple fields, generate 2-3 concrete hypotheses tied to specific table.column pairs.",
        "- Test each hypothesis with a cheap COUNT, sample, or top-5 query before committing to the main query.",
        "- Prefer the hypothesis that uses canonical source fields and matches the question wording most directly.",
        "- If one hypothesis depends on inferred semantics while another maps directly to an existing field, prefer the direct field mapping.",
        "- If hypotheses disagree, pick the highest-trust source path and mention the rejected alternatives in your reasoning.",
        "- For multi-table tasks, read `data_study.md` or call `study_data` before committing to a join path.",
        "- If the task spans multiple tables and the join path is unclear, call `study_data` before writing the main query.",
        "- Use `study_data` to identify table grain, likely keys, and plausible join columns; then verify the best join with a cheap query.",
        "- If `data_study` says there is no strong canonical join, switch to controlled join recovery: use narrative docs or extracted helper files only to map entities to canonical IDs or categories.",
        "- When using a helper/extracted bridge, verify the recovered ID/category against canonical rows before computing the final amount or aggregate.",
        "- Do not assign entities to canonical rows by plausibility, magnitude, chronology, or narrative importance when the bridge is still unverified.",
        "- If multiple canonical rows remain and you cannot prove which row belongs to which entity, do not answer yet; keep the ambiguity explicit and continue verification.",
        "",
        "Context inventory:",
    ]
    for file_info in manifest.get("files") or []:
        rel_path = str(file_info.get("rel_path") or "")
        if not rel_path:
            continue
        stem = Path(rel_path).stem.lower()
        if stem.startswith("_extracted_"):
            continue
        trust = "primary"
        note = ""
        if file_info.get("is_scratch"):
            trust = "scratch"
            note = "leftover/prior-run artifact"
        elif file_info.get("is_derived_helper"):
            trust = "derived_helper"
            note = "use as cross-check"
        elif file_info.get("type") == "markdown":
            trust = "narrative"
            note = "unstructured source"
        lines.append(f"- {rel_path}: {trust}" + (f" ({note})" if note else ""))
    out_path = context_dir / "source_guidance.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return str(out_path.name)


def _write_data_study_report(context_dir: Path) -> tuple[str | None, dict[str, Any] | None]:
    try:
        report = study_data(context_dir, max_tables=8, sample_rows=800, max_pairs=10)
    except Exception as exc:
        return None, {"error": f"{type(exc).__name__}: {exc}"[:200]}
    tables = report.get("tables") or []
    if not tables:
        return None, report
    lines = [
        "# Data Study",
        "",
        "Heuristic summary of table grain and plausible joins.",
        "Verify these suggestions with direct queries before relying on them.",
        "",
        "## Tables",
    ]
    for table in tables[:8]:
        lines.append(f"- {table.get('table')}: grain={table.get('grain')}")
        lines.append(f"  rationale: {table.get('grain_rationale')}")
        pks = ", ".join(table.get("likely_primary_keys") or []) or "none"
        fks = ", ".join(table.get("likely_foreign_keys") or []) or "none"
        measures = ", ".join(table.get("measure_columns") or []) or "none"
        lines.append(f"  likely_primary_keys: {pks}")
        lines.append(f"  likely_foreign_keys: {fks}")
        lines.append(f"  measure_columns: {measures}")
    lines.extend(["", "## Candidate Joins"])
    joins = report.get("candidate_joins") or []
    if joins:
        for item in joins[:8]:
            lines.append(
                "- "
                f"{item.get('left_table')}.{item.get('left_column')} = "
                f"{item.get('right_table')}.{item.get('right_column')} "
                f"(confidence={item.get('confidence')}, overlap={item.get('overlap_ratio_sample')}, "
                f"relation={item.get('relation_hint')})"
            )
            examples = ", ".join(item.get("matching_examples") or [])
            if examples:
                lines.append(f"  matching_examples: {examples}")
    else:
        lines.append("- No high-confidence join candidates found.")
    warnings = report.get("warnings") or []
    if warnings:
        lines.extend(["", "## Warnings"])
        for warning in warnings[:6]:
            lines.append(f"- {warning}")
    recommendation = report.get("recommendation")
    if recommendation:
        lines.extend(["", "## Recommended Starting Point", f"- {recommendation}"])
    out_path = context_dir / "data_study.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return str(out_path.name), report


def run_framework_a(
    task_dir: Path,
    out_dir: Path,
    llm: LLM,
    literal_flag: str = "SEMANTIC",  # the enhanced harness has no literal-vs-semantic toggle; kept for caller-API compat (unused)
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    task_id = task_dir.name
    pred_path = out_dir / "prediction.csv"
    trace_path = out_dir / "trace.json"

    # Phase 0a: build the manifest (always).
    manifest = enrich_task(task_dir)
    ctx = task_dir / "context"

    # Phase 0b: doc preflight. Default (v4) is the CHEAP variant — reads only
    # knowledge.md + question (no doc body), ~30s wall, always produces hints
    # via knowledge_addendum.md. Set USE_FULL_PHASE_0B=1 to use the original
    # full-doc reader (~150-300s wall, can short-circuit pure doc-only tasks).
    # Set DISABLE_PREFLIGHT=1 to skip preflight entirely.
    if os.environ.get("DISABLE_PREFLIGHT"):
        long_read_summary = {"fired": False, "succeeded": False, "reason": "disabled_by_env"}
    elif os.environ.get("USE_FULL_PHASE_0B"):
        long_read_summary = maybe_long_context_read(manifest, manifest["question"], ctx, llm, out_dir)
    else:
        long_read_summary = maybe_cheap_preflight(manifest, manifest["question"], out_dir, llm)
    if long_read_summary.get("succeeded"):
        trace_short: dict[str, Any] = {
            "framework": "A",
            "task_id": task_id,
            "question": manifest.get("question"),
            "difficulty": manifest.get("difficulty"),
            "long_read": long_read_summary,
            "doc_extract": None,
            "enhanced_context_filter": None,
            "projection_applied": None,
            "short_circuited": True,
            "elapsed_seconds": round(time.time() - t0, 2),
            "tokens": llm.counter.as_dict(),
        }
        trace_path.write_text(json.dumps(trace_short, indent=2, default=str), encoding="utf-8")
        return trace_short

    # State that the try/finally needs to clean up regardless of outcome.
    filtered_task_root: Path | None = None
    enhanced_run_dir: Path | None = None
    needs_relocate = out_dir.name != task_id
    doc_summary: dict[str, Any] | None = None
    enhanced_context_filter: dict[str, list[str]] | None = None
    data_study_report: dict[str, Any] | None = None
    adapter_error: str | None = None

    try:
        # Phase 1: build the filtered task copy + run-local guidance.
        filtered_task_root = out_dir.parent / f".fw_a_taskcopy_{uuid.uuid4().hex[:10]}"
        filtered_task_dir, enhanced_context_filter = _make_enhanced_task_copy(task_dir, manifest, filtered_task_root)
        guidance_name = _write_source_guidance(filtered_task_dir / "context", manifest)
        data_study_name, data_study_report = _write_data_study_report(filtered_task_dir / "context")
        enhanced_context_filter["copied"].append(guidance_name)
        if data_study_name:
            enhanced_context_filter["copied"].append(data_study_name)

        # Phase 0b's hint addendum (if Phase 0b fired but didn't short-circuit):
        # copy as a sibling file in the agent's context. Source knowledge.md is
        # left untouched so future runs / debugging start from a clean baseline.
        # The agent's user-prompt now mentions this file by name so it gets
        # read early in the trace.
        addendum_src = out_dir / "knowledge_addendum.md"
        if addendum_src.exists():
            try:
                shutil.copyfile(addendum_src, filtered_task_dir / "context" / "knowledge_addendum.md")
                enhanced_context_filter["copied"].append("knowledge_addendum.md")
            except Exception:
                pass

        # maybe_extract_docs is DISABLED by default in v4 — its 100-200s of
        # LLM chunking calls were a bigger drag than its rare value-add. The
        # agent's chunked read_doc tool already does focused retrieval on
        # demand. Set ENABLE_EXTRACT_DOCS=1 to opt back in.
        if os.environ.get("ENABLE_EXTRACT_DOCS"):
            doc_summary = maybe_extract_docs(
                manifest,
                manifest["question"],
                filtered_task_dir / "context",
                llm,
                force_reason=(
                    "missing_canonical_join_detected"
                    if (data_study_report or {}).get("has_missing_canonical_join")
                    else None
                ),
            )
        else:
            doc_summary = {"fired": False, "calls_used": 0, "extracted_paths": [], "per_file": [], "skipped_reason": "disabled_in_v4_default"}

        # Phase 2: build the harness config and invoke the enhanced ReAct loop.
        # The harness writes to `run_output_dir / task_id`. When out_dir.name == task_id
        # (single-run layout), pass run_output_dir = out_dir.parent so it writes
        # directly into out_dir. When out_dir.name != task_id (replicate mode where
        # out_dir is `<task>/trial_N`), route through a process-unique temp dir
        # and relocate artifacts afterward — otherwise concurrent replicates would
        # collide on the same `<run>/<fw>/<task>/` path.
        if needs_relocate:
            enhanced_run_dir = out_dir.parent / f".enhanced_temp_{uuid.uuid4().hex[:10]}"
            enhanced_run_dir.mkdir(parents=True, exist_ok=True)
        else:
            enhanced_run_dir = out_dir.parent

        # Endpoint resolution mirrors experiments/shared/llm.py: MODEL_API_URL /
        # MODEL_API_KEY are set inside the eval container; OPENROUTER_API_KEY is
        # the dev-time fallback.
        api_key = (
            os.environ.get("MODEL_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or ""
        )
        api_base = os.environ.get("MODEL_API_URL") or "https://openrouter.ai/api/v1"
        config = AppConfig(
            dataset=DatasetConfig(root_path=filtered_task_dir.parent),
            agent=AgentConfig(
                variant="enhanced",
                model=llm.model,
                api_base=api_base,
                api_key=api_key,
                max_steps=MAX_ENHANCED_STEPS,
                temperature=0.0,
            ),
            run=RunConfig(
                output_dir=enhanced_run_dir,
                task_timeout_seconds=ENHANCED_TASK_TIMEOUT_S,
            ),
        )
        adapter = _CountingAdapter(llm)
        tools = build_framework_a_tool_registry()
        run_single_task(
            task_id=task_id,
            config=config,
            run_output_dir=enhanced_run_dir,
            model=adapter,
            tools=tools,
        )

        # Relocate the agent's outputs back into out_dir when we routed through a temp dir.
        if needs_relocate:
            enhanced_task_dir = enhanced_run_dir / task_id
            for fname in ("prediction.csv", "trace.json"):
                src = enhanced_task_dir / fname
                if src.exists():
                    shutil.copyfile(src, out_dir / fname)
    except Exception as exc:
        adapter_error = f"{type(exc).__name__}: {exc}"[:500]
    finally:
        if filtered_task_root is not None:
            shutil.rmtree(filtered_task_root, ignore_errors=True)
        if needs_relocate and enhanced_run_dir is not None:
            shutil.rmtree(enhanced_run_dir, ignore_errors=True)

    # Load the agent's trace so we can augment it with our fields.
    trace: dict[str, Any] = {}
    if trace_path.exists():
        try:
            trace = json.loads(trace_path.read_text(encoding="utf-8"))
        except Exception:
            trace = {}

    # Phase 3: project the agent's prediction down to the columns the plan declared,
    # if the prediction came back with extra columns (eval penalises extras).
    projection_applied: dict[str, Any] | None = None
    if pred_path.exists():
        try:
            df = pd.read_csv(pred_path, dtype=str, keep_default_na=False)
            expected = _extract_plan_output_columns(trace)
            if not expected:
                projection_applied = {"skipped": "no_plan_output_columns"}
            else:
                projection = _project_result(list(df.columns), df.values.tolist(), expected)
                if projection is None:
                    projection_applied = {
                        "skipped": "no_reduction_or_unmatched",
                        "expected": expected,
                        "actual": list(df.columns),
                    }
                else:
                    new_cols, new_rows = projection
                    _rewrite_prediction_csv(pred_path, new_cols, new_rows)
                    projection_applied = {"from": list(df.columns), "to": new_cols}
        except Exception as proj_err:
            projection_applied = {"error": str(proj_err)[:200]}
    else:
        # No prediction (the agent never reached `answer`, or Phase 1/2 errored).
        # Write an empty placeholder so scoring reports "value set differs"
        # rather than "prediction missing".
        pred_path.write_text("answer\n\n", encoding="utf-8")

    # V4 Tier 1 trace rescue: if the agent didn't submit a real answer (no
    # `answer` tool call → empty floor), recover the last successful
    # query_tabular/execute_context_sql/execute_python result and write THAT
    # as the prediction. Better than scoring 0 on the empty floor.
    tier1_rescue: dict | None = None
    if trace.get("answer") is None or not trace.get("succeeded", False):
        tier1_rescue = _try_trace_rescue(trace, pred_path)
        # If the rescue succeeded AND we have plan.output_columns, re-apply
        # the column projection on the rescued result.
        if tier1_rescue.get("rescued"):
            try:
                df2 = pd.read_csv(pred_path, dtype=str, keep_default_na=False)
                expected2 = _extract_plan_output_columns(trace)
                if expected2:
                    proj2 = _project_result(list(df2.columns), df2.values.tolist(), expected2)
                    if proj2 is not None:
                        new_cols2, new_rows2 = proj2
                        _rewrite_prediction_csv(pred_path, new_cols2, new_rows2)
                        tier1_rescue["projection_after_rescue"] = {
                            "from": list(df2.columns), "to": new_cols2,
                        }
            except Exception as exc:
                tier1_rescue["projection_after_rescue_error"] = str(exc)[:200]

    # V6 §3 Tier 2 LLM consolidation: fire when Tier 1 produced no rescue
    # candidate (e.g. agent never ran a successful query_tabular / SQL /
    # Python). One extra LLM call summarizes the trace + plan_cols and asks
    # for a consolidated CSV. Skipped when Tier 1 already rescued — we don't
    # want to overwrite a salvaged result with a possibly-hallucinated one.
    tier2_consolidation: dict | None = None
    if (trace.get("answer") is None or not trace.get("succeeded", False)) and (
        tier1_rescue is None or not tier1_rescue.get("rescued")
    ):
        plan_cols = _extract_plan_output_columns(trace)
        tier2_consolidation = _try_tier2_consolidation(trace, pred_path, llm, plan_cols)

    # Phase 4: assemble the final trace with a stable shape across all exit paths.
    trace["framework"] = "A"
    trace["task_id"] = task_id
    trace["question"] = manifest.get("question")
    trace["difficulty"] = manifest.get("difficulty")
    trace["long_read"] = long_read_summary
    trace["doc_extract"] = doc_summary
    trace["enhanced_context_filter"] = enhanced_context_filter
    trace["projection_applied"] = projection_applied
    trace["tier1_rescue_applied"] = tier1_rescue  # V4 §1.3
    trace["tier2_consolidation_applied"] = tier2_consolidation  # V6 §3
    data_study_error = (data_study_report or {}).get("error")
    if data_study_error:
        trace["data_study_error"] = data_study_error
    if adapter_error is not None:
        trace["adapter_error"] = adapter_error
    trace["elapsed_seconds"] = round(time.time() - t0, 2)
    trace["tokens"] = llm.counter.as_dict()
    trace_path.write_text(json.dumps(trace, indent=2, default=str), encoding="utf-8")
    return trace
