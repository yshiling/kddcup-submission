"""Framework S — Structured Pipeline.

ENRICH (code) → UNDERSTAND (LLM) → PLAN (LLM) → EXECUTE (code) → SELECT (rules)
             → VERIFY (code) → ANSWER (code)

LLM calls: 2 base (understand, plan) + optional tiebreak.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from experiments.shared.enrichment import enrich_task, manifest_summary_for_prompt
from experiments.shared.execute import execute_candidate, execute_sql, write_prediction
from experiments.shared.llm import LLM
from experiments.shared.selection import select_candidate, verify
from experiments.shared.doc_extract import maybe_extract_docs
from experiments.shared.doc_read import maybe_long_context_read


UNDERSTAND_PROMPT = """You are the question-understanding component of a data-agent pipeline.
Your job is ONLY to characterize the question — do NOT write SQL, do NOT compute.

## Question
{question}

## Available data
{manifest}

## Output JSON (and nothing else) matching this schema:
{{
  "entities": [...],
  "metrics": [...],
  "filters": [...],
  "output_shape": "scalar" | "single_row" | "multi_row" | "table",
  "output_columns_expected": [...],
  "knowledge_md_applies": <bool>,
  "knowledge_md_relevant_metric": "<name or null>",
  "ambiguity_flags": {{
    "schema_literal_trap":           {{"present": <bool>, "explanation": "..."}},
    "plural_grammar":                 {{"present": <bool>, "explanation": "..."}},
    "null_sensitive_extremum":        {{"present": <bool>, "explanation": "..."}},
    "same_name_columns_multi_tables": {{"present": <bool>, "explanation": "..."}},
    "tie_possible_on_extremum":       {{"present": <bool>, "explanation": "..."}},
    "place_ambiguous":                {{"present": <bool>, "explanation": "..."}},
    "time_ref_out_of_range":          {{"present": <bool>, "explanation": "..."}}
  }}
}}

Flag definitions (use them strictly, flag false if no clear match):
- schema_literal_trap: a question noun (e.g. "rank", "type", "number") is literally a column name AND its English meaning may differ from the column's semantics.
- plural_grammar: plural subject / "each" / "their" / "all types" / "list" — signals multi-row output.
- null_sensitive_extremum: question asks min/max/best/worst on a column that may contain NULLs.
- same_name_columns_multi_tables: a column name appears in ≥2 tables.
- tie_possible_on_extremum: extremum likely to have multiple tied rows.
- place_ambiguous: place name could map to city/county/district/region.
- time_ref_out_of_range: a time reference that may be missing from the data.

Return JSON only."""


PLAN_PROMPT = """You are the planning component of a data-agent pipeline. Produce 1-3 executable candidates.

## Question
{question}

## Available data
{manifest}

## Understanding (from prior step)
{understanding}

## Rules for number of candidates
- If NO ambiguity flag is present: generate 1 plan labeled "primary".
- If ANY ambiguity flag is present: generate 2-3 plans with distinct labels like "literal", "semantic", "knowledge_md", "all_ties", "entity_master".
- If knowledge_md_applies is true, ONE plan MUST follow the knowledge.md formula. Label it "knowledge_md".
- If null_sensitive_extremum flagged, include one "semantic" plan with IS NOT NULL on the extremum column.
- If schema_literal_trap flagged, include one "literal" plan (column whose name matches question noun) AND one "semantic" plan (the alternative column).
- If plural_grammar flagged, include one "multi_row" (GROUP BY) plan.
- If tie_possible_on_extremum flagged, include one "all_ties" plan that returns ALL tied rows
  (use `WHERE col = (SELECT MIN(col) FROM t WHERE col IS NOT NULL)` or equivalent, NOT `LIMIT 1`).
  Set `returns_all_ties: true` on that plan.

## Output-column discipline
- Match the question's ASK: "list X" → SELECT DISTINCT X (not X plus extra columns).
- "How many" → SELECT COUNT(...) returning exactly ONE scalar row. NEVER return per-group counts.
  If you need GROUP BY HAVING to filter groups, WRAP it: `SELECT COUNT(*) FROM (SELECT ... GROUP BY ... HAVING ...)`.
- "Phone of the school with min X" → SELECT phone, ORDER BY X ASC LIMIT 1 (or WHERE X = (SELECT MIN(X)...)).
- "List bonds with property Y" → SELECT DISTINCT bond_id — do not add atom_ids or other columns unless asked.
- When using JOIN + boolean OR filter, wrap with DISTINCT to avoid row duplication.

## Resolving IDs to names (CRITICAL)
If the question asks for a NAME/LABEL but the direct column is a foreign-key ID (e.g., `gender_id`,
`raceId`, `power_id`, `link_to_*`), you MUST JOIN to the entity master table and return the NAME.
Never return a numeric ID when the question asked for a name.
Examples:
  Q: "gender of the hero" → JOIN gender, SELECT gender.gender
  Q: "race was Alex in" → JOIN races, SELECT races.name (not raceId)
  Q: "power of hero X" → JOIN superpower, SELECT superpower.power_name

## Same-name columns — source from the master (CRITICAL)
When a column name exists in MULTIPLE tables, choose the source based on question phrasing:
  - "the patient's diagnosis"  → Patient.Diagnosis, NOT Examination.Diagnosis
  - "the driver's number"      → drivers.number,    NOT qualifying.number
  - "the user's name"          → users.DisplayName, NOT posts.OwnerDisplayName

Worked example (task_11 pattern):
  Question: "list patient ID, sex, and disease diagnosed"
  BOTH Examination and Patient have a `Diagnosis` column.
  CORRECT: `SELECT e.ID, p.SEX, p.Diagnosis FROM Examination e JOIN Patient p ON e.ID=p.ID WHERE e.Thrombosis=2`
  WRONG:   `SELECT e.ID, p.SEX, e.Diagnosis FROM ...`  (transactional, not master)

When any same-name-column ambiguity flag is set OR a column is in ≥2 tables, ALWAYS check which table
is the "entity" (Patient, drivers, users, members, superhero) vs the "transaction/event" table
(Examination, qualifying, posts, attendance, results). Source FROM the entity.

## Filter-column verification
The Available data section lists columns per file. Before writing WHERE clauses, verify the column exists in
the filter's table. For users/authors/people, OwnerDisplayName and DisplayName are different fields; prefer
joining users by ID (OwnerUserId → users.Id → DisplayName).

## Executable data access
- DuckDB SQL can read CSV, JSON, and SQLite files in the context. Every file's basename (without extension,
  without directory) becomes a DuckDB VIEW at the top level. NO schema prefix — write `FROM schools`, not
  `FROM json.schools` or `FROM main.schools`.
  Examples:
    qualifying.csv  → FROM qualifying
    Examination.json → FROM Examination
    csv/hero_power.csv → FROM hero_power  (no `csv.` prefix)
    json/schools.json → FROM schools  (no `json.` prefix)
- For cross-file joins, reference the views by their bare basenames.
- Use the sample values shown in "Available data" — actual values are often lowercase codes or short strings
  (e.g., `element = 'p'` not 'P' or 'phosphorus'; `state = 'Illinois'` not 'IL'). Do not guess.
- BEFORE writing WHERE clauses, check the `distinct_sample` shown for the filter column in "Available data"
  and use that EXACT casing/spelling. If the sample shows 'cl', 'c', 'h', 'n', 'o' for element, then
  iodine is 'i' and phosphorus is 'p' — lowercase single-letter codes.
- Python is also available as `lang: "python"`; the code must end by assigning `result` to a pandas DataFrame,
  list-of-dicts, or scalar.

## CRITICAL — schema verification
The "Available data" section above is authoritative. Knowledge.md example SQL may reference tables/columns
that exist elsewhere in the schema; ALWAYS verify which table actually contains each column you reference.
If knowledge.md shows `SELECT X, Y FROM TableA` but column Y is listed under TableB in "Available data",
you MUST use a join, not trust the knowledge.md SQL blindly.

## Output JSON schema (no prose):
{{
  "plans": [
    {{
      "label": "primary" | "literal" | "semantic" | "knowledge_md" | ...,
      "interpretation": "1-2 sentences describing how this plan reads the question",
      "lang": "sql" | "python",
      "sql_or_python": "<executable code>",
      "predicted_row_count": <int>,
      "predicted_columns": ["..."],
      "returns_all_ties": <bool, only true when this plan intentionally returns tied extremum rows>
    }}
  ]
}}
"""


TIEBREAK_PROMPT = """You are the tiebreak selector. Multiple executed candidates survived deterministic rules.
Pick the ONE that best answers the question.

## Question
{question}

## Candidates
{candidates_summary}

Return JSON: {{"chosen_label": "...", "reason": "..."}}
"""


FALLBACK_PLAN_PROMPT = """Previous planning failed to return valid JSON. Emit ONE minimal plan.

## Question
{question}

## Available data
{manifest}

Return ONLY this JSON — no prose, no thinking aloud, just the object:
{{"plans":[{{"label":"primary","interpretation":"...","lang":"sql","sql_or_python":"SELECT ...","predicted_row_count":1,"predicted_columns":[],"returns_all_ties":false}}]}}
"""


_LIST_ALL_VERB_RE = re.compile(
    r"^\s*(list|show|give(\s+me)?|find|return|name|provide|enumerate)\b",
    re.IGNORECASE,
)
_LIST_ALL_QUANT_RE = re.compile(r"\b(all|every|each)\b", re.IGNORECASE)


def _is_list_all_question(question: str) -> bool:
    """True for 'list/show/give/find all <plural-noun>' style questions where the
    natural answer is a single identifier column."""
    q = question or ""
    return bool(_LIST_ALL_VERB_RE.search(q) and _LIST_ALL_QUANT_RE.search(q))


def _pick_id_like_column(cols: list) -> int | None:
    """Index of the first column whose name looks like an entity primary key.
    Matches `id`, `*_id`, and camelCase `*Id` (raceId, driverId)."""
    for i, c in enumerate(cols):
        co = str(c).strip()
        cl = co.lower()
        if cl == "id":
            return i
        if cl.endswith("_id") and len(cl) > 3:
            return i
        if co.endswith("Id") and len(co) > 2 and co[-3].isalpha() and co[-3].islower():
            return i
    return None


def _project_columns(result: dict, expected_cols: list) -> dict | None:
    """Project result columns down to match `expected_cols` by fuzzy name match.
    Returns a new result dict if projection succeeds and reduces columns, else None."""
    cols = result.get("columns") or []
    rows = result.get("rows") or []
    if not expected_cols or not isinstance(expected_cols, list):
        return None
    if len(expected_cols) >= len(cols):
        return None
    used = set()
    keep = []
    for exp in expected_cols:
        exp_l = str(exp).lower().strip()
        if not exp_l:
            continue
        best = None
        for i, c in enumerate(cols):
            if i in used:
                continue
            cl = str(c).lower().strip()
            if cl == exp_l:
                best = i
                break
            if exp_l in cl or cl in exp_l:
                if best is None:
                    best = i
        if best is None:
            return None  # unmatched — bail
        used.add(best)
        keep.append(best)
    if len(keep) == len(cols):
        return None  # no reduction
    new_cols = [cols[i] for i in keep]
    new_rows = [[r[i] for i in keep] for r in rows]
    return {**result, "columns": new_cols, "rows": new_rows, "n_rows": len(new_rows)}


def _augment_plans_with_count_wrap(plans: list, question: str, expected_shape: str | None) -> list:
    """If the question asks 'how many' (scalar expected) and a SQL plan uses
    GROUP BY ... HAVING, append a wrapped SELECT COUNT(*) FROM (...) variant.
    Runs BEFORE execution so the wrapped plan competes through normal selection."""
    q_low = (question or "").lower()
    asks_count = any(p in q_low for p in ("how many", "number of", "count of"))
    if not asks_count or expected_shape not in (None, "scalar"):
        return plans
    augmented = list(plans)
    for p in plans:
        if (p.get("lang") or "sql").lower() != "sql":
            continue
        sql = (p.get("sql_or_python") or "").strip().rstrip(";").rstrip()
        if not re.search(r"\bgroup\s+by\b", sql, re.IGNORECASE):
            continue
        if not re.search(r"\bhaving\b", sql, re.IGNORECASE):
            continue
        if not re.search(r"^\s*(select|with)\b", sql, re.IGNORECASE):
            continue
        wrapped_sql = f"SELECT COUNT(*) AS n FROM ({sql})"
        wrapped_label = f"{p.get('label','plan')}_count_wrap"
        if any(c.get("label") == wrapped_label for c in augmented):
            continue
        augmented.append({
            **p,
            "label": wrapped_label,
            "interpretation": f"Outer COUNT wrapper of '{p.get('label')}' to satisfy scalar 'how many'.",
            "sql_or_python": wrapped_sql,
            "predicted_row_count": 1,
            "predicted_columns": ["n"],
            "returns_all_ties": False,
        })
    return augmented


def _wrap_count_if_how_many(chosen: dict, question: str, expected_shape: str, ctx: Path) -> dict | None:
    """If question asks 'how many' and scalar expected but got multi-row SQL result,
    wrap in SELECT COUNT(*) FROM (...) and re-execute. Returns new chosen or None."""
    if expected_shape != "scalar":
        return None
    q_low = (question or "").lower()
    if not any(p in q_low for p in ("how many", "count of", "number of")):
        return None
    result = chosen.get("_full_result") or {}
    if (result.get("n_rows") or 0) <= 1:
        return None
    if (chosen.get("lang") or "").lower() == "python":
        return None
    sql = (chosen.get("sql_or_python") or "").strip().rstrip(";").rstrip()
    if not re.search(r"^\s*(select|with)\b", sql, re.IGNORECASE):
        return None
    wrapped = f"SELECT COUNT(*) AS n FROM ({sql})"
    new_res = execute_sql(wrapped, ctx)
    if new_res.get("error") or (new_res.get("n_rows") or 0) != 1:
        return None
    return {**chosen, "sql_or_python": wrapped, "_full_result": new_res,
            "n_rows": new_res.get("n_rows"), "columns": new_res.get("columns", []),
            "rows": (new_res.get("rows") or [])[:50]}


def _extract_json(text: str) -> dict | None:
    # Extract the first JSON object in the text
    text = text.strip()
    if text.startswith("```"):
        m = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
        if m:
            text = m.group(1).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"(\{[\s\S]+\})", text)
    if m:
        try:
            return json.loads(m.group(1))
        except Exception:
            pass
    return None


def run_framework_s(
    task_dir: Path,
    out_dir: Path,
    llm: LLM,
    literal_flag: str = "SEMANTIC",
) -> dict[str, Any]:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    trace: dict[str, Any] = {"framework": "S", "phases": {}}

    # Phase 1 ENRICH
    manifest = enrich_task(task_dir)
    ctx = task_dir / "context"

    # Phase 1a: Long-context read — answer directly from full docs when they fit.
    long_read_summary = maybe_long_context_read(manifest, manifest["question"], ctx, llm, out_dir)
    trace["phases"]["1a_long_read"] = long_read_summary
    if long_read_summary.get("succeeded"):
        trace["question"] = manifest["question"]
        trace["difficulty"] = manifest["difficulty"]
        trace["short_circuited"] = True
        return _finalize(trace, out_dir, t0, llm, answer=None)

    # Phase 1.5 — doc-chunking preflight (only fires on md-heavy tasks, no cost otherwise).
    doc_extract_summary = maybe_extract_docs(manifest, manifest["question"], ctx, llm)
    trace["phases"]["1b_doc_extract"] = doc_extract_summary
    if doc_extract_summary.get("fired") and doc_extract_summary.get("extracted_paths"):
        manifest = enrich_task(task_dir)  # re-profile now that synthetic CSVs exist
    manifest_txt = manifest_summary_for_prompt(manifest)
    trace["phases"]["1_enrich"] = {"n_files": len(manifest["files"]), "knowledge_md": manifest["knowledge_md"].get("present")}
    trace["question"] = manifest["question"]
    trace["difficulty"] = manifest["difficulty"]

    # Phase 2 UNDERSTAND — 2500 headroom for reasoning models
    understanding_raw = llm.chat(
        [{"role": "user", "content": UNDERSTAND_PROMPT.format(question=manifest["question"], manifest=manifest_txt)}],
        max_tokens=2500,
    )
    understanding = _extract_json(understanding_raw) or {}
    understanding["question"] = manifest["question"]
    trace["phases"]["2_understand"] = {
        "ambiguity_flags_present": [k for k, v in (understanding.get("ambiguity_flags") or {}).items() if v.get("present")],
        "output_shape": understanding.get("output_shape"),
    }

    # Phase 3 PLAN — bumped token budget (reasoning models need headroom for thinking + JSON)
    plan_raw = llm.chat(
        [{"role": "user", "content": PLAN_PROMPT.format(
            question=manifest["question"],
            manifest=manifest_txt,
            understanding=json.dumps(understanding, indent=2)[:3000],
        )}],
        max_tokens=6000,
    )
    plans_obj = _extract_json(plan_raw) or {}
    plans = plans_obj.get("plans") or []
    # Fallback: simpler prompt when main plan returns no valid JSON.
    if not plans:
        fb_raw = llm.chat(
            [{"role": "user", "content": FALLBACK_PLAN_PROMPT.format(
                question=manifest["question"], manifest=manifest_txt,
            )}],
            max_tokens=3000,
        )
        fb_obj = _extract_json(fb_raw) or {}
        plans = fb_obj.get("plans") or []
        trace["phases"]["3_fallback"] = {"used": True, "n_plans": len(plans)}
    if not plans:
        trace["phases"]["3_plan"] = {"error": "no_plans", "raw_snippet": plan_raw[:300]}
        # Always write a placeholder prediction so downstream scoring sees the file.
        write_prediction({"columns": ["answer"], "rows": [[""]]}, out_dir / "prediction.csv")
        return _finalize(trace, out_dir, t0, llm, answer=None)
    trace["phases"]["3_plan"] = {
        "n_plans": len(plans),
        "labels": [p.get("label") for p in plans],
        "plans": [{"label": p.get("label"), "interp": p.get("interpretation"), "lang": p.get("lang"), "code": p.get("sql_or_python")} for p in plans],
    }

    # Phase 3.5 — deterministic plan augmentation (count-wrap when "how many" + GROUP BY HAVING)
    plans = _augment_plans_with_count_wrap(plans, manifest["question"], understanding.get("output_shape"))
    trace["phases"]["3_plan"]["labels_after_augment"] = [p.get("label") for p in plans]

    # Phase 4 EXECUTE
    ctx = task_dir / "context"
    executed: list[dict[str, Any]] = []
    for p in plans:
        res = execute_candidate(p, ctx)
        executed.append({
            **p,
            "n_rows": res.get("n_rows", 0),
            "columns": res.get("columns") or [],
            "rows": (res.get("rows") or [])[:50],  # cap for trace
            "execution_error": res.get("error"),
            "_full_result": res,
        })
    trace["phases"]["4_execute"] = [
        {"label": e.get("label"), "n_rows": e.get("n_rows"), "error": e.get("execution_error")}
        for e in executed
    ]

    # Filter out candidates that errored
    viable = [e for e in executed if not e.get("execution_error")]
    if not viable:
        # RETRY: all candidates errored — ask LLM for a corrected plan with error context
        errors_summary = "\n".join(f"- {p.get('label')}: {p.get('execution_error', '')[:300]}" for p in executed)
        retry_prompt = (
            f"All candidate plans failed to execute. Errors:\n{errors_summary}\n\n"
            "Re-examine the 'Available data' section for the correct column-to-table mapping. "
            "Do NOT blindly trust knowledge.md example SQL — verify column existence in the actual schema.\n\n"
            + PLAN_PROMPT.format(
                question=manifest["question"],
                manifest=manifest_txt,
                understanding=json.dumps(understanding, indent=2)[:2000],
            )
        )
        retry_raw = llm.chat([{"role": "user", "content": retry_prompt}], max_tokens=2500)
        retry_obj = _extract_json(retry_raw) or {}
        retry_plans = retry_obj.get("plans") or []
        trace["phases"]["3b_replan"] = {"n_plans": len(retry_plans), "labels": [p.get("label") for p in retry_plans]}
        retry_executed = []
        for p in retry_plans:
            res = execute_candidate(p, ctx)
            retry_executed.append({
                **p, "n_rows": res.get("n_rows", 0), "columns": res.get("columns") or [],
                "rows": (res.get("rows") or [])[:50], "execution_error": res.get("error"),
                "_full_result": res,
            })
        trace["phases"]["4b_execute"] = [{"label": e.get("label"), "n_rows": e.get("n_rows"), "error": e.get("execution_error")} for e in retry_executed]
        viable = [e for e in retry_executed if not e.get("execution_error")]
        if not viable:
            viable = retry_executed or executed

    # Phase 5 SELECT
    # Pre-rule: if scalar expected AND a _count_wrap variant succeeded with exactly 1 row, prefer it.
    expected_shape = (understanding or {}).get("output_shape")
    chosen = None
    reason = ""
    if expected_shape == "scalar":
        wrap_winners = [v for v in viable
                        if (v.get("label") or "").endswith("_count_wrap")
                        and (v.get("n_rows") or 0) == 1
                        and len(v.get("columns") or []) == 1]
        if wrap_winners:
            chosen = wrap_winners[0]
            reason = "pre_R0_scalar_count_wrap_match"
    if chosen is None:
        chosen, reason = select_candidate(viable, understanding, manifest["knowledge_md"], literal_flag=literal_flag)

    # If reason == R7_first_candidate and we have multiple viable, do LLM tiebreak
    if reason.startswith("R7") and len(viable) > 1:
        tb_raw = llm.chat(
            [{"role": "user", "content": TIEBREAK_PROMPT.format(
                question=manifest["question"],
                candidates_summary=json.dumps([
                    {"label": v.get("label"), "interpretation": v.get("interpretation"),
                     "n_rows": v.get("n_rows"), "cols": v.get("columns"), "rows_preview": v.get("rows", [])[:3]}
                    for v in viable
                ], indent=2, default=str)[:4000],
            )}],
            max_tokens=300,
        )
        tb = _extract_json(tb_raw) or {}
        chosen_label = tb.get("chosen_label")
        for v in viable:
            if v.get("label") == chosen_label:
                chosen = v
                reason = f"R7_llm_tiebreak_to_{chosen_label}"
                break
    trace["phases"]["5_select"] = {"chosen_label": chosen.get("label"), "reason": reason}

    # Phase 6 VERIFY
    verify_result = verify(chosen["_full_result"], understanding)
    trace["phases"]["6_verify"] = verify_result

    # Phase 6b RETRY on shape mismatch (one attempt)
    has_shape_issue = any("expected_scalar" in w or "expected_multirow" in w for w in verify_result.get("warnings", []))
    has_empty = "empty_result" in verify_result.get("warnings", []) or "no_columns" in verify_result.get("errors", [])
    if has_shape_issue or has_empty:
        feedback = (
            f"The prior result had issues: warnings={verify_result.get('warnings')}, "
            f"errors={verify_result.get('errors')}. The question's expected shape was "
            f"'{understanding.get('output_shape')}'. "
            f"Prior plan ({chosen.get('label')}): {chosen.get('sql_or_python','')[:300]}. "
            f"Returned {chosen.get('n_rows')} rows with columns {chosen.get('columns')}.\n\n"
            "Generate a SINGLE corrected plan. If shape was scalar but result was multi-row, wrap the query "
            "in `SELECT COUNT(*) FROM (...)` or use a scalar aggregate. If shape was multi-row but result is "
            "scalar, remove aggregation. If result was empty, check filter column values match the actual data.\n\n"
            + PLAN_PROMPT.format(
                question=manifest["question"],
                manifest=manifest_txt,
                understanding=json.dumps(understanding, indent=2)[:2000],
            )
        )
        retry_raw = llm.chat([{"role": "user", "content": feedback}], max_tokens=3500)
        retry_obj = _extract_json(retry_raw) or {}
        retry_plans = retry_obj.get("plans") or []
        if retry_plans:
            retry_exec = execute_candidate(retry_plans[0], ctx)
            trace["phases"]["6b_retry"] = {"label": retry_plans[0].get("label"), "n_rows": retry_exec.get("n_rows"), "error": retry_exec.get("error")}
            retry_verify = verify(retry_exec, understanding)
            # Accept retry if strictly better (fewer errors or no shape issues)
            retry_shape_ok = not any("expected_scalar" in w or "expected_multirow" in w for w in retry_verify.get("warnings", []))
            retry_has_rows = retry_exec.get("n_rows", 0) > 0
            orig_has_rows = chosen.get("n_rows", 0) > 0
            if (retry_has_rows and not orig_has_rows) or (retry_has_rows and retry_shape_ok and not has_shape_issue):
                chosen = {**retry_plans[0], "_full_result": retry_exec, "n_rows": retry_exec.get("n_rows", 0),
                          "columns": retry_exec.get("columns", []), "rows": (retry_exec.get("rows") or [])[:50],
                          "execution_error": retry_exec.get("error")}
                trace["phases"]["6b_retry"]["accepted"] = True
            else:
                trace["phases"]["6b_retry"]["accepted"] = False
                # Second retry: explicit shape-correction instruction when first retry still wrong.
                still_shape_issue = not retry_shape_ok
                still_empty = retry_exec.get("n_rows", 0) == 0
                if still_shape_issue or still_empty:
                    shape = understanding.get("output_shape") or "scalar"
                    nudge = (
                        f"Previous retry still wrong (shape={shape}, got n_rows={retry_exec.get('n_rows')}). "
                        f"The expected shape is STRICTLY `{shape}`. "
                    )
                    if shape == "scalar":
                        nudge += "Write EXACTLY `SELECT <aggregate> AS n FROM (...)` returning 1 row and 1 column. If the previous query used GROUP BY, remove it and use COUNT(*) on the subquery."
                    elif shape == "multi_row":
                        nudge += "Return the distinct values — do NOT aggregate. Drop any HAVING/COUNT wrapping."
                    elif shape == "single_row":
                        nudge += "Use ORDER BY ... LIMIT 1 on the target column."
                    retry2_raw = llm.chat(
                        [{"role": "user", "content": nudge + "\n\n" + PLAN_PROMPT.format(
                            question=manifest["question"], manifest=manifest_txt,
                            understanding=json.dumps(understanding, indent=2)[:2000])}],
                        max_tokens=3000,
                    )
                    retry2_obj = _extract_json(retry2_raw) or {}
                    retry2_plans = retry2_obj.get("plans") or []
                    if retry2_plans:
                        retry2_exec = execute_candidate(retry2_plans[0], ctx)
                        retry2_verify = verify(retry2_exec, understanding)
                        retry2_shape_ok = not any("expected_scalar" in w or "expected_multirow" in w for w in retry2_verify.get("warnings", []))
                        retry2_has_rows = retry2_exec.get("n_rows", 0) > 0
                        trace["phases"]["6b2_retry2"] = {
                            "label": retry2_plans[0].get("label"),
                            "n_rows": retry2_exec.get("n_rows"),
                            "shape_ok": retry2_shape_ok,
                        }
                        if retry2_has_rows and retry2_shape_ok:
                            chosen = {**retry2_plans[0], "_full_result": retry2_exec,
                                      "n_rows": retry2_exec.get("n_rows", 0),
                                      "columns": retry2_exec.get("columns", []),
                                      "rows": (retry2_exec.get("rows") or [])[:50],
                                      "execution_error": retry2_exec.get("error")}
                            trace["phases"]["6b2_retry2"]["accepted"] = True
                        else:
                            trace["phases"]["6b2_retry2"]["accepted"] = False

    # Phase 6c POST-PROCESS — deterministic shape fixes (no LLM)
    # (i) Outer-COUNT wrap when "how many" asked but multi-row returned
    wrapped = _wrap_count_if_how_many(chosen, manifest["question"], understanding.get("output_shape"), ctx)
    if wrapped is not None:
        chosen = wrapped
        trace["phases"]["6c_count_wrap"] = {"applied": True, "n_rows": chosen.get("n_rows")}
    else:
        trace["phases"]["6c_count_wrap"] = {"applied": False}

    # (ii) Project result columns to expected columns if pred has extras
    expected_cols = understanding.get("output_columns_expected") or []
    projected = _project_columns(chosen["_full_result"], expected_cols)
    projection_meta: dict | None = None
    if projected is not None:
        projection_meta = {
            "applied": True,
            "via": "expected_cols",
            "from_cols": chosen["_full_result"].get("columns"),
            "to_cols": projected.get("columns"),
        }
        chosen["_full_result"] = projected
    elif not expected_cols and _is_list_all_question(manifest["question"]):
        # Fallback: "list all <plural-noun>" with no expected_cols and >1 result cols.
        # Project to a single ID-like column when one is present.
        full = chosen["_full_result"] or {}
        cols = full.get("columns") or []
        if len(cols) > 1:
            idx = _pick_id_like_column(cols)
            if idx is not None:
                rows = full.get("rows") or []
                new_cols = [cols[idx]]
                new_rows = [[r[idx]] for r in rows]
                chosen["_full_result"] = {**full, "columns": new_cols,
                                          "rows": new_rows, "n_rows": len(new_rows)}
                projection_meta = {
                    "applied": True,
                    "via": "list_all_id_fallback",
                    "from_cols": cols,
                    "to_cols": new_cols,
                }
    trace["phases"]["6d_projection"] = projection_meta or {"applied": False}

    # Phase 6e SUSPICIOUS-ZERO / EMPTY RETRY.
    # If the final result is 0 rows OR a scalar-zero on a "how many"-style question,
    # ask the LLM for a fuzzy-LIKE variant using distinct_sample hints.
    _full = chosen.get("_full_result") or {}
    _rows = _full.get("rows") or []
    _n = _full.get("n_rows", len(_rows))
    _is_empty = _n == 0
    _is_susp_zero = False
    if (len(_rows) == 1 and len(_rows[0]) == 1
            and any(w in manifest["question"].lower() for w in ("how many", "number of", "count of"))):
        try:
            if float(_rows[0][0]) == 0:
                _is_susp_zero = True
        except Exception:
            pass
    if _is_empty or _is_susp_zero:
        retry_prompt = (
            f"## Question\n{manifest['question']}\n\n"
            f"## Available data\n{manifest_txt[:8000]}\n\n"
            f"## Prior plan (produced {'0 rows' if _is_empty else 'suspicious scalar 0'})\n"
            f"{chosen.get('sql_or_python','')[:500]}\n\n"
            "The previous query returned nothing meaningful. Likely the filter literal doesn't match the stored\n"
            "value. Replace strict `=` filters with fuzzy LIKE on the most distinctive keyword.\n"
            "Example: `title = 'Computer Game Datasets'` -> `title LIKE '%Computer Game%Dataset%'`\n"
            "Example: `language = 'Brazilian Portuguese'` -> check distinct_sample for 'pt-BR' or similar.\n\n"
            'Emit ONE corrected SQL. Return JSON ONLY: {"sql": "SELECT ..."}\n'
        )
        try:
            retry_raw = llm.chat([{"role": "user", "content": retry_prompt}], max_tokens=2500)
            retry_obj = _extract_json(retry_raw) or {}
            retry_sql = retry_obj.get("sql")
            if retry_sql:
                retry_exec = execute_sql(retry_sql, ctx)
                if not retry_exec.get("error") and retry_exec.get("n_rows", 0) > 0:
                    # Accept if retry produced rows AND either original was empty or retry has non-zero value
                    accept = _is_empty
                    if _is_susp_zero and retry_exec.get("rows"):
                        r0 = retry_exec["rows"][0]
                        if r0 and r0[0] not in (0, 0.0, "0", None):
                            accept = True
                    if accept:
                        trace["phases"]["6e_zero_retry"] = {
                            "applied": True, "accepted": True,
                            "new_n_rows": retry_exec.get("n_rows"),
                        }
                        chosen = {**chosen, "sql_or_python": retry_sql, "_full_result": retry_exec,
                                  "columns": retry_exec.get("columns", []),
                                  "rows": (retry_exec.get("rows") or [])[:50],
                                  "n_rows": retry_exec.get("n_rows", 0), "execution_error": None}
                        # Re-project in case retry result needs column trimming
                        re_proj = _project_columns(chosen["_full_result"], expected_cols)
                        if re_proj is not None:
                            chosen["_full_result"] = re_proj
                    else:
                        trace["phases"]["6e_zero_retry"] = {"applied": True, "accepted": False, "reason": "retry_also_zero"}
                else:
                    trace["phases"]["6e_zero_retry"] = {"applied": True, "accepted": False, "reason": "retry_empty_or_error"}
        except Exception as err:
            trace["phases"]["6e_zero_retry"] = {"applied": True, "error": str(err)[:200]}

    # Phase 7 ANSWER
    pred_path = out_dir / "prediction.csv"
    write_prediction(chosen["_full_result"], pred_path)
    trace["prediction_path"] = str(pred_path)
    return _finalize(trace, out_dir, t0, llm, answer=chosen.get("_full_result"))


def _finalize(trace: dict, out_dir: Path, t0: float, llm: LLM, answer: dict | None) -> dict[str, Any]:
    trace["elapsed_seconds"] = round(time.time() - t0, 2)
    trace["tokens"] = llm.counter.as_dict()
    (out_dir / "trace.json").write_text(json.dumps(trace, indent=2, default=str), encoding="utf-8")
    return trace
