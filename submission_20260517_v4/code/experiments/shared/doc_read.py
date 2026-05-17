"""Long-context document reader preflight.

Alternative to chunk-extract pipelines for doc-heavy tasks where the full document
fits in the model's context window. Rather than chunking + extracting + re-querying,
we concatenate every relevant markdown file into one prompt and ask the LLM to
answer the question directly.

When does this win? Task_418 is the archetype: Laboratory.md (287KB) + Patient.md
(85KB) = ~95k tokens in Kimi 2.5's 262k context. The question requires enumerating
~360 patients against ~86 lab records and applying a threshold — chunked extraction
loses records because each chunk is processed independently, but long-context reading
handles the full cross-reference in one pass.

Gate: fires only when
  (a) markdown files total >= 20 KB (truly doc-heavy),
  (b) estimated input tokens <= 150 000 (leaves 100k+ for reasoning + output),
  (c) non-scratch structured data < 10 KB (otherwise SQL on the CSV is the right path).

On success, writes `prediction.csv` directly and the caller short-circuits.
"""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any


LONG_READ_GATE_MD_BYTES = 20_000
LONG_READ_TOKEN_BUDGET = 150_000
# Bumped 10_000 → 100_000 (2026-05-17): with the always-output-hints update,
# Phase 0b is useful on hybrid tasks (doc + small tabular) too, since the LLM
# can leave structured guidance for ReAct about how the doc relates to the
# tabular data. Tasks with huge DBs (>100 KB) are still excluded — the doc
# isn't the bottleneck there.
LONG_READ_STRUCTURED_BYTES = 100_000

# Kimi / GPT-family tokenisers average ~3.8 chars/token on English-ish prose.
CHARS_PER_TOKEN = 3.8


PROMPT = """You are doing a one-shot preflight read of long reference documents
to either answer a data question directly OR to leave structured hints for a
downstream agent that will combine these documents with tabular data.

RULES:
- Every value in your answer must be traceable to the document text. Do not hallucinate.
- If the question says "as of <DATE>", use that EXACT date for computations.
- For percentages/ratios, return FULL floating-point precision (e.g. 54.83870967741935), NOT rounded.
- The answer is usually a scalar (1 column, 1 row). Only return a list if the question explicitly asks.
- If the answer requires data NOT in these documents (e.g. an entity in a CSV/DB),
  DO NOT guess. Instead leave a precise hint about what the downstream agent must look up.

QUESTION:
{question}

DOCUMENTS:
{documents}

WORK THROUGH THIS:
- find the threshold/rule in the document,
- enumerate all matching records (count them, don't list them),
- apply the arithmetic the question asks for.
- if the documents do not contain the entity the question asks about (e.g. a person's
  name appears in tabular data but not in the doc), say so explicitly and describe the
  lookup chain (e.g. "first find <key> in <which CSV>, then re-query this doc with that key").

CRITICAL OUTPUT RULE:
End your response with a JSON object on its own line. Keep prior reasoning brief — the JSON
MUST appear within your output. Always populate `hint_for_agent`, `relevant_section_headings`,
and `required_lookups` so that a downstream agent benefits even if you cannot answer
directly. Set `answer_columns`/`answer_rows` to [] when not confident.

Format:

{{
  "answer_columns": ["<col>"] or [],
  "answer_rows": [[<value>]] or [],
  "reasoning": "<1 sentence>",
  "evidence": "<exact quote or empty string>",
  "hint_for_agent": "<1-3 sentences describing what these documents hold, the structure
    (keyed by what?), and how the downstream agent should use them>",
  "relevant_section_headings": ["<heading 1>", "<heading 2>", ...],
  "required_lookups": [
    {{"from_file": "<csv or db filename inside context>",
      "what_to_find": "<e.g. Angela Sanders's link_to_major>",
      "then_query_doc_with": "<the resulting value e.g. recxK3MHQFbR9J5uO>"}}
  ]
}}"""


def _strip_fences(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        m = re.match(r"^```(?:json|JSON)?\s*\n?([\s\S]+?)\n?```\s*$", t)
        if m:
            return m.group(1).strip()
    return t


def _extract_json(text: str) -> dict | None:
    t = _strip_fences(text)
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    # Find last balanced object.
    best = None
    depth = 0
    starts: list[int] = []
    for i, ch in enumerate(t):
        if ch == "{":
            if depth == 0:
                starts.append(i)
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and starts:
                s = starts.pop()
                snippet = t[s:i + 1]
                try:
                    o = json.loads(snippet)
                    if isinstance(o, dict):
                        best = o
                except Exception:
                    pass
    return best


def _estimate_tokens(chars: int) -> int:
    return int(chars / CHARS_PER_TOKEN)


_NOT_FOUND_PHRASES = (
    "not found", "not contain", "not available", "cannot be determined",
    "no records", "no matching", "no data", "no information",
    "unable to", "does not specify", "do not specify",
    "insufficient information", "cannot determine", "unavailable",
)


def _looks_like_not_found(rows: list, reasoning: str) -> bool:
    """Detect LLM apologies that would poison a short-circuit.

    Reject when the only answer cell is a long apologetic sentence, or when
    the reasoning field itself admits the docs don't contain the answer.
    """
    reason_lc = (reasoning or "").lower()
    if any(p in reason_lc for p in _NOT_FOUND_PHRASES):
        return True
    if not rows:
        return False
    # Reject outputs that are structurally present but semantically empty.
    if all(
        isinstance(r, (list, tuple))
        and all((c is None) or (isinstance(c, str) and not c.strip()) for c in r)
        for r in rows
    ):
        return True
    # Scalar answer: one row, one cell. If it's a long textual apology, reject.
    if len(rows) == 1 and isinstance(rows[0], (list, tuple)) and len(rows[0]) == 1:
        cell = rows[0][0]
        if isinstance(cell, str):
            cell_lc = cell.lower()
            if any(p in cell_lc for p in _NOT_FOUND_PHRASES):
                return True
            if cell_lc in {"n/a", "na", "unknown", "not applicable"}:
                return True
            # Sentence-shaped answer for a scalar slot (long, has spaces, no digits).
            if len(cell) > 40 and " " in cell and not any(c.isdigit() for c in cell):
                return True
    return False


CHEAP_PREFLIGHT_PROMPT = """You are a planning helper for a data agent.

You will NOT see the full reference documents. Instead, you see the task
question and the database schema (knowledge.md). Your job is to leave the
downstream agent with structured guidance so it knows the lookup chain.

QUESTION:
{question}

SCHEMA / knowledge.md:
{knowledge}

LIST OF AVAILABLE FILES (filename + type, NO content):
{files_listing}

INSTRUCTIONS:
- Do NOT guess answer values. You haven't read the doc bodies.
- Produce a hint that names: (a) the lookup chain (which tabular file to query
  first, then which document to consult), and (b) which entity / key to look
  for.
- Be specific about JOIN paths when the schema makes them obvious.

OUTPUT (JSON on its own line at the end):

{{
  "answer_columns": [],
  "answer_rows": [],
  "reasoning": "<1 sentence: which file holds the answer-source data>",
  "evidence": "",
  "hint_for_agent": "<2-3 sentences: what each file holds and the lookup chain to follow>",
  "relevant_section_headings": [],
  "required_lookups": [
    {{"from_file": "<csv/db filename>",
      "what_to_find": "<entity or column to look up>",
      "then_query_doc_with": "<key to use when re-querying the document>"}}
  ]
}}"""


def _write_prediction(pred_path: Path, columns: list, rows: list) -> None:
    import pandas as pd
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    if not columns:
        pred_path.write_text("answer\n\n", encoding="utf-8")
        return
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(pred_path, index=False, encoding="utf-8")


def maybe_cheap_preflight(
    manifest: dict,
    question: str,
    out_dir: Path,
    llm,
) -> dict[str, Any]:
    """Cheap, always-on doc preflight: reads only the schema (knowledge.md)
    and the list of available files. Does NOT load doc bodies. Produces a
    hint + required_lookups JSON.

    Cost: ~30s wall (one LLM call, max_tokens=2000).

    Always writes `out_dir/knowledge_addendum.md` when it produces a hint,
    so downstream framework_a can pick it up the same way the old
    maybe_long_context_read did.

    Returns: {"fired": bool, "succeeded": False (never short-circuits),
              "hint_for_agent": str, "addendum_written": bool, ...}
    """
    result: dict[str, Any] = {"fired": False, "succeeded": False, "mode": "cheap"}

    # Build the schema + file listing (cheap — no doc body loading).
    km = manifest.get("knowledge_md", {})
    knowledge_text = (km.get("raw_text") or "")[:8000]
    if not knowledge_text.strip():
        result["reason"] = "no_knowledge_md"
        return result

    files_lines: list[str] = []
    for f in manifest.get("files", []) or []:
        if f.get("is_scratch"):
            continue
        rel = f.get("rel_path") or f.get("path") or ""
        ftype = f.get("type") or "?"
        try:
            sz = Path(f["path"]).stat().st_size
        except Exception:
            sz = 0
        files_lines.append(f"- {rel} ({ftype}, {sz} bytes)")
    files_listing = "\n".join(files_lines[:40]) if files_lines else "(none)"

    prompt = CHEAP_PREFLIGHT_PROMPT.format(
        question=question,
        knowledge=knowledge_text,
        files_listing=files_listing,
    )
    result["fired"] = True
    result["prompt_chars"] = len(prompt)

    try:
        raw = llm.chat(
            [{"role": "user", "content": prompt}],
            max_tokens=2000,
            max_retries=1,
            purpose="phase_0b_cheap_preflight",
        )
    except Exception as exc:
        result["error"] = f"llm_call_failed: {type(exc).__name__}: {exc}"[:300]
        return result
    result["raw_len"] = len(raw or "")

    obj = _extract_json(raw or "")
    if not obj:
        # Fallback: salvage hint from prose tail.
        salvaged = _salvage_hint_from_prose(raw or "")
        if salvaged:
            _write_addendum(out_dir / "knowledge_addendum.md", question, salvaged, [], [])
            result["hint_for_agent"] = salvaged[:1000]
            result["addendum_written"] = True
        result["reason"] = "no_json_in_response"
        return result

    hint = (obj.get("hint_for_agent") or "").strip()
    headings = obj.get("relevant_section_headings") or []
    lookups = obj.get("required_lookups") or []
    if hint or lookups:
        _write_addendum(out_dir / "knowledge_addendum.md", question, hint, headings, lookups)
        result["hint_for_agent"] = hint[:1000]
        result["required_lookups"] = lookups[:10] if isinstance(lookups, list) else []
        result["addendum_written"] = True
        result["reason"] = "hint_only"
    else:
        result["reason"] = "empty_hint"
    return result


def maybe_long_context_read(
    manifest: dict,
    question: str,
    context_dir: Path,
    llm,
    out_dir: Path,
) -> dict[str, Any]:
    """Try to answer the task by loading all markdown docs into one LLM prompt.

    Returns a result dict:
      {"fired": bool, "succeeded": bool, "reason": str, ...}

    If succeeded, the caller should write the prediction and skip the normal
    planning/execution phases. We also write prediction.csv ourselves for
    convenience so the caller can just return.
    """
    result: dict[str, Any] = {"fired": False, "succeeded": False}

    # Gather MD files + sizes + structured-data sizes (non-scratch only).
    md_paths: list[Path] = []
    md_total_bytes = 0
    structured_bytes = 0
    for f in manifest.get("files", []):
        if f.get("is_scratch"):
            continue
        p = Path(f.get("path", ""))
        if f.get("type") == "markdown":
            try:
                sz = p.stat().st_size
            except Exception:
                sz = 0
            md_paths.append(p)
            md_total_bytes += sz
        elif f.get("type") in ("csv", "json", "sqlite"):
            try:
                structured_bytes += p.stat().st_size
            except Exception:
                pass

    if md_total_bytes < LONG_READ_GATE_MD_BYTES:
        result["reason"] = f"insufficient_md_bytes({md_total_bytes})"
        return result

    if structured_bytes >= LONG_READ_STRUCTURED_BYTES:
        result["reason"] = f"structured_data_dominant({structured_bytes}B)"
        return result

    # Build the combined document block. Include the knowledge.md if present — it
    # often has the conventions the answer depends on.
    doc_chunks: list[str] = []
    total_chars = 0
    for p in md_paths:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        header = f"\n\n=== {p.name} ({len(text)} chars) ===\n"
        doc_chunks.append(header + text)
        total_chars += len(header) + len(text)
    km = manifest.get("knowledge_md", {})
    if km.get("present") and km.get("raw_text"):
        body = km["raw_text"][:6000]
        doc_chunks.append(f"\n\n=== knowledge.md (excerpt) ===\n{body}")
        total_chars += len(body)

    est_tokens = _estimate_tokens(total_chars)
    if est_tokens > LONG_READ_TOKEN_BUDGET:
        result["reason"] = f"doc_too_large(~{est_tokens}tok)"
        result["est_tokens"] = est_tokens
        return result

    result["fired"] = True
    result["est_tokens"] = est_tokens
    result["md_files"] = [p.name for p in md_paths]

    prompt = PROMPT.format(question=question, documents="".join(doc_chunks))
    try:
        # Bounded budget: 12k output tokens + single attempt. 8k was too tight
        # for 99K-token inputs (task_418) — the model spent all 8k on reasoning
        # without emitting the JSON. 12k gives the JSON room to land without
        # blowing past ~200s wall.
        raw = llm.chat(
            [{"role": "user", "content": prompt}],
            max_tokens=12000,
            max_retries=1,
            purpose="phase_0b_long_read",
        )
    except Exception as exc:
        result["error"] = f"llm_call_failed: {type(exc).__name__}: {exc}"[:300]
        return result

    obj = _extract_json(raw)
    if not obj:
        # Fallback: if JSON didn't land but the model produced reasoning prose,
        # salvage a hint by taking the tail of the response (it usually
        # concludes with a summary statement about what to do).
        salvaged_hint = _salvage_hint_from_prose(raw or "")
        if salvaged_hint:
            _write_addendum(
                out_dir / "knowledge_addendum.md",
                question,
                salvaged_hint,
                [],  # no structured headings extractable from prose
                [],  # no structured lookups
            )
            result["addendum_written"] = True
            result["hint_for_agent"] = salvaged_hint[:1000]
        result["reason"] = "no_json_in_response"
        result["raw_preview"] = (raw or "")[-800:]
        result["raw_len"] = len(raw or "")
        return result

    # Always extract hint fields so they can be passed to the agent even if the
    # direct answer fails or is rejected. This means the long-read's LLM work is
    # never wasted — we get structured guidance for ReAct on every call.
    hint = (obj.get("hint_for_agent") or "").strip()
    headings = obj.get("relevant_section_headings") or []
    lookups = obj.get("required_lookups") or []
    if hint or headings or lookups:
        result["hint_for_agent"] = hint[:1000]
        result["relevant_section_headings"] = [str(h)[:200] for h in headings][:10] if isinstance(headings, list) else []
        result["required_lookups"] = lookups[:10] if isinstance(lookups, list) else []
        # Persist these for the agent to consume.
        _write_addendum(out_dir / "knowledge_addendum.md", question, hint, headings, lookups)
        result["addendum_written"] = True

    cols = obj.get("answer_columns") or []
    rows = obj.get("answer_rows") or []
    if not cols or not isinstance(rows, list):
        result["reason"] = "missing_columns_or_rows"
        result["obj_keys"] = list(obj.keys())
        return result

    if not rows:
        # Empty answer with non-empty hints is a deliberate "I couldn't answer
        # but here's how to" outcome. Treat as failure for short-circuiting,
        # but the addendum still flows to ReAct.
        result["reason"] = "empty_rows_with_hints"
        return result

    # Guard against obviously-bad answers: empty string for a scalar, non-list rows.
    if rows and not all(isinstance(r, (list, tuple)) for r in rows):
        result["reason"] = "rows_not_list_of_lists"
        return result

    # Guard against "LLM gave up" answers. These short-circuit ReAct even though
    # the real answer is in the structured tables long_read didn't consult.
    # Falling through lets the ReAct loop query CSV/SQLite directly.
    if _looks_like_not_found(rows, obj.get("reasoning") or ""):
        result["reason"] = "not_found_acknowledgment"
        result["rejected_rows"] = rows[:3]
        return result

    try:
        _write_prediction(out_dir / "prediction.csv", list(cols), [list(r) for r in rows])
    except Exception as exc:
        result["error"] = f"write_failed: {type(exc).__name__}: {exc}"[:300]
        return result

    result["succeeded"] = True
    result["columns"] = list(cols)
    result["n_rows"] = len(rows)
    result["reasoning"] = (obj.get("reasoning") or "")[:500]
    result["evidence"] = (obj.get("evidence") or "")[:500]
    if result["evidence"].strip().lower() in {"n/a", "na", "unknown", "not applicable"}:
        result["succeeded"] = False
        result["reason"] = "non_evidentiary_output"
    return result


def _salvage_hint_from_prose(text: str) -> str:
    """Extract a short hint from a prose-only LLM response (no valid JSON).

    Returns the last 1-3 substantive sentences before any trailing JSON
    fragment, or "" if the text doesn't look useful. Used when the model
    burned its token budget on reasoning and never closed the JSON.
    """
    if not text or len(text) < 50:
        return ""
    # Drop any trailing partial JSON fragment.
    txt = text.strip()
    # Strip trailing braces/quotes if it looks like a partial JSON.
    while txt and txt[-1] in '{[}":,\n':
        txt = txt[:-1]
    # Take the last ~800 chars and trim to last 3 sentences.
    tail = txt[-1500:]
    sentences = re.split(r"(?<=[.!?])\s+", tail)
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return ""
    last = " ".join(sentences[-3:])
    if len(last) < 40:
        return ""
    return last[:1000]


def _write_addendum(
    path: Path,
    question: str,
    hint: str,
    headings: list,
    lookups: list,
) -> None:
    """Write a small markdown file the downstream agent can use as a hint.

    The agent's enrichment / system-prompt builder picks this up and includes
    it alongside knowledge.md so the agent starts the ReAct loop already
    knowing what these docs hold and what lookups to do first.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except Exception:
        return
    lines: list[str] = []
    lines.append("# Doc preflight summary (auto-generated by Phase 0b)")
    lines.append("")
    lines.append(f"**Question:** {question}")
    lines.append("")
    if hint:
        lines.append("## Hint for agent")
        lines.append(hint)
        lines.append("")
    if isinstance(headings, list) and headings:
        lines.append("## Most relevant document sections")
        for h in headings[:10]:
            lines.append(f"- {h}")
        lines.append("")
    if isinstance(lookups, list) and lookups:
        lines.append("## Required tabular lookups (do these BEFORE re-querying the doc)")
        for lk in lookups[:10]:
            if isinstance(lk, dict):
                fr = lk.get("from_file", "?")
                what = lk.get("what_to_find", "?")
                then = lk.get("then_query_doc_with", "")
                line = f"- From `{fr}`: {what}"
                if then:
                    line += f" → then query the doc with `{then}`"
                lines.append(line)
            else:
                lines.append(f"- {lk}")
        lines.append("")
    try:
        path.write_text("\n".join(lines), encoding="utf-8")
    except Exception:
        pass
