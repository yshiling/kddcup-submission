"""Phase 1 ENRICH: deterministic file profiling + knowledge.md parsing.

No LLM calls. Produces a structured manifest for downstream prompts.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

SCRATCH_NAME_PATTERNS = [
    # Original benchmark scratch markers and generic prior-run outputs.
    r"^result$", r"^output$", r"^answer$", r"^tally$", r"^temp$", r"^prediction$",
    # Files left behind by prior agent runs writing to context/ (common pattern).
    # These are NOT original task data and should not be trusted as source-of-truth.
    r"^_extracted_", r"^extracted_", r"^parsed_", r"^filtered_",
    r"^final_", r"^computed_", r"^intermediate_",
    r"_extracted$", r"_parsed$",
    # V4 (§2.2 of V2_IMPROVEMENTS.md): broaden scratch detection so prefix-shaped
    # output/answer/prediction siblings and suffix-shaped *_result/*_prediction
    # files are also suppressed. task_396 ships `final_result.csv` which both
    # ^final_ and _result$ catch; the additions below tighten coverage for sibling
    # patterns. Allowlist in detect_scratch() still rescues known-good doc-extract
    # synthetic CSVs.
    r"^output_", r"^answer_", r"^prediction_",
    r"_result$", r"_prediction$", r"_output$", r"_answer$",
]

DERIVED_HELPER_NAME_PATTERNS = [
    # These often hold useful task-local derivations. They should not be promoted
    # to primary truth, but they are worth surfacing as helper context rather than
    # suppressing entirely via a benchmark-shaped filename blacklist.
    r"_with_visit$",
    r"patients_extracted", r"patients_with_visit", r"patient_data$",
    r"creatinine_data", r"budget_data$", r"advertisement_budgets",
    r"heroes_full", r"filtered_heroes", r"superheroes_parsed$",
    r"qualifying_customers", r"illinois_members", r"active_users",
]


def _read_csv_safe(p: Path, max_rows_for_profile: int = 2000) -> pd.DataFrame | None:
    for enc in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
        try:
            return pd.read_csv(p, encoding=enc, nrows=max_rows_for_profile, low_memory=False)
        except Exception:
            continue
    return None


def profile_csv(p: Path) -> dict[str, Any]:
    df = _read_csv_safe(p)
    if df is None:
        return {"path": str(p), "type": "csv", "error": "could not read"}
    try:
        full_count = sum(1 for _ in open(p, encoding="utf-8", errors="ignore")) - 1
    except Exception:
        full_count = len(df)
    cols = []
    for c in df.columns:
        vals = df[c]
        sample = vals.dropna().unique().tolist()[:8]
        cols.append({
            "name": str(c),
            "dtype": str(vals.dtype),
            "nulls": int(vals.isna().sum()),
            "distinct_sample": [str(v) for v in sample],
        })
    head = df.head(3).to_dict(orient="records")
    return {
        "path": str(p),
        "type": "csv",
        "rows_estimate": full_count,
        "columns": cols,
        "head": head,
    }


def profile_json(p: Path) -> dict[str, Any]:
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return {"path": str(p), "type": "json", "error": str(e)}
    # BIRD pattern: {"table": "name", "records": [...]}
    if isinstance(data, dict) and "records" in data and isinstance(data["records"], list):
        records = data["records"]
        keys = list(records[0].keys()) if records and isinstance(records[0], dict) else []
        return {
            "path": str(p), "type": "json",
            "table_name": data.get("table"),
            "rows_estimate": len(records),
            "keys": keys,
            "head": records[:2],
        }
    if isinstance(data, list):
        n = len(data)
        keys: list[str] = []
        if n and isinstance(data[0], dict):
            keys = list(data[0].keys())
        sample = data[:2]
        return {"path": str(p), "type": "json", "rows_estimate": n, "keys": keys, "head": sample}
    if isinstance(data, dict):
        return {"path": str(p), "type": "json", "keys": list(data.keys()), "head": {k: data[k] for k in list(data)[:5]}}
    return {"path": str(p), "type": "json", "value_preview": str(data)[:200]}


def profile_sqlite(p: Path) -> dict[str, Any]:
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
        out_tables = []
        for t in tables:
            try:
                schema = conn.execute(f"PRAGMA table_info('{t}')").fetchall()
                count = conn.execute(f"SELECT COUNT(*) FROM '{t}'").fetchone()[0]
                cols = [{"name": r[1], "dtype": r[2]} for r in schema]
                rows_head = conn.execute(f"SELECT * FROM '{t}' LIMIT 2").fetchall()
                out_tables.append({"name": t, "rows": count, "columns": cols, "head_rows": [list(r) for r in rows_head]})
            except Exception as e:
                out_tables.append({"name": t, "error": str(e)})
        conn.close()
        return {"path": str(p), "type": "sqlite", "tables": out_tables}
    except Exception as e:
        return {"path": str(p), "type": "sqlite", "error": str(e)}


def profile_markdown(p: Path) -> dict[str, Any]:
    try:
        text = p.read_text(encoding="utf-8")
    except Exception as e:
        return {"path": str(p), "type": "markdown", "error": str(e)}
    headings = re.findall(r"^(#{1,6})\s+(.+?)\s*$", text, re.MULTILINE)
    return {
        "path": str(p),
        "type": "markdown",
        "size": len(text),
        "heading_count": len(headings),
        "headings": [{"level": len(h[0]), "text": h[1]} for h in headings[:40]],
    }


def parse_knowledge_md(p: Path) -> dict[str, Any]:
    """Extract metric definitions, examples, conventions verbatim."""
    try:
        text = p.read_text(encoding="utf-8")
    except Exception:
        return {"present": False}
    # Split by top-level headings
    sections = re.split(r"^#{1,3}\s+", text, flags=re.MULTILINE)
    metric_defs: dict[str, str] = {}
    examples: list[str] = []
    for sec in sections:
        if not sec.strip():
            continue
        first_line = sec.splitlines()[0].strip() if sec else ""
        body = sec.strip()
        low = first_line.lower()
        if any(k in low for k in ("metric", "definition", "formula", "kpi")):
            # metric_name = first line up to colon or end
            name = re.split(r"[:\n]", first_line)[0].strip()
            metric_defs[name[:80]] = body[:1000]
        if any(k in low for k in ("example", "use case", "exemplar")):
            examples.append(body[:1200])
    return {
        "present": True,
        "size": len(text),
        "raw_text": text[:8000],  # cap
        "metric_definitions": metric_defs,
        "examples": examples[:5],
    }


def detect_scratch(p: Path) -> bool:
    name = p.stem.lower()
    # Allowlist: our own doc-extraction synthetic CSVs are intentional, not scratch.
    if name.startswith("_extracted_"):
        return False
    for pat in SCRATCH_NAME_PATTERNS:
        if re.search(pat, name):
            return True
    return False


def detect_derived_helper(p: Path) -> bool:
    name = p.stem.lower()
    if detect_scratch(p):
        return False
    for pat in DERIVED_HELPER_NAME_PATTERNS:
        if re.search(pat, name):
            return True
    return False


def walk_context(root: Path) -> list[Path]:
    out = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            out.append(Path(dirpath) / fn)
    return out


def enrich_task(task_dir: Path) -> dict[str, Any]:
    """Build the manifest for a task."""
    task_json = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    ctx = task_dir / "context"

    files_info: list[dict[str, Any]] = []
    scratch_files: list[str] = []
    derived_helper_files: list[str] = []
    knowledge: dict[str, Any] = {"present": False}

    for f in walk_context(ctx):
        rel = f.relative_to(ctx)
        suffix = f.suffix.lower()
        if f.name.lower() == "knowledge.md":
            knowledge = parse_knowledge_md(f)
            continue
        is_scratch = detect_scratch(f)
        is_derived_helper = detect_derived_helper(f)
        if is_scratch:
            scratch_files.append(str(rel))
        elif is_derived_helper:
            derived_helper_files.append(str(rel))
        info: dict[str, Any]
        if suffix == ".csv":
            info = profile_csv(f)
        elif suffix == ".json":
            info = profile_json(f)
        elif suffix in (".db", ".sqlite", ".sqlite3"):
            info = profile_sqlite(f)
        elif suffix == ".md":
            info = profile_markdown(f)
        else:
            info = {"path": str(f), "type": suffix.lstrip("."), "size": f.stat().st_size}
        info["rel_path"] = str(rel)
        info["is_scratch"] = is_scratch
        info["is_derived_helper"] = is_derived_helper
        files_info.append(info)

    return {
        "task_id": task_json["task_id"],
        "difficulty": task_json["difficulty"],
        "question": task_json["question"],
        "files": files_info,
        "scratch_files": scratch_files,
        "derived_helper_files": derived_helper_files,
        "knowledge_md": knowledge,
    }


def manifest_summary_for_prompt(manifest: dict[str, Any], max_chars: int = 12000) -> str:
    """Compact textual summary of the manifest for injection into prompts."""
    lines = []
    lines.append(f"# Task {manifest['task_id']} ({manifest['difficulty']})")
    lines.append(f"Question: {manifest['question']}")
    lines.append("")
    lines.append("## Data files")
    for f in manifest["files"]:
        tag = ""
        if f.get("is_scratch"):
            tag = " [SCRATCH — leftover/prior-run artifact, not source of truth]"
        elif f.get("is_derived_helper"):
            tag = " [DERIVED HELPER — useful cross-check, verify against primary data/docs]"
        if f["type"] == "csv":
            lines.append(f"- {f['rel_path']} (csv, ~{f.get('rows_estimate','?')} rows){tag}")
            # Show each column WITH sample values
            for c in f.get("columns", []):
                samples = c.get("distinct_sample", [])[:5]
                sample_str = ", ".join(repr(s) for s in samples) if samples else ""
                lines.append(f"  {c['name']} ({c['dtype']}, {c.get('nulls',0)} null): {sample_str}")
            if f.get("head"):
                lines.append(f"  head: {str(f['head'][:2])[:500]}")
        elif f["type"] == "json":
            n = f.get("rows_estimate", "?")
            keys = ", ".join(str(k) for k in f.get("keys", []))
            tname = f.get("table_name") or ""
            lines.append(f"- {f['rel_path']} (json, {n} rows{', table='+tname if tname else ''}){tag}")
            if keys:
                lines.append(f"  keys: {keys}")
            # Show first record as a sample
            head = f.get("head")
            if isinstance(head, list) and head:
                lines.append(f"  sample: {str(head[0])[:500]}")
            elif isinstance(head, dict):
                lines.append(f"  sample: {str(head)[:500]}")
        elif f["type"] == "sqlite":
            lines.append(f"- {f['rel_path']} (sqlite){tag}")
            for t in f.get("tables", []):
                cols = ", ".join(f"{c['name']}:{c['dtype']}" for c in t.get("columns", []))
                lines.append(f"  table {t['name']} ({t.get('rows','?')} rows): {cols}")
                if t.get("head_rows"):
                    lines.append(f"    head: {str(t['head_rows'][0])[:300]}")
        elif f["type"] == "markdown":
            lines.append(f"- {f['rel_path']} (markdown, {f.get('size','?')} bytes, {f.get('heading_count',0)} headings){tag}")
        else:
            lines.append(f"- {f['rel_path']} ({f.get('type','?')}){tag}")

    km = manifest.get("knowledge_md", {})
    if km.get("present"):
        lines.append("")
        lines.append("## knowledge.md metric definitions")
        for name, body in (km.get("metric_definitions") or {}).items():
            lines.append(f"- {name}:")
            lines.append(f"    {body[:600]}")
        if km.get("examples"):
            lines.append("## knowledge.md examples (excerpt)")
            for ex in km["examples"][:3]:
                lines.append(f"  {ex[:400]}")

    # Surface any thresholds extracted by the doc-chunking preflight so the planner
    # sees them alongside regular data. This hoists numeric cutoffs (e.g., creatinine
    # upper normal = 1.2 mg/dL) out of the narrative into a structured view.
    for f in manifest["files"]:
        if f.get("rel_path", "").endswith("_extracted_thresholds.json"):
            try:
                import json as _json
                thr_text = Path(f["path"]).read_text(encoding="utf-8")
                thr_obj = _json.loads(thr_text)
                ths = thr_obj.get("thresholds") or []
                if ths:
                    lines.append("")
                    lines.append("## Extracted thresholds (from narrative docs)")
                    for th in ths[:8]:
                        name = th.get("name", "?")
                        unit = th.get("unit", "")
                        lo = th.get("normal_low")
                        hi = th.get("normal_high")
                        rule = th.get("abnormal_if", "")
                        ev = str(th.get("evidence", ""))[:100]
                        lines.append(f"- {name} ({unit}): normal [{lo}, {hi}], abnormal_if: {rule}")
                        if ev:
                            lines.append(f"    evidence: {ev}")
            except Exception:
                pass

    out = "\n".join(lines)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n...[truncated]"
    return out
