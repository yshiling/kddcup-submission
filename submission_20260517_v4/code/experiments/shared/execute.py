"""Execute Python or SQL candidates safely against a task's context dir.

Each candidate is a dict {label, sql_or_python, lang}. We run them and
return {columns, rows, n_rows, error}.
"""

from __future__ import annotations

import io
import json
import re
import sqlite3
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


def _locate_context_files(context_dir: Path) -> dict[str, Path]:
    """Return short-name → absolute path for CSV/JSON/SQLite/MD in context."""
    out: dict[str, Path] = {}
    for p in context_dir.rglob("*"):
        if p.is_file():
            # keep both full relative and just-basename
            rel = str(p.relative_to(context_dir)).replace("\\", "/")
            out[rel] = p
            out[p.name] = p
            out[p.stem] = p
    return out


def _json_to_df(p: Path) -> pd.DataFrame | None:
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(data, dict) and "records" in data and isinstance(data["records"], list):
        return pd.DataFrame(data["records"])
    if isinstance(data, list):
        if data and isinstance(data[0], dict):
            return pd.DataFrame(data)
    return None


def _prepare_duckdb(context_dir: Path) -> tuple[duckdb.DuckDBPyConnection, dict[str, str]]:
    """Register every CSV/JSON file as a DuckDB view; attach any .db files.
    Excludes scratch files (leftovers from prior agent runs) so the agent doesn't
    accidentally query stale data."""
    from experiments.shared.enrichment import detect_scratch
    con = duckdb.connect(":memory:")
    registered: dict[str, str] = {}
    for p in context_dir.rglob("*"):
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        stem = p.stem
        # Skip scratch-looking files. Our own _extracted_* synthetic CSVs are
        # explicitly allowed — the agent needs them when doc_extract fires.
        if detect_scratch(p) and not p.name.startswith("_extracted_"):
            continue
        # sanitize name
        safe = re.sub(r"[^A-Za-z0-9_]", "_", stem)
        try:
            if suffix == ".csv":
                csv_path = str(p).replace("'", "''").replace("\\", "/")
                con.execute(f"CREATE OR REPLACE VIEW {safe} AS SELECT * FROM read_csv_auto('{csv_path}', ignore_errors=true)")
                registered[stem] = safe
            elif suffix == ".json":
                df = _json_to_df(p)
                if df is not None and not df.empty:
                    con.register(safe + "_df", df)
                    con.execute(f"CREATE OR REPLACE VIEW {safe} AS SELECT * FROM {safe}_df")
                    registered[stem] = safe
            elif suffix in (".db", ".sqlite", ".sqlite3"):
                try:
                    conn2 = sqlite3.connect(str(p))
                    tables = [r[0] for r in conn2.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
                    for t in tables:
                        try:
                            df = pd.read_sql_query(f"SELECT * FROM '{t}'", conn2)
                            safe_t = re.sub(r"[^A-Za-z0-9_]", "_", t)
                            con.register(safe_t + "_df", df)
                            con.execute(f"CREATE OR REPLACE VIEW {safe_t} AS SELECT * FROM {safe_t}_df")
                            registered[t] = safe_t
                        except Exception:
                            continue
                    conn2.close()
                except Exception:
                    pass
        except Exception:
            continue
    return con, registered


def _sanitize_sql(sql: str) -> str:
    """Normalize common LLM SQL-escaping mistakes and wrapper artifacts.

    Handles:
    - Apostrophes escaped with \\' (C-style) — DuckDB uses doubled '' convention.
    - Markdown code fences: ```sql ... ``` or ```... ``` — strip both ends.
    - Leading/trailing 'sql' language tags.
    """
    if not sql:
        return sql
    s = sql.strip()
    # Strip outer markdown fences if present.
    if s.startswith("```"):
        m = re.match(r"^```(?:sql|SQL)?\s*\n?([\s\S]+?)\n?```\s*$", s)
        if m:
            s = m.group(1).strip()
        else:
            # Fallback: drop the opening fence line and any trailing ```
            s = re.sub(r"^```(?:sql|SQL)?\s*\n?", "", s)
            s = re.sub(r"\n?```\s*$", "", s).strip()
    # Strip lone 'sql' language marker sometimes prepended.
    s = re.sub(r"^(?:sql|SQL)\s*\n", "", s).strip()
    if "\\'" in s:
        s = s.replace("\\'", "''")
    return s


def execute_sql(sql: str, context_dir: Path) -> dict[str, Any]:
    sql = _sanitize_sql(sql)
    try:
        con, registered = _prepare_duckdb(context_dir)
        result = con.execute(sql).fetchdf()
        cols = list(result.columns)
        rows = result.values.tolist()
        con.close()
        return {"columns": cols, "rows": rows, "n_rows": len(rows), "error": None, "registered": list(registered.keys())}
    except Exception as e:
        return {"columns": [], "rows": [], "n_rows": 0, "error": f"{type(e).__name__}: {e}"[:500]}


def execute_python(code: str, context_dir: Path, timeout: int = 30) -> dict[str, Any]:
    """Run python with a `ctx_dir` variable set and expect code to assign `result` as list-of-dicts or DataFrame."""
    ns: dict[str, Any] = {
        "__name__": "__main__",
        "ctx_dir": str(context_dir),
        "context_dir": str(context_dir),
        "Path": Path,
        "pd": pd,
        "json": json,
        "sqlite3": sqlite3,
        "re": re,
    }
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            exec(code, ns)
        result = ns.get("result")
        if isinstance(result, pd.DataFrame):
            return {"columns": list(result.columns), "rows": result.values.tolist(), "n_rows": len(result), "error": None, "stdout": buf.getvalue()[:500]}
        if isinstance(result, list):
            if result and isinstance(result[0], dict):
                cols = list(result[0].keys())
                rows = [[r.get(c) for c in cols] for r in result]
                return {"columns": cols, "rows": rows, "n_rows": len(rows), "error": None, "stdout": buf.getvalue()[:500]}
            if result and isinstance(result[0], (list, tuple)):
                cols = ns.get("columns") or [f"c{i}" for i in range(len(result[0]))]
                return {"columns": list(cols), "rows": [list(r) for r in result], "n_rows": len(result), "error": None, "stdout": buf.getvalue()[:500]}
        if isinstance(result, (int, float, str)):
            return {"columns": ["value"], "rows": [[result]], "n_rows": 1, "error": None, "stdout": buf.getvalue()[:500]}
        return {"columns": [], "rows": [], "n_rows": 0, "error": "code did not set `result` to DataFrame/list/scalar", "stdout": buf.getvalue()[:500]}
    except Exception:
        return {"columns": [], "rows": [], "n_rows": 0, "error": traceback.format_exc()[:800], "stdout": buf.getvalue()[:500]}


def profile_tabular(path_or_stem: str, context_dir: Path) -> dict[str, Any]:
    """Cheap schema/shape profile for a CSV/JSON/SQLite WITHOUT loading the full file.
    Returns row_count (exact for CSV via line-count, via COUNT for DB), columns with dtypes,
    nulls-per-column (from 5k sample), and distinct-value samples."""
    files = _locate_context_files(context_dir)
    p = files.get(path_or_stem) or files.get(path_or_stem.split("/")[-1])
    if p is None:
        # fall back to stem match
        stem = Path(path_or_stem).stem
        p = files.get(stem)
    if p is None:
        return {"error": f"file not found: {path_or_stem}", "available_stems": sorted({Path(f).stem for f in files.keys()})[:20]}
    suffix = p.suffix.lower()
    try:
        if suffix == ".csv":
            row_count = sum(1 for _ in open(p, encoding="utf-8", errors="ignore")) - 1
            sample = pd.read_csv(p, nrows=5000, low_memory=False, encoding_errors="ignore")
            cols = []
            for c in sample.columns:
                s = sample[c]
                vals = s.dropna().astype(str).unique().tolist()[:5]
                cols.append({"name": str(c), "dtype": str(s.dtype),
                             "nulls_in_sample": int(s.isna().sum()), "distinct_sample": vals})
            return {"path": str(p), "type": "csv", "row_count": row_count,
                    "column_count": len(sample.columns), "columns": cols,
                    "note": "nulls from 5k-row sample, not full file"}
        if suffix == ".json":
            import json as _json
            data = _json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "records" in data:
                records = data["records"]
            elif isinstance(data, list):
                records = data
            else:
                return {"path": str(p), "type": "json", "shape": "dict", "keys": list((data or {}).keys())[:20]}
            row_count = len(records)
            cols = list(records[0].keys()) if records and isinstance(records[0], dict) else []
            sample_vals = {}
            for c in cols[:12]:
                vals = list({str(r.get(c)) for r in records[:1000] if isinstance(r, dict)})[:5]
                sample_vals[c] = vals
            return {"path": str(p), "type": "json", "row_count": row_count,
                    "columns": [{"name": c, "distinct_sample": sample_vals.get(c, [])} for c in cols]}
        if suffix in (".db", ".sqlite", ".sqlite3"):
            try:
                conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
                tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
                out = []
                for t in tables:
                    info = conn.execute(f"PRAGMA table_info('{t}')").fetchall()
                    try:
                        cnt = conn.execute(f"SELECT COUNT(*) FROM '{t}'").fetchone()[0]
                    except Exception:
                        cnt = None
                    out.append({"table": t, "row_count": cnt,
                                "columns": [{"name": r[1], "dtype": r[2]} for r in info]})
                conn.close()
                return {"path": str(p), "type": "sqlite", "tables": out}
            except Exception as e:
                return {"path": str(p), "type": "sqlite", "error": str(e)}
        if suffix == ".md":
            text = p.read_text(encoding="utf-8", errors="ignore")
            headings = re.findall(r"^(#{1,4})\s+(.+?)\s*$", text, re.MULTILINE)
            return {"path": str(p), "type": "markdown", "size_bytes": len(text),
                    "heading_count": len(headings),
                    "headings": [{"level": len(h[0]), "text": h[1]} for h in headings[:30]]}
        return {"path": str(p), "type": suffix.lstrip("."), "size_bytes": p.stat().st_size}
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def execute_candidate(candidate: dict[str, Any], context_dir: Path) -> dict[str, Any]:
    lang = (candidate.get("lang") or "").lower()
    code = candidate.get("sql_or_python") or ""
    if lang == "python":
        return execute_python(code, context_dir)
    # default: try SQL first, fall back to python
    if re.search(r"^\s*(select|with)\b", code, re.IGNORECASE):
        return execute_sql(code, context_dir)
    return execute_python(code, context_dir)


def to_csv_text(result: dict[str, Any]) -> str:
    cols = result.get("columns") or []
    rows = result.get("rows") or []
    if not cols:
        return ""
    df = pd.DataFrame(rows, columns=cols)
    return df.to_csv(index=False)


def write_prediction(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = result.get("columns") or []
    rows = result.get("rows") or []
    if not cols:
        path.write_text("empty\n", encoding="utf-8")
        return
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv(path, index=False, encoding="utf-8")
