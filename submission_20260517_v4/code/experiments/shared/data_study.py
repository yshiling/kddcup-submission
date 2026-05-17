from __future__ import annotations

import json
import math
import re
import sqlite3
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from experiments.shared.enrichment import detect_scratch
from experiments.shared.execute import _locate_context_files


def _normalize_name(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")
    if s.endswith("ies"):
        s = s[:-3] + "y"
    elif s.endswith("s") and not s.endswith("ss"):
        s = s[:-1]
    return s


def _tokenize_name(text: str) -> set[str]:
    return {tok for tok in _normalize_name(text).split("_") if tok}


def _looks_like_date_name(name: str) -> bool:
    return any(tok in _tokenize_name(name) for tok in {"date", "time", "year", "month", "day", "timestamp"})


def _looks_like_key_name(name: str) -> bool:
    toks = _tokenize_name(name)
    return bool(toks & {"id", "code", "key", "uuid", "number", "no", "name", "email"})


def _safe_json_records(path: Path) -> pd.DataFrame | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if isinstance(payload, dict) and isinstance(payload.get("records"), list):
        records = payload["records"]
    elif isinstance(payload, list):
        records = payload
    else:
        return None
    if not records or not isinstance(records[0], dict):
        return None
    return pd.DataFrame(records)


def _sample_csv(path: Path, sample_rows: int) -> pd.DataFrame | None:
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, nrows=sample_rows, low_memory=False, encoding=encoding)
        except (UnicodeDecodeError, ValueError):
            continue
        except Exception:
            return None
    try:
        return pd.read_csv(path, nrows=sample_rows, low_memory=False, encoding="utf-8", encoding_errors="replace")
    except Exception:
        return None


def _sqlite_tables(path: Path) -> list[str]:
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [str(row[0]) for row in rows]
    finally:
        conn.close()


def _sample_sqlite_table(path: Path, table_name: str, sample_rows: int) -> pd.DataFrame | None:
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        query = f"SELECT * FROM [{table_name}] LIMIT {int(sample_rows)}"
        return pd.read_sql_query(query, conn)
    except Exception:
        return None
    finally:
        conn.close()


def _exact_sqlite_count(path: Path, table_name: str) -> int | None:
    conn = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        row = conn.execute(f"SELECT COUNT(*) FROM [{table_name}]").fetchone()
        return int(row[0]) if row else None
    except Exception:
        return None
    finally:
        conn.close()


def _exact_csv_count(path: Path) -> int | None:
    try:
        return max(sum(1 for _ in open(path, encoding="utf-8", errors="ignore")) - 1, 0)
    except Exception:
        return None


def _series_sample_values(series: pd.Series, limit: int = 8) -> list[str]:
    vals = series.dropna().astype(str)
    out: list[str] = []
    for value in vals:
        value = " ".join(value.strip().split())
        if not value:
            continue
        if value not in out:
            out.append(value[:80])
        if len(out) >= limit:
            break
    return out


def _normalized_value_set(series: pd.Series, limit: int = 200) -> set[str]:
    vals = []
    for value in series.dropna().astype(str).tolist():
        norm = re.sub(r"\s+", " ", value.strip().lower())
        if not norm or len(norm) > 80:
            continue
        vals.append(norm)
        if len(vals) >= limit:
            break
    return set(vals)


def _column_profile(df: pd.DataFrame, column_name: str) -> dict[str, Any]:
    series = df[column_name]
    non_null = series.dropna()
    sample_size = max(len(non_null), 1)
    distinct_count = int(non_null.astype(str).nunique()) if len(non_null) else 0
    unique_ratio = distinct_count / sample_size if sample_size else 0.0
    numeric_ratio = 0.0
    if len(non_null):
        coerced = pd.to_numeric(non_null, errors="coerce")
        numeric_ratio = float(coerced.notna().mean())
    toks = _tokenize_name(column_name)
    role = "attribute"
    if _looks_like_key_name(column_name) and unique_ratio >= 0.95:
        role = "primary_key_candidate"
    elif toks & {"id", "code", "key", "number"} or column_name.lower().endswith("_id"):
        role = "foreign_key_candidate"
    elif numeric_ratio >= 0.9 and unique_ratio < 0.9:
        role = "measure_candidate"
    elif _looks_like_date_name(column_name):
        role = "date_candidate"
    elif distinct_count <= 20:
        role = "category_candidate"
    return {
        "name": str(column_name),
        "dtype": str(series.dtype),
        "null_count": int(series.isna().sum()),
        "sample_non_null": int(len(non_null)),
        "distinct_count_sample": distinct_count,
        "unique_ratio_sample": round(unique_ratio, 3),
        "role": role,
        "sample_values": _series_sample_values(series),
    }


def _infer_table_intent(columns: list[dict[str, Any]], row_count: int | None, sample_rows: int) -> dict[str, str]:
    primary_keys = [c["name"] for c in columns if c["role"] == "primary_key_candidate"]
    foreign_keys = [c["name"] for c in columns if c["role"] == "foreign_key_candidate"]
    measures = [c["name"] for c in columns if c["role"] == "measure_candidate"]
    dates = [c["name"] for c in columns if c["role"] == "date_candidate"]
    categories = [c["name"] for c in columns if c["role"] == "category_candidate"]
    grain = "unknown"
    rationale = "No strong grain signal found."
    effective_rows = row_count or sample_rows
    if len(primary_keys) == 1 and not measures:
        grain = "entity"
        rationale = f"Single high-uniqueness key candidate `{primary_keys[0]}` with mostly descriptive columns."
    elif len(foreign_keys) >= 2 and len(measures) <= 1:
        grain = "mapping"
        rationale = f"Multiple foreign-key-like columns ({', '.join(foreign_keys[:3])}) suggest a bridge/mapping table."
    elif measures and (dates or effective_rows > max(sample_rows * 2, 200)):
        grain = "transaction_or_event"
        rationale = "Contains measure columns plus date/high-row-count signals."
    elif measures and len(categories) >= 1 and len(primary_keys) == 0:
        grain = "aggregate_or_helper"
        rationale = "Contains measures with weak row identity; may be a derived summary/helper table."
    elif len(primary_keys) == 1:
        grain = "entity_or_event"
        rationale = f"Unique key `{primary_keys[0]}` exists, but measures/dates make the entity type ambiguous."
    return {"grain": grain, "rationale": rationale}


def _asset_label(asset: dict[str, Any]) -> str:
    if asset.get("table_name"):
        return f"{asset['rel_path']}::{asset['table_name']}"
    return str(asset["rel_path"])


def _asset_priority(asset: dict[str, Any]) -> tuple[int, str]:
    rel = str(asset.get("rel_path") or "")
    base = Path(rel).name.lower()
    extracted = 1 if base.startswith("_extracted_") else 0
    helper = 1 if asset.get("is_derived_helper") else 0
    return (extracted + helper, rel)


def _column_name_score(left: str, right: str) -> float:
    left_norm = _normalize_name(left)
    right_norm = _normalize_name(right)
    if left_norm == right_norm:
        return 1.0
    left_tokens = _tokenize_name(left)
    right_tokens = _tokenize_name(right)
    if not left_tokens or not right_tokens:
        return 0.0
    overlap = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    return overlap / union if union else 0.0


def _relation_hint(left_unique: float, right_unique: float) -> str:
    if left_unique >= 0.95 and right_unique >= 0.95:
        return "one_to_one_or_lookup"
    if left_unique >= 0.95 and right_unique < 0.95:
        return "one_to_many"
    if left_unique < 0.95 and right_unique >= 0.95:
        return "many_to_one"
    return "many_to_many_or_weak"


def _study_pair(left: dict[str, Any], right: dict[str, Any], max_candidates_per_pair: int = 3) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    left_cols = left["columns"]
    right_cols = right["columns"]
    for lcol in left_cols:
        for rcol in right_cols:
            name_score = _column_name_score(lcol["name"], rcol["name"])
            if name_score <= 0 and not (
                _looks_like_key_name(lcol["name"]) and _looks_like_key_name(rcol["name"])
            ):
                continue
            lset = left["value_sets"].get(lcol["name"], set())
            rset = right["value_sets"].get(rcol["name"], set())
            if not lset or not rset:
                continue
            overlap = lset & rset
            overlap_count = len(overlap)
            overlap_ratio = overlap_count / max(min(len(lset), len(rset)), 1)
            if overlap_ratio < 0.15 and overlap_count < 3 and name_score < 1.0:
                continue
            confidence = 0.55 * name_score + 0.45 * min(overlap_ratio, 1.0)
            candidates.append(
                {
                    "left_column": lcol["name"],
                    "right_column": rcol["name"],
                    "confidence": round(confidence, 3),
                    "name_similarity": round(name_score, 3),
                    "overlap_ratio_sample": round(overlap_ratio, 3),
                    "overlap_count_sample": overlap_count,
                    "relation_hint": _relation_hint(lcol["unique_ratio_sample"], rcol["unique_ratio_sample"]),
                    "matching_examples": sorted(list(overlap))[:5],
                }
            )
    candidates.sort(
        key=lambda item: (
            item["confidence"],
            item["overlap_count_sample"],
            item["name_similarity"],
        ),
        reverse=True,
    )
    best = candidates[:max_candidates_per_pair]
    for item in best:
        item["left_table"] = _asset_label(left)
        item["right_table"] = _asset_label(right)
        item["left_is_helper"] = bool(left.get("is_derived_helper"))
        item["right_is_helper"] = bool(right.get("is_derived_helper"))
    return best


def _resolve_requested_assets(context_dir: Path, paths: list[str] | None) -> set[str] | None:
    if not paths:
        return None
    files = _locate_context_files(context_dir)
    resolved: set[str] = set()
    for raw in paths:
        text = str(raw).strip()
        if not text:
            continue
        if "::" in text:
            resolved.add(text)
            continue
        p = files.get(text) or files.get(Path(text).name) or files.get(Path(text).stem)
        if p is None:
            continue
        rel = str(p.relative_to(context_dir)).replace("\\", "/")
        resolved.add(rel)
    return resolved


def study_data(
    context_dir: Path,
    *,
    paths: list[str] | None = None,
    max_tables: int = 8,
    sample_rows: int = 1000,
    max_pairs: int = 12,
) -> dict[str, Any]:
    selected = _resolve_requested_assets(context_dir, paths)
    assets: list[dict[str, Any]] = []
    warnings: list[str] = []
    for path in sorted(context_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(context_dir)).replace("\\", "/")
        if detect_scratch(path) and not path.name.startswith("_extracted_"):
            continue
        suffix = path.suffix.lower()
        if suffix == ".csv":
            if selected is not None and rel not in selected and path.name not in selected and path.stem not in selected:
                continue
            df = _sample_csv(path, sample_rows)
            if df is None or df.empty:
                continue
            assets.append(
                {
                    "rel_path": rel,
                    "table_name": None,
                    "row_count": _exact_csv_count(path),
                    "is_derived_helper": path.name.startswith("_extracted_"),
                    "dataframe": df,
                }
            )
        elif suffix == ".json":
            if selected is not None and rel not in selected and path.name not in selected and path.stem not in selected:
                continue
            df = _safe_json_records(path)
            if df is None or df.empty:
                continue
            assets.append(
                {
                    "rel_path": rel,
                    "table_name": None,
                    "row_count": int(len(df)),
                    "is_derived_helper": path.name.startswith("_extracted_"),
                    "dataframe": df.head(sample_rows),
                }
            )
        elif suffix in {".db", ".sqlite", ".sqlite3"}:
            table_names = _sqlite_tables(path)
            for table_name in table_names:
                label = f"{rel}::{table_name}"
                if selected is not None and label not in selected and rel not in selected and path.name not in selected and path.stem not in selected:
                    continue
                df = _sample_sqlite_table(path, table_name, sample_rows)
                if df is None or df.empty:
                    continue
                assets.append(
                    {
                        "rel_path": rel,
                        "table_name": table_name,
                        "row_count": _exact_sqlite_count(path, table_name),
                        "is_derived_helper": path.name.startswith("_extracted_"),
                        "dataframe": df,
                    }
                )
    assets.sort(key=_asset_priority)

    studied_tables: list[dict[str, Any]] = []
    prepared_assets: list[dict[str, Any]] = []
    for asset in assets[:max_tables]:
        df = asset.pop("dataframe")
        columns = [_column_profile(df, column_name) for column_name in list(df.columns)]
        value_sets = {c["name"]: _normalized_value_set(df[c["name"]]) for c in columns}
        intent = _infer_table_intent(columns, asset.get("row_count"), sample_rows)
        studied = {
            "table": _asset_label(asset),
            "row_count": asset.get("row_count"),
            "sample_row_count": int(len(df)),
            "column_count": int(len(df.columns)),
            "grain": intent["grain"],
            "grain_rationale": intent["rationale"],
            "likely_primary_keys": [c["name"] for c in columns if c["role"] == "primary_key_candidate"][:3],
            "likely_foreign_keys": [c["name"] for c in columns if c["role"] == "foreign_key_candidate"][:5],
            "date_columns": [c["name"] for c in columns if c["role"] == "date_candidate"][:4],
            "measure_columns": [c["name"] for c in columns if c["role"] == "measure_candidate"][:6],
            "columns": columns[:20],
        }
        studied_tables.append(studied)
        prepared_assets.append({**asset, "columns": columns, "value_sets": value_sets})

    join_candidates: list[dict[str, Any]] = []
    for left, right in combinations(prepared_assets, 2):
        join_candidates.extend(_study_pair(left, right))
    join_candidates.sort(
        key=lambda item: (
            item["confidence"],
            item["overlap_count_sample"],
            item["name_similarity"],
        ),
        reverse=True,
    )
    join_candidates = join_candidates[:max_pairs]

    strong_canonical_pairs = [
        item for item in join_candidates
        if item.get("confidence", 0) >= 0.65 and not item.get("left_is_helper") and not item.get("right_is_helper")
    ]
    joined_tables = {item["left_table"] for item in strong_canonical_pairs} | {item["right_table"] for item in strong_canonical_pairs}
    helper_only_tables = {
        item["left_table"]
        for item in join_candidates
        if item.get("left_is_helper") != item.get("right_is_helper")
    } | {
        item["right_table"]
        for item in join_candidates
        if item.get("left_is_helper") != item.get("right_is_helper")
    }

    if len(studied_tables) < 2:
        warnings.append("Fewer than two tabular assets were available to study.")
    if not join_candidates and len(studied_tables) >= 2:
        warnings.append("No high-confidence join candidates were found from schema names plus sampled value overlap.")
    isolated = [table["table"] for table in studied_tables if table["table"] not in joined_tables]
    if isolated:
        warnings.append(
            "No strong canonical joins found for: " + ", ".join(isolated[:4]) + ". These tables may require narrative mapping or a non-key lookup."
        )
    helper_only = [
        table["table"]
        for table in studied_tables
        if table["table"] in helper_only_tables and table["table"] not in joined_tables
    ]
    if helper_only:
        warnings.append(
            "These tables only connect through helper/extracted artifacts: "
            + ", ".join(helper_only[:4])
            + ". Verify against canonical sources before trusting those joins."
        )

    recommendation = ""
    if join_candidates:
        best = join_candidates[0]
        recommendation = (
            f"Start with `{best['left_table']}` joined to `{best['right_table']}` on "
            f"`{best['left_column']} = {best['right_column']}`. "
            f"Sample overlap={best['overlap_ratio_sample']}, relation={best['relation_hint']}."
        )
    has_missing_canonical_join = bool(isolated)
    has_helper_bridge_only = bool(helper_only)
    return {
        "table_count": len(studied_tables),
        "tables": studied_tables,
        "candidate_joins": join_candidates,
        "warnings": warnings,
        "recommendation": recommendation,
        "has_missing_canonical_join": has_missing_canonical_join,
        "has_helper_bridge_only": has_helper_bridge_only,
        "isolated_tables": isolated,
        "helper_only_tables": helper_only,
    }
