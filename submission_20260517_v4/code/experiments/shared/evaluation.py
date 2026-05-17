"""Rules-compliant evaluation for KDD Cup 2026 DataAgent-Bench.

Scoring follows https://dataagent.top/rules:

- Per-column signature matching: sort cells within each column; column names and
  column order are ignored; row order is ignored via sort.
- Case-sensitive string comparison ("East Asia" != "east asia").
- Numeric cells: parse as Decimal, ROUND_HALF_UP to 2 decimals
  (e.g., 4200000 -> "4200000.00").
- Date cells: ISO 8601 YYYY-MM-DD (e.g., "2024-3-1" -> "2024-03-01"). Only
  unambiguous year-first formats are normalized.
- Null-ish strings ("null", "none", "nan", "nat", "<na>", "", case-insensitive)
  -> "".
- Whitespace: strip leading/trailing + remove \\r\\n; rest preserved.
- Score = max(0, recall - lambda * extras/pred_cols). Leaderboard = mean over
  tasks.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import pandas as pd

# The rules describe lambda as a "preset constant" but do not publish the value.
# 0.5 is a conservative midpoint; override per call via `lam=` when the official
# value is disclosed.
LAMBDA = 0.5

_NULL_STRINGS = {"", "null", "none", "nan", "nat", "<na>"}
_NUMBER_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_DECIMAL_QUANT = Decimal("0.01")
# Year-first only — avoids MDY/DMY ambiguity.
_DATE_FORMATS = ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d")
_DATETIME_FORMATS = ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S")


def _normalize_cell(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and pd.isna(x):
        return ""
    s = str(x).replace("\r", "").replace("\n", "").strip()
    if s.lower() in _NULL_STRINGS:
        return ""
    if _NUMBER_RE.match(s):
        try:
            return format(Decimal(s).quantize(_DECIMAL_QUANT, rounding=ROUND_HALF_UP), "f")
        except InvalidOperation:
            pass
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    for fmt in _DATETIME_FORMATS:
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%dT%H:%M:%S")
        except ValueError:
            continue
    return s


def load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    for enc in ("utf-8", "utf-8-sig", "latin1", "cp1252"):
        try:
            return pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=False)
        except Exception:
            continue
    return None


def _column_signature(df: pd.DataFrame, col: str) -> tuple[str, ...]:
    return tuple(sorted(_normalize_cell(v) for v in df[col].values))


def _signatures(df: pd.DataFrame) -> Counter:
    return Counter(_column_signature(df, c) for c in df.columns)


def compare_csv(pred_path: Path, gold_path: Path, lam: float = LAMBDA) -> dict[str, Any]:
    pred = load_csv(pred_path)
    gold = load_csv(gold_path)
    if gold is None:
        return {"match": False, "score": 0.0, "recall": 0.0, "reason": "gold missing"}
    if pred is None:
        return {
            "match": False, "score": 0.0, "recall": 0.0,
            "reason": "prediction missing",
            "n_gold_columns": len(gold.columns), "n_pred_columns": 0,
            "n_matched": 0, "n_extra": 0,
        }

    gold_sigs = _signatures(gold)
    pred_sigs = _signatures(pred)

    matched = sum(min(cnt, pred_sigs.get(sig, 0)) for sig, cnt in gold_sigs.items())
    n_gold = len(gold.columns)
    n_pred = len(pred.columns)
    extra = max(0, n_pred - matched)

    recall = matched / n_gold if n_gold > 0 else 0.0
    penalty = lam * (extra / n_pred) if n_pred > 0 else 0.0
    score = max(0.0, recall - penalty)
    is_match = recall == 1.0 and extra == 0

    if is_match:
        reason = "all gold columns matched, no extras"
    elif matched == 0:
        reason = "no column signatures matched"
    else:
        reason = f"matched {matched}/{n_gold} gold columns, {extra} extra"

    return {
        "match": is_match,
        "score": round(score, 6),
        "recall": round(recall, 6),
        "reason": reason,
        "n_gold_columns": n_gold,
        "n_pred_columns": n_pred,
        "n_matched": matched,
        "n_extra": extra,
    }
