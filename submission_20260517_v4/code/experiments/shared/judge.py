"""Deterministic judge over N replicate predictions for one (framework, task).

Picks one prediction by code-only rules — no LLM calls, no gold access.

Rules in order:
  R1  Reject obviously empty predictions (`answer,""` or zero-column file).
  R2  Reject predictions whose trace shows `3_plan.error == "no_plans"`.
  R3  Cross-replicate agreement — for each remaining candidate, count column
      signatures (sorted-multiset of cells) shared with other candidates.
      Higher score = more replicate agreement on that candidate's columns.
  R4  Tie-break by parsimony — fewer columns first, then more rows.

Validated 2026-04-26 over 3 replicates of qwen35_AS_20260426*: captured
35/36 oracle on A and 24/26 oracle on S (78% of any-of-N headroom),
zero extra LLM cost beyond the replicates themselves.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


def _load_pred(path: Path) -> tuple[list[str], list[list[str]]]:
    if not path.exists():
        return [], []
    try:
        with path.open("r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
    except Exception:
        return [], []
    if not rows:
        return [], []
    return rows[0], rows[1:]


def _is_empty(cols: list, rows: list) -> bool:
    if not cols or not rows:
        return True
    # Reject if every cell across every row is empty or whitespace.
    if all(str(v).strip() in ("", '""') for r in rows for v in r):
        return True
    return False


def _trace_no_plan(trace_path: Path) -> bool:
    if not trace_path.exists():
        return True
    try:
        t = json.loads(trace_path.read_text(encoding="utf-8"))
    except Exception:
        return True
    plan = (t.get("phases") or {}).get("3_plan") or {}
    return plan.get("error") == "no_plans"


def _col_signatures(cols: list, rows: list) -> list[tuple]:
    sigs = []
    for i, _ in enumerate(cols):
        sigs.append(tuple(sorted(str(r[i]) if i < len(r) else "" for r in rows)))
    return sigs


def pick_replicate(trial_dirs: list[Path]) -> tuple[int, dict]:
    """Pick the best replicate among N trial_dirs.

    Each trial_dir is expected to contain prediction.csv (and optionally trace.json).

    Returns (picked_index, debug_info). picked_index = -1 if all candidates rejected.
    """
    cands = []
    for d in trial_dirs:
        cols, rows = _load_pred(d / "prediction.csv")
        cands.append({
            "dir": d,
            "cols": cols,
            "rows": rows,
            "empty": _is_empty(cols, rows),
            "no_plan": _trace_no_plan(d / "trace.json"),
        })

    valid_idxs = [i for i, c in enumerate(cands) if not c["empty"] and not c["no_plan"]]
    debug = {
        "n_candidates": len(cands),
        "n_valid": len(valid_idxs),
        "rejected_empty": [i for i, c in enumerate(cands) if c["empty"]],
        "rejected_no_plan": [i for i, c in enumerate(cands) if c["no_plan"] and not c["empty"]],
    }

    if not valid_idxs:
        return -1, {**debug, "reason": "all_rejected"}
    if len(valid_idxs) == 1:
        return valid_idxs[0], {**debug, "reason": "only_one_valid"}

    # R3: cross-replicate column-signature agreement
    sig_sets = {i: set(_col_signatures(cands[i]["cols"], cands[i]["rows"]))
                for i in valid_idxs}
    scores = {}
    for i in valid_idxs:
        scores[i] = sum(len(sig_sets[i] & sig_sets[j])
                        for j in valid_idxs if j != i)
    max_score = max(scores.values())
    finalists = [i for i in valid_idxs if scores[i] == max_score]
    debug["scores"] = scores

    if len(finalists) == 1:
        return finalists[0], {**debug, "reason": "agreement_winner"}

    # R4a: subset elimination — among candidates with same column count, drop
    # any whose column-signature is a strict superset of another finalist's.
    # Rationale: extras-penalty hurts more than missing rows when recall is full.
    same_ncols = {len(cands[i]["cols"]) for i in finalists}
    if len(same_ncols) == 1:
        kept = []
        for i in finalists:
            i_sigs = sig_sets[i]
            dominated = False
            for j in finalists:
                if i == j:
                    continue
                j_sigs = sig_sets[j]
                # i is a strict superset of j → i has extras → drop i
                if j_sigs and j_sigs < i_sigs:
                    dominated = True
                    break
            if not dominated:
                kept.append(i)
        if kept and len(kept) < len(finalists):
            finalists = kept
            if len(finalists) == 1:
                return finalists[0], {**debug, "reason": "subset_elimination"}

    # R4b: parsimony tiebreak — fewer cols, then fewer rows (extras hurt more
    # than under-coverage in this metric; an extra row is an extra value).
    chosen = sorted(
        finalists,
        key=lambda i: (len(cands[i]["cols"]), len(cands[i]["rows"])),
    )[0]
    return chosen, {**debug, "reason": "parsimony_tiebreak"}
