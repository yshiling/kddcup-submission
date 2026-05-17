"""Retroactive deterministic-judge analysis over the 3 calibration replicates.

For each (framework, task) we already have 3 predictions. Pick one using
deterministic rules only (no LLM, no gold) and measure how close we get to
the oracle ceiling (any-of-3-pass).

Rules (in order):
  R1  Reject obviously empty predictions (`answer,""` or zero-column file).
  R2  Reject predictions whose underlying trace shows an execution error.
  R3  Cross-replicate agreement — score each candidate by how many of its
      column signatures (sorted-multiset of cells) appear in OTHER candidates.
      The intuition: a column that 2/3 runs agree on is more trustworthy
      than one that's unique.
  R4  Tie-break by parsimony — fewer columns first, then more rows.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from experiments.shared.evaluation import compare_csv
from experiments.shared.tasks import CLEAN_40

GOLD = ROOT / "data" / "public" / "output"
INPUT = ROOT / "data" / "public" / "input"
RUNS = ROOT / "experiments" / "runs"
RUN_IDS = [
    "qwen35_AS_20260426",
    "qwen35_AS_20260426_r2",
    "qwen35_AS_20260426_r3",
]


def load_pred(path: Path) -> tuple[list, list]:
    if not path.exists():
        return [], []
    try:
        with path.open("r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
    except Exception:
        return [], []
    if not rows:
        return [], []
    cols = rows[0]
    data = rows[1:]
    return cols, data


def is_empty(cols: list, rows: list) -> bool:
    if not cols:
        return True
    if not rows:
        return True
    # Sentinel "answer,''" pattern
    if cols == ["answer"] and all((not r) or r[0] in ("", '""') for r in rows):
        return True
    return False


def trace_has_error(trace_path: Path) -> bool:
    if not trace_path.exists():
        return True
    try:
        t = json.loads(trace_path.read_text(encoding="utf-8"))
    except Exception:
        return True
    phases = t.get("phases", {}) or {}
    plan = phases.get("3_plan", {}) or {}
    if plan.get("error") == "no_plans":
        return True
    return False


def col_signatures(cols: list, rows: list) -> list[tuple]:
    """Return a sorted-multiset tuple per column."""
    sigs = []
    for i, _ in enumerate(cols):
        vals = tuple(sorted(str(r[i]) if i < len(r) else "" for r in rows))
        sigs.append(vals)
    return sigs


def judge(candidates: list[dict]) -> int:
    """Pick best candidate index. Return -1 if all rejected."""
    valid = [(i, c) for i, c in enumerate(candidates)
             if not c["empty"] and not c["error"]]
    if not valid:
        return -1
    if len(valid) == 1:
        return valid[0][0]

    # R3: cross-replicate column-signature agreement
    sigs = {i: set(col_signatures(c["cols"], c["rows"])) for i, c in valid}
    scores = {}
    for i, _ in valid:
        agree = 0
        for j, _ in valid:
            if j == i:
                continue
            agree += len(sigs[i] & sigs[j])
        scores[i] = agree

    max_score = max(scores.values())
    finalists = [i for i, _ in valid if scores[i] == max_score]
    if len(finalists) == 1:
        return finalists[0]

    # R4: parsimony tiebreak — fewer cols, more rows
    return sorted(
        finalists,
        key=lambda i: (len(candidates[i]["cols"]), -len(candidates[i]["rows"])),
    )[0]


def main() -> None:
    per_run_match = {"A": [0, 0, 0], "S": [0, 0, 0]}
    oracle_match = {"A": 0, "S": 0}
    judge_match = {"A": 0, "S": 0}
    judge_no_pick = {"A": 0, "S": 0}
    judge_wrong_pick = {"A": 0, "S": 0}  # all 3 had at least one match, judge picked a non-match
    flippy_recovered = {"A": [], "S": []}  # tasks where judge passed but mean<3
    flippy_lost = {"A": [], "S": []}        # tasks where any-pass exists but judge missed it

    for fw in ("A", "S"):
        for task in CLEAN_40:
            cands = []
            per_match = []
            for ri, run_id in enumerate(RUN_IDS):
                pred_path = RUNS / run_id / fw / task / "prediction.csv"
                trace_path = RUNS / run_id / fw / task / "trace.json"
                cols, rows = load_pred(pred_path)
                cand = {
                    "path": pred_path,
                    "cols": cols,
                    "rows": rows,
                    "empty": is_empty(cols, rows),
                    "error": trace_has_error(trace_path),
                }
                cands.append(cand)
                cmp = compare_csv(pred_path, GOLD / task / "gold.csv")
                m = bool(cmp.get("match"))
                per_match.append(m)
                if m:
                    per_run_match[fw][ri] += 1
            n_pass = sum(per_match)
            if n_pass >= 1:
                oracle_match[fw] += 1
            pick = judge(cands)
            if pick < 0:
                judge_no_pick[fw] += 1
                if n_pass >= 1:
                    flippy_lost[fw].append(task)
                continue
            picked_match = per_match[pick]
            if picked_match:
                judge_match[fw] += 1
                if n_pass < 3:
                    flippy_recovered[fw].append(task)
            else:
                if n_pass >= 1:
                    judge_wrong_pick[fw] += 1
                    flippy_lost[fw].append(task)

    print("=" * 70)
    print(f"{'':4} {'r1':>4} {'r2':>4} {'r3':>4} {'mean':>6} {'oracle':>7} {'judge':>6}")
    print("-" * 70)
    for fw in ("A", "S"):
        m = per_run_match[fw]
        mean = sum(m) / 3
        print(f"{fw:<4} {m[0]:>4} {m[1]:>4} {m[2]:>4} {mean:>6.1f} "
              f"{oracle_match[fw]:>7} {judge_match[fw]:>6}")
    print()
    for fw in ("A", "S"):
        recov = sorted(flippy_recovered[fw])
        lost = sorted(flippy_lost[fw])
        print(f"{fw}: judge recovered {len(recov)} flippy tasks "
              f"({lost and 'lost ' + str(len(lost)) or 'lost 0'})")
        if recov:
            print(f"   recovered: {recov}")
        if lost:
            print(f"   lost     : {lost}")
        print(f"   no-pick  : {judge_no_pick[fw]} tasks (all 3 rejected)")
        print(f"   wrong-pick: {judge_wrong_pick[fw]} tasks (>=1 candidate had right answer, "
              f"judge picked a wrong one)")


if __name__ == "__main__":
    main()
