"""Run both frameworks on the 40 clean tasks, score vs gold, produce comparison.

Modes:
  default                  one execution per (framework, task), summary written.
  --replicates N           run each (framework, task) N times, then a deterministic
                           judge picks the best replicate. Trials live under
                           <run>/<fw>/<task>/trial_<i>/; the judge-picked
                           prediction lands at <run>/<fw>/<task>/prediction.csv.
  --judge-from R1,R2,..    skip execution; treat predictions in each existing
                           run dir as a trial and judge across them. Useful for
                           retroactive aggregation.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from experiments.shared.evaluation import compare_csv
from experiments.shared.judge import pick_replicate
from experiments.shared.llm import LLM
from experiments.shared.tasks import CLEAN_40
from experiments.framework_a.agent import run_framework_a
from experiments.framework_s.pipeline import run_framework_s


ROOT = Path(__file__).parent.parent
INPUT_ROOT = ROOT / "data" / "public" / "input"
GOLD_ROOT = ROOT / "data" / "public" / "output"
RUNS_ROOT = ROOT / "experiments" / "runs"


def _execute(framework: str, task_id: str, out_dir: Path, llm: LLM,
             literal_flag: str) -> dict:
    """Run a single framework execution into out_dir. Returns trace dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    task_dir = INPUT_ROOT / task_id
    try:
        if framework == "A":
            return run_framework_a(task_dir, out_dir, llm, literal_flag=literal_flag)
        else:
            return run_framework_s(task_dir, out_dir, llm, literal_flag=literal_flag)
    except Exception:
        trace = {"framework": framework, "task_id": task_id,
                 "error": traceback.format_exc()[:2000]}
        (out_dir / "error.json").write_text(
            json.dumps(trace, indent=2), encoding="utf-8")
        return trace


def _summary_row(framework: str, task_id: str, trace: dict, pred_path: Path,
                 gold_path: Path) -> dict:
    cmp = compare_csv(pred_path, gold_path)
    summary = {
        "task_id": task_id,
        "framework": framework,
        "match": cmp.get("match", False),
        "score": cmp.get("score", 0.0),
        "recall": cmp.get("recall", 0.0),
        "n_matched": cmp.get("n_matched"),
        "n_extra": cmp.get("n_extra"),
        "n_gold_columns": cmp.get("n_gold_columns"),
        "n_pred_columns": cmp.get("n_pred_columns"),
        "reason": cmp.get("reason", ""),
        "elapsed": trace.get("elapsed_seconds"),
        "tokens_total": (trace.get("tokens") or {}).get("total_tokens"),
        "tokens_prompt": (trace.get("tokens") or {}).get("prompt_tokens"),
        "tokens_completion": (trace.get("tokens") or {}).get("completion_tokens"),
        "llm_calls": (trace.get("tokens") or {}).get("calls"),
    }
    if framework == "A":
        summary["n_steps"] = trace.get("n_steps")
        summary["flags_raised"] = ";".join(trace.get("flags_raised") or [])
        summary["n_candidates"] = trace.get("n_candidates")
        summary["selected_label"] = trace.get("selected_label")
        summary["guards_violated"] = ";".join(trace.get("guards_violated") or [])
    else:
        summary["n_flags"] = len(trace.get("phases", {}).get(
            "2_understand", {}).get("ambiguity_flags_present", []))
        summary["n_plans"] = trace.get("phases", {}).get("3_plan", {}).get("n_plans")
        selection = trace.get("phases", {}).get("5_select", {}) or {}
        summary["selected_label"] = selection.get("chosen_label")
        summary["selection_reason"] = selection.get("reason")
    return summary


def run_one(framework: str, task_id: str, run_id: str, literal_flag: str,
            model: str | None = None) -> dict:
    """Single-replicate path. Backwards-compatible default."""
    out_dir = RUNS_ROOT / run_id / framework / task_id
    trace = _execute(framework, task_id, out_dir, LLM(model=model), literal_flag)
    return _summary_row(
        framework, task_id, trace,
        out_dir / "prediction.csv",
        GOLD_ROOT / task_id / "gold.csv",
    )


def run_replicates(framework: str, task_id: str, run_id: str, n: int,
                   literal_flag: str, model: str | None) -> dict:
    """Run N executions, judge across them, write the picked prediction at top level."""
    base = RUNS_ROOT / run_id / framework / task_id
    base.mkdir(parents=True, exist_ok=True)
    trial_dirs = [base / f"trial_{i}" for i in range(n)]
    traces = []
    for td in trial_dirs:
        traces.append(_execute(framework, task_id, td, LLM(model=model), literal_flag))
    return _judge_and_summarize(framework, task_id, base, trial_dirs, traces)


def run_judge_from(framework: str, task_id: str, run_id: str,
                   source_run_ids: list[str]) -> dict:
    """Skip execution; treat each source_run_id's prediction as a trial."""
    base = RUNS_ROOT / run_id / framework / task_id
    base.mkdir(parents=True, exist_ok=True)
    trial_dirs = [RUNS_ROOT / src / framework / task_id for src in source_run_ids]
    traces = []
    for td in trial_dirs:
        tp = td / "trace.json"
        if tp.exists():
            try:
                traces.append(json.loads(tp.read_text(encoding="utf-8")))
            except Exception:
                traces.append({})
        else:
            traces.append({})
    return _judge_and_summarize(framework, task_id, base, trial_dirs, traces)


def _judge_and_summarize(framework: str, task_id: str, base: Path,
                         trial_dirs: list[Path], traces: list[dict]) -> dict:
    pick, debug = pick_replicate(trial_dirs)
    pred_path = base / "prediction.csv"
    if pick >= 0:
        src_pred = trial_dirs[pick] / "prediction.csv"
        if src_pred.exists():
            shutil.copyfile(src_pred, pred_path)
        chosen_trace = traces[pick] if pick < len(traces) else {}
    else:
        # No valid candidate — write the canonical empty answer for compatibility
        pred_path.write_text("answer\n\"\"\n", encoding="utf-8")
        chosen_trace = {}

    judge_meta = {
        "picked_index": pick,
        "trial_dirs": [str(d) for d in trial_dirs],
        "debug": debug,
    }
    (base / "judge.json").write_text(
        json.dumps(judge_meta, indent=2, default=str), encoding="utf-8")

    # Aggregate token/elapsed across trials
    tok_total = sum((t.get("tokens") or {}).get("total_tokens") or 0 for t in traces)
    tok_prompt = sum((t.get("tokens") or {}).get("prompt_tokens") or 0 for t in traces)
    tok_completion = sum((t.get("tokens") or {}).get("completion_tokens") or 0 for t in traces)
    llm_calls = sum((t.get("tokens") or {}).get("calls") or 0 for t in traces)
    elapsed = sum(t.get("elapsed_seconds") or 0 for t in traces)
    chosen_trace = {
        **chosen_trace,
        "tokens": {
            "total_tokens": tok_total,
            "prompt_tokens": tok_prompt,
            "completion_tokens": tok_completion,
            "calls": llm_calls,
        },
        "elapsed_seconds": elapsed,
    }

    summary = _summary_row(
        framework, task_id, chosen_trace,
        pred_path, GOLD_ROOT / task_id / "gold.csv",
    )
    summary["judge_picked"] = pick
    summary["judge_reason"] = debug.get("reason")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frameworks", default="A,S")
    parser.add_argument("--tasks", default=None, help="comma-separated task IDs, or omit for all 40")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--literal", default="SEMANTIC", choices=["SEMANTIC", "LITERAL"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default=None,
                        help="OpenRouter model ID, e.g. moonshotai/kimi-k2.5 or qwen/qwen3-max")
    parser.add_argument("--replicates", type=int, default=1,
                        help="N>1 runs each task N times and applies the deterministic judge")
    parser.add_argument("--judge-from", default=None,
                        help="comma-separated existing run_ids; skip execution and judge across them")
    args = parser.parse_args()

    from datetime import datetime, timezone
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    frameworks = args.frameworks.split(",")
    tasks = args.tasks.split(",") if args.tasks else list(CLEAN_40)
    if args.limit:
        tasks = tasks[:args.limit]

    judge_sources = args.judge_from.split(",") if args.judge_from else None
    mode = ("judge-from" if judge_sources else
            "replicates" if args.replicates > 1 else "single")
    print(f"run_id={run_id}, mode={mode}, frameworks={frameworks}, n_tasks={len(tasks)}, "
          f"literal={args.literal}, workers={args.workers}, "
          f"model={args.model or '(default)'}, "
          f"replicates={args.replicates}, judge_from={judge_sources}")

    all_rows: list[dict] = []
    jobs = [(fw, t) for fw in frameworks for t in tasks]

    def submit(ex, fw, t):
        if judge_sources:
            return ex.submit(run_judge_from, fw, t, run_id, judge_sources)
        if args.replicates > 1:
            return ex.submit(run_replicates, fw, t, run_id, args.replicates,
                             args.literal, args.model)
        return ex.submit(run_one, fw, t, run_id, args.literal, args.model)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {submit(ex, fw, t): (fw, t) for fw, t in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            fw, t = futures[fut]
            try:
                row = fut.result()
                all_rows.append(row)
                status = "PASS" if row["match"] else "FAIL"
                pick_info = (f" pick={row.get('judge_picked')}({row.get('judge_reason')})"
                             if "judge_picked" in row else "")
                print(f"[{i}/{len(jobs)}] {fw} {t} {status} score={row.get('score'):.3f} "
                      f"({row['reason'][:50]}) tok={row.get('tokens_total')} "
                      f"calls={row.get('llm_calls')} t={row.get('elapsed')}s{pick_info}")
            except Exception as e:
                print(f"[{i}/{len(jobs)}] {fw} {t} FAIL {e}")

    out_csv = RUNS_ROOT / run_id / "summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    cols = ["framework", "task_id", "match", "score", "recall",
            "n_matched", "n_extra", "n_gold_columns", "n_pred_columns",
            "reason", "elapsed",
            "tokens_total", "tokens_prompt", "tokens_completion", "llm_calls",
            "n_steps", "flags_raised", "n_candidates", "selected_label",
            "guards_violated", "n_flags", "n_plans", "selection_reason",
            "judge_picked", "judge_reason"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    # Totals per framework
    print("\n=== Totals ===")
    for fw in frameworks:
        fw_rows = [r for r in all_rows if r["framework"] == fw]
        matched = sum(1 for r in fw_rows if r["match"])
        mean_score = sum((r.get("score") or 0.0) for r in fw_rows) / len(fw_rows) if fw_rows else 0.0
        tok = sum((r.get("tokens_total") or 0) for r in fw_rows)
        t = sum((r.get("elapsed") or 0) for r in fw_rows)
        print(f"Framework {fw}: {matched}/{len(fw_rows)} matched, "
              f"mean_score={mean_score:.4f}, {tok} tokens, {t:.1f}s total")
    print(f"\nSummary CSV: {out_csv}")
    print(f"Run dir: {RUNS_ROOT / run_id}")


if __name__ == "__main__":
    main()
