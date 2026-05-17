"""Submission entrypoint for the KDD Cup 2026 DataAgent-Bench eval container.

V2 (2026-05-15) — runtime-contract fixes. See `../V2_IMPROVEMENTS.md` §0 for the
diagnosis. v1 had three latent bugs that we believe explain its 0.117 production
score:

  1. Global time budget was checked at dispatch time, but `ThreadPoolExecutor.submit`
     is non-blocking, so all tasks queued in microseconds and the budget check
     never fired. Fixed by a bounded scheduler that dispatches at most one task
     per free worker, re-checking the budget between dispatches.

  2. `ENHANCED_TASK_TIMEOUT_S = 1500` was effectively unused — `runner.py` only
     applies its multiprocessing timeout when `model is None and tools is None`,
     and framework_a always supplies both. Fixed by running each task in a fresh
     subprocess that gets `terminate()`-ed if it exceeds the per-task timeout,
     regardless of how the inner harness is configured.

  3. The empty-floor "no answer" writer ran in a post-loop cleanup that never
     executed when the eval container SIGKILLed the process. Fixed by
     pre-writing the floor for every task at startup (a SIGKILL now leaves a
     scorable `answer\\n\\n` file rather than no file at all), plus a SIGTERM
     handler that re-flushes any missing files during the 30-second grace
     window before SIGKILL.

V2 also writes `/logs/startup_probe.json` documenting the first LLM round-trip
(model name, base URL, returned `content`, reasoning-token usage, elapsed time)
— a free diagnostic surface for the next post-mortem, in case the score doesn't
move.

Contract with the eval harness (per `COMPETITION_RULES.md`):

  Reads:
    /input/task_<id>/{task.json, context/...}     — task data (mounted read-only)
    env: MODEL_API_URL, MODEL_API_KEY, MODEL_NAME — model service (injected)

  Writes:
    /output/task_<id>/prediction.csv               — answer CSV per task
    /logs/summary.json                             — per-task status + timing
    /logs/startup_probe.json                       — one-shot LLM probe (v2)
    /logs/<task_id>.trace.json                     — full agent trace per task

Tunables (env vars, all optional):
  SUBMISSION_WORKERS              parallel tasks (default 4)
  SUBMISSION_TIME_BUDGET_S        global wall-clock budget; new tasks are not
                                  dispatched once exceeded (default 7200 = 2 h,
                                  matching the A-board cap)
  SUBMISSION_PER_TASK_TIMEOUT_S   hard timeout per task in seconds; subprocess
                                  is terminated if it runs longer (default
                                  ENHANCED_TASK_TIMEOUT_S = 1500)
  SUBMISSION_INPUT_DIR            override /input (for local testing)
  SUBMISSION_OUTPUT_DIR           override /output (for local testing)
  SUBMISSION_LOGS_DIR             override /logs (for local testing)
  SUBMISSION_SKIP_PROBE           set to "1" to skip the startup LLM probe
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import signal
import sys
import time
import traceback
from concurrent.futures import (
    FIRST_COMPLETED,
    ThreadPoolExecutor,
    wait as futures_wait,
)
from pathlib import Path

# Make `experiments.*` importable when this script is run as a module from /app/code.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Pulled in for ENHANCED_TASK_TIMEOUT_S only; framework_a is re-imported inside the
# subprocess in `_subprocess_entry`. Importing here also surfaces any framework_a
# import errors before we start dispatching tasks (fail-fast).
from experiments.framework_a.agent import ENHANCED_TASK_TIMEOUT_S  # noqa: E402
from experiments.framework_a.agent import run_framework_a  # noqa: F401, E402
from experiments.shared.llm import LLM  # noqa: E402


DEFAULT_INPUT_DIR = Path("/input")
DEFAULT_OUTPUT_DIR = Path("/output")
DEFAULT_LOGS_DIR = Path("/logs")
# v4: bumped from 4 → 8 (eval container has --cpus=16, vLLM endpoint can
# handle 6-8 concurrent requests well, and parallel halves wall on the
# easy-task phase before any doc-heavy task starts).
DEFAULT_WORKERS = 8
DEFAULT_TIME_BUDGET_S = 7200  # 2 hours; A-board cap
# v4: per-task cap lowered from v3's 1500s → 900s. Combined with doc_kb-asc
# dispatch, this prevents any one doc-heavy task from eating ≥25 min while
# the easy tasks have already banked their wins. Still high enough that
# legitimate computational tasks finish.
DEFAULT_PER_TASK_TIMEOUT_S = 900


def _resolve_dir(env_var: str, default: Path) -> Path:
    override = os.environ.get(env_var)
    return Path(override) if override else default


_DISPATCH_SKIP_MD = frozenset(
    {"knowledge.md", "source_guidance.md", "data_study.md", "knowledge_addendum.md"}
)


def _doc_kb_sort_key(task_dir: Path) -> tuple[float, int]:
    """v4 dispatch order: primary key = sum of markdown doc bytes in
    context/doc/*.md and context/*.md (excluding schema/run-local files).
    Secondary key = total context bytes (deterministic tie-break).

    Rationale: doc_kb is the only positive correlate (+0.31) with task wall
    time on the v8 local bench — all 5 known timeouts had doc_kb >= 36 KB,
    while CSV/DB sizes had slight negative correlation. Sorting easy
    (SQL-only / doc-light) tasks first ensures their wins are banked early
    before any potential SIGKILL at the harness's 2h cap.
    """
    skip = _DISPATCH_SKIP_MD
    doc_bytes = 0
    for sub in ("doc", ""):
        d = task_dir / "context" / sub if sub else task_dir / "context"
        if d.is_dir():
            for p in d.glob("*.md"):
                if p.name in skip:
                    continue
                try:
                    doc_bytes += p.stat().st_size
                except OSError:
                    pass
    total_ctx_bytes = 0
    ctx = task_dir / "context"
    if ctx.is_dir():
        for p in ctx.rglob("*"):
            if p.is_file():
                try:
                    total_ctx_bytes += p.stat().st_size
                except OSError:
                    pass
    return (doc_bytes, total_ctx_bytes)


def _list_tasks(input_dir: Path) -> list[Path]:
    if not input_dir.exists():
        raise RuntimeError(f"Input directory does not exist: {input_dir}")
    tasks: list[Path] = []
    for child in sorted(input_dir.iterdir()):
        if not child.is_dir():
            continue
        if not (child / "task.json").exists():
            continue
        if not child.name.startswith("task_"):
            continue
        tasks.append(child)
    # v4: sort by doc_kb-asc so easy/SQL-only tasks dispatch first.
    tasks.sort(key=_doc_kb_sort_key)
    return tasks


def _write_empty_prediction(pred_path: Path) -> None:
    """Write a placeholder prediction so the scorer reports 'value set differs'
    rather than 'prediction missing'. Mirrors the floor inside framework_a.
    """
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_path.write_text("answer\n\n", encoding="utf-8")


def _pre_write_empty_floors(output_dir: Path, tasks: list[Path]) -> None:
    """Idempotent: ensure /output/task_<id>/prediction.csv exists for every input task
    before we start running anything. The rules say a missing file scores 0, so this
    guarantees we comply with item 5 even if the container is SIGKILLed before any
    real prediction is written. Tasks that complete will overwrite this with the
    real answer."""
    for task_dir in tasks:
        pred = output_dir / task_dir.name / "prediction.csv"
        if not pred.exists():
            _write_empty_prediction(pred)


def _install_sigterm_handler(output_dir: Path, tasks: list[Path]) -> None:
    """During the 30-second SIGTERM grace window before SIGKILL, re-flush empty floors
    for any task that hasn't produced a real prediction yet. Idempotent and safe to
    call multiple times."""

    def _on_signal(signum, frame):  # noqa: ANN001
        print(
            f"[submit] received signal {signum}; flushing empty floors before exit",
            flush=True,
        )
        for task_dir in tasks:
            pred = output_dir / task_dir.name / "prediction.csv"
            try:
                if not pred.exists() or pred.stat().st_size == 0:
                    _write_empty_prediction(pred)
            except Exception as exc:  # noqa: BLE001
                print(f"[submit] floor flush failed for {task_dir.name}: {exc}", flush=True)
        sys.exit(0)

    try:
        signal.signal(signal.SIGTERM, _on_signal)
    except Exception as exc:  # noqa: BLE001
        # Windows main-thread signal install is fine; worker-thread or restricted
        # environments may reject. We've still got the pre-write safety net.
        print(f"[submit] note: could not install SIGTERM handler: {exc}", flush=True)


def _startup_probe(logs_dir: Path) -> None:
    """Single LLM round-trip at boot. Writes /logs/startup_probe.json with the
    response shape (content, reasoning-token usage, finish_reason, elapsed). This
    is a free diagnostic that tells the next reviewer whether the eval-injected
    endpoint returns visible content or burns all tokens on reasoning — which
    would explain a low score without us needing another submission slot.
    """
    if os.environ.get("SUBMISSION_SKIP_PROBE") == "1":
        return
    probe: dict = {
        "model_api_url": os.environ.get("MODEL_API_URL", ""),
        "model_name_env": os.environ.get("MODEL_NAME", ""),
    }
    try:
        llm = LLM()
        probe["model_name_resolved"] = llm.model
        t0 = time.time()
        r = llm._client.chat.completions.create(
            model=llm.model,
            messages=[{"role": "user", "content": "Respond with exactly: ok"}],
            max_tokens=4000,
            temperature=0,
        )
        elapsed = time.time() - t0
        msg = r.choices[0].message
        usage = r.usage
        details = getattr(usage, "completion_tokens_details", None) if usage else None
        probe.update({
            "elapsed_s": round(elapsed, 2),
            "content": msg.content,
            "content_is_none": msg.content is None,
            "content_len": len(msg.content) if msg.content else 0,
            "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
            "completion_tokens": getattr(usage, "completion_tokens", None) if usage else None,
            "prompt_tokens": getattr(usage, "prompt_tokens", None) if usage else None,
            "finish_reason": r.choices[0].finish_reason,
        })
    except Exception as exc:  # noqa: BLE001
        probe.update({
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[:2000],
        })
    try:
        logs_dir.mkdir(parents=True, exist_ok=True)
        (logs_dir / "startup_probe.json").write_text(
            json.dumps(probe, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[submit] could not write startup_probe.json: {exc}", flush=True)
    # One-line summary to stdout so it shows up in the run log too.
    print(f"[submit] startup_probe: {json.dumps(probe, default=str)[:500]}", flush=True)


def _subprocess_entry(
    conn: "mp.connection.Connection",
    task_dir_str: str,
    output_dir_str: str,
    logs_dir_str: str,
) -> None:
    """Subprocess body: import framework_a fresh, run one task, send the per-task
    status dict back through the pipe. Always ensures prediction.csv exists before
    exiting (so the parent's "is file missing?" check is informative)."""
    # Re-prepare sys.path inside the child interpreter, then import framework_a.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from experiments.framework_a.agent import run_framework_a as _run_framework_a
    from experiments.shared.llm import LLM as _LLM

    task_dir = Path(task_dir_str)
    output_dir = Path(output_dir_str)
    logs_dir = Path(logs_dir_str)
    task_id = task_dir.name
    out_dir = output_dir / task_id
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "prediction.csv"
    trace_path = out_dir / "trace.json"
    log_trace_path = logs_dir / f"{task_id}.trace.json"

    t0 = time.time()
    status: dict = {
        "task_id": task_id,
        "status": "pending",
        "elapsed_seconds": None,
        "error": None,
    }
    try:
        # Each task gets a fresh LLM so its TokenCounter is independent.
        llm = _LLM()
        _run_framework_a(task_dir, out_dir, llm)
        status["status"] = "ok" if pred_path.exists() else "no_prediction"
    except Exception as exc:  # noqa: BLE001
        status["status"] = "error"
        status["error"] = f"{type(exc).__name__}: {exc}"[:500]
        try:
            (logs_dir / f"{task_id}.error.log").write_text(
                traceback.format_exc(), encoding="utf-8"
            )
        except Exception:
            pass

    # Relocate trace.json to /logs/ to keep /output minimal (rules item 5).
    if trace_path.exists():
        try:
            shutil.move(str(trace_path), str(log_trace_path))
        except Exception:
            pass

    # Always ensure the floor exists; the parent re-checks too but writing here
    # avoids a race where the parent times us out between writes.
    if not pred_path.exists():
        try:
            _write_empty_prediction(pred_path)
        except Exception:
            pass

    status["elapsed_seconds"] = round(time.time() - t0, 2)
    try:
        conn.send(status)
    except Exception:
        pass
    finally_close = getattr(conn, "close", None)
    if finally_close is not None:
        try:
            finally_close()
        except Exception:
            pass


def _run_one(
    task_dir: Path,
    output_dir: Path,
    logs_dir: Path,
    per_task_timeout_s: float,
) -> dict:
    """Run one task in a subprocess. Kill it if it exceeds `per_task_timeout_s`.
    Always returns a status dict, and always ensures
    `/output/task_<id>/prediction.csv` exists (at minimum as the empty floor).

    This is the v2 replacement for the old in-thread invocation that bypassed the
    `ENHANCED_TASK_TIMEOUT_S` cap.
    """
    task_id = task_dir.name
    pred_path = output_dir / task_id / "prediction.csv"

    parent_conn, child_conn = mp.Pipe(duplex=False)
    proc = mp.Process(
        target=_subprocess_entry,
        args=(child_conn, str(task_dir), str(output_dir), str(logs_dir)),
        daemon=False,
    )
    t0 = time.time()
    proc.start()
    # Close our copy of the writer; the child holds its own.
    try:
        child_conn.close()
    except Exception:
        pass

    proc.join(per_task_timeout_s)

    status: dict
    if proc.is_alive():
        # Hard timeout — terminate, then escalate to kill if it doesn't die.
        proc.terminate()
        proc.join(timeout=2.0)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=2.0)
        status = {
            "task_id": task_id,
            "status": "timeout",
            "elapsed_seconds": round(time.time() - t0, 2),
            "error": f"per-task timeout {per_task_timeout_s}s exceeded; subprocess terminated",
        }
    else:
        # Child exited on its own; try to read the status it sent.
        try:
            if parent_conn.poll(timeout=2.0):
                status = parent_conn.recv()
            else:
                status = {
                    "task_id": task_id,
                    "status": "subprocess_no_result",
                    "elapsed_seconds": round(time.time() - t0, 2),
                    "error": (
                        f"subprocess exited (code {proc.exitcode}) without sending a status"
                    ),
                }
        except EOFError:
            status = {
                "task_id": task_id,
                "status": "subprocess_eof",
                "elapsed_seconds": round(time.time() - t0, 2),
                "error": "pipe closed before status arrived",
            }

    try:
        parent_conn.close()
    except Exception:
        pass

    # Belt + suspenders: the floor MUST exist when this function returns.
    if not pred_path.exists():
        try:
            _write_empty_prediction(pred_path)
        except Exception as exc:  # noqa: BLE001
            print(f"[submit] floor write failed for {task_id}: {exc}", flush=True)

    return status


def main() -> int:
    input_dir = _resolve_dir("SUBMISSION_INPUT_DIR", DEFAULT_INPUT_DIR)
    output_dir = _resolve_dir("SUBMISSION_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)
    logs_dir = _resolve_dir("SUBMISSION_LOGS_DIR", DEFAULT_LOGS_DIR)
    workers = int(os.environ.get("SUBMISSION_WORKERS") or DEFAULT_WORKERS)
    time_budget = float(os.environ.get("SUBMISSION_TIME_BUDGET_S") or DEFAULT_TIME_BUDGET_S)
    # v4: per-task default is now 900s (was 1500s in v3). Override via
    # SUBMISSION_PER_TASK_TIMEOUT_S env var if needed.
    per_task_timeout = float(
        os.environ.get("SUBMISSION_PER_TASK_TIMEOUT_S") or DEFAULT_PER_TASK_TIMEOUT_S
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    tasks = _list_tasks(input_dir)
    print(
        f"[submit] input={input_dir} output={output_dir} logs={logs_dir} "
        f"workers={workers} time_budget={time_budget}s "
        f"per_task_timeout={per_task_timeout}s tasks={len(tasks)}",
        flush=True,
    )
    print(
        f"[submit] model_url={os.environ.get('MODEL_API_URL', '(unset)')} "
        f"model_name={os.environ.get('MODEL_NAME', '(unset)')}",
        flush=True,
    )

    # v2 §3: pre-write the empty floor for every task before we touch the LLM,
    # so a SIGKILL at any point still leaves a valid prediction.csv on disk.
    _pre_write_empty_floors(output_dir, tasks)
    print(f"[submit] pre-wrote empty floors for {len(tasks)} tasks", flush=True)

    # Fail loudly if no key is configured — the framework will OOM-loop otherwise.
    # Keep this after the floor pre-write so a misconfigured harness still leaves
    # scorable prediction.csv files on disk for every task.
    if not (os.environ.get("MODEL_API_KEY") or os.environ.get("OPENROUTER_API_KEY")):
        print("[submit] FATAL: neither MODEL_API_KEY nor OPENROUTER_API_KEY set", flush=True)
        return 2

    # v2 §3 (cont'd): catch SIGTERM and flush any missing floors during the
    # 30-second SIGTERM-grace window before SIGKILL.
    _install_sigterm_handler(output_dir, tasks)

    # v2 §4: free diagnostic — single LLM round-trip, response shape logged.
    _startup_probe(logs_dir)

    # v2 §1: bounded dispatch. Submit one task per free worker, re-check the
    # global wall-clock budget between dispatches. v1 queued everything in
    # microseconds, so the budget check was never reachable in practice.
    t_start = time.time()
    pending: list[Path] = list(tasks)
    in_flight: dict = {}  # Future -> task_id
    results: list[dict] = []
    skipped: list[str] = []

    def _dispatch_until_full(pool: ThreadPoolExecutor) -> None:
        while pending and len(in_flight) < workers:
            elapsed = time.time() - t_start
            if elapsed >= time_budget:
                while pending:
                    skipped.append(pending.pop(0).name)
                return
            task_dir = pending.pop(0)
            fut = pool.submit(_run_one, task_dir, output_dir, logs_dir, per_task_timeout)
            in_flight[fut] = task_dir.name

    with ThreadPoolExecutor(max_workers=workers) as pool:
        _dispatch_until_full(pool)
        while in_flight:
            done, _pending_futs = futures_wait(
                list(in_flight.keys()), return_when=FIRST_COMPLETED
            )
            for fut in done:
                task_id = in_flight.pop(fut)
                try:
                    status = fut.result()
                except Exception as exc:  # noqa: BLE001
                    status = {
                        "task_id": task_id,
                        "status": "future_error",
                        "elapsed_seconds": None,
                        "error": f"{type(exc).__name__}: {exc}"[:500],
                    }
                results.append(status)
                elapsed_total = time.time() - t_start
                print(
                    f"[submit] [{len(results)}/{len(tasks)}] {task_id} "
                    f"status={status['status']} t={status.get('elapsed_seconds')}s "
                    f"(global {elapsed_total:.0f}s/{time_budget:.0f}s)",
                    flush=True,
                )
            _dispatch_until_full(pool)

    # Final sweep — _run_one already ensures the floor, but tasks that were
    # skipped over budget never ran, so handle them here too.
    for task_dir in tasks:
        pred_path = output_dir / task_dir.name / "prediction.csv"
        if not pred_path.exists():
            _write_empty_prediction(pred_path)

    summary = {
        "submission_version": "v2",
        "started_at": t_start,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "tasks_total": len(tasks),
        "tasks_run": len(results),
        "tasks_skipped_over_budget": skipped,
        "workers": workers,
        "time_budget_seconds": time_budget,
        "per_task_timeout_seconds": per_task_timeout,
        "results": results,
    }
    (logs_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"[submit] done. {len(results)} run, {len(skipped)} skipped over budget. "
        f"summary -> {logs_dir / 'summary.json'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    # multiprocessing on Windows uses 'spawn', which re-imports __main__. The
    # if-name-main guard prevents recursive subprocess creation. Linux containers
    # use 'fork' so this guard is a no-op there, but it's required on Windows
    # for local testing.
    sys.exit(main())
