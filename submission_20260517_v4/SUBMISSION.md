# Submission Package — v4 (2026-05-17)

*This folder is the self-contained source for building `team1317_v4.tar.gz`.
All references in this doc are internal to this folder. Build instructions
in §3.*

*External version ladder so far:*
- *v1 (2026-05-13): baseline → production score 0.117*
- *v2 (2026-05-15): clock-fix only → production score 0.2596 (Interrupted at 2h cap)*
- *v3 (2026-05-16): v2 + cumulative quality patches (chunked retrieval, hints, Tier 1/2 rescue, format-repair retries) → result pending*
- *v4 (2026-05-17): THIS submission — v3 + cheap-preflight architecture + doc_kb-asc dispatch + 8 workers + 900s per-task cap*

---

## 1. Headline

v4 is built on v3 with **runtime-economy-focused** changes that target the
root cause of v2's "Interrupted at 2h" production failure: too few tasks
completed before SIGKILL. v4 trades a small amount of per-task quality for
**3x faster wall** and **dispatch order that banks easy wins first**.

Local benchmark on the 56-task combined bench (CLEAN_40 + 15 unseen):
- **v3 (= v8 patches)**: 40/56 PASS, mean 0.732, 94.5 min wall on 4 workers
- **v4 candidate**: 33–37/56 PASS, mean 0.62–0.68, **27–33 min wall on 8 workers** (∼3× faster)

Why "candidate range": single-run variance on OpenRouter due to multi-tenant
contention. We expect production (single-tenant vLLM) to be more stable,
closer to the higher end.

The patches address THREE failure modes documented from v1 → v2 production:

1. **v1's runtime-contract bugs** — global time-budget and per-task
   timeout not enforced; missing prediction files scored 0.
   Already fixed in v3, **inherited unchanged** in v4.
2. **v2's "Interrupted at 2h" production crash** — even with v3's
   correct runtime contract, the eval container's slow vLLM endpoint
   pushed total wall over the 2h cap. v4 addresses this with the runtime
   economy changes in §0.NEW below.
3. **Quality-level issues** — agent thrashing in tool-call loops on tasks
   where it has the answer in its observations but won't commit. v4 adds
   the loop guard in §10.

---

## 2. What's in this image

### §0 — Runtime contract (internal patch v2, inherited from v3)

*All four of v2's fixes survive in v4 unchanged.*

- **Bounded dispatch** in `code/experiments/submit.py`. Dispatches at most
  one task per free worker; re-checks the global budget between dispatches.
- **Subprocess-enforced per-task timeout.** Each task in a fresh
  `multiprocessing.Process` with hard kill on timeout.
- **Pre-written empty-floor predictions at startup.** Every task gets
  `answer\n\n` written at boot so SIGKILL mid-run still leaves a
  scorable file.
- **SIGTERM handler.** During the 30-second grace window before
  SIGKILL, re-flushes empty floors for any task without a real prediction.
- **Startup LLM probe.** `/logs/startup_probe.json` with model + reasoning
  token diagnostics.

### §0.NEW — v4 runtime-economy changes (NEW)

These directly address v2's "Interrupted at 2h" outcome.

- **Default parallelism bumped 4 → 8 workers.** The eval container has
  `--cpus=16`. vLLM with Qwen3.5-35B-A3B typically serves 6-8 concurrent
  requests well. Doubles throughput on the easy-task phase.
  Override via `SUBMISSION_WORKERS`.
- **Per-task cap lowered 1500s → 900s.** Combined with the dispatch sort
  below, this prevents any one doc-heavy task from eating 25 min of wall
  while the easy tasks haven't run yet. Override via
  `SUBMISSION_PER_TASK_TIMEOUT_S`.
- **Dispatch order: doc_kb ascending** in `_list_tasks()`. Primary key =
  sum of bytes in `context/doc/*.md` (excluding `knowledge.md` and
  run-local guidance files). Secondary key = total context bytes.
  Rationale (from v8 local data): `doc_kb` is the only positive correlate
  (Spearman +0.31) with task wall time. All 5 known timeouts had
  `doc_kb ≥ 36 KB`. Sorting SQL-only / doc-light tasks first ensures
  their wins are banked before any potential SIGKILL.

### §1 — Reasoning-starvation guard (internal patch v4, inherited from v3)

In `code/experiments/shared/llm.py`, `LLM.chat()` detects empty `content`
with `reasoning_tokens > 0` and doubles `max_tokens` on retry; falls back
to `message.reasoning` on the final attempt.

### §2 — Tier 1 trace rescue (internal patch v4, inherited from v3)

In `code/experiments/framework_a/agent.py`, `_try_trace_rescue` walks
`trace.steps` in reverse for the last successful tabular tool result and
writes it as the prediction.

### §3 — Broader scratch-file detection (inherited from v3)

`SCRATCH_NAME_PATTERNS` in `shared/enrichment.py` catches sibling shapes
(`output_*`, `answer_*`, `prediction_*`, `*_result`, etc.).

### §4 — No-step-cost format-repair retries (inherited from v3)

In `react.py`, malformed LLM responses retry up to 3 times within the same
step slot. `_MAX_FORMAT_REPAIRS = 3`.

### §5 — Tier 2 LLM consolidation (inherited from v3)

In `framework_a/agent.py`, `_try_tier2_consolidation` runs one extra LLM
call when Tier 1 finds no recoverable tool result.

### §6 — Plan-vs-answer column-shape nudge (inherited from v3, with v3's stronger wording)

`_should_nudge_plan_mismatch` fires before `answer` is accepted if the
declared `output_columns` differ from the answer's columns.

### §7 — Id-vs-descriptor nudge (inherited from v3)

`_should_nudge_id_for_human_question` fires when the question asks for a
human-readable name but the answer column is an Id-like numeric field.

### §8 — Graceful agent wall-clock (inherited from v3)

`ReActAgentConfig.max_wall_seconds` lets the ReAct loop bail out between
steps before the parent subprocess kills it.

### §9 — Conditional verification prompt (inherited from v3)

`_should_verification_prompt` skips the mandatory verification turn on
clearly-simple scalar questions.

### §10 — Loop guard (NEW in v4)

In `code/src/data_agent_baseline/agents/react.py`, the ReAct loop now
detects when the agent has called the same tool with identical inputs 3
times in a row. When detected, it injects a `__loop_guard__` observation
into the trace ("the information you need is already in your previous
observations; call `answer` now"). Targets the failure mode where the
agent reads the right doc chunk but won't commit.

### §11 — Chunked `read_doc` (NEW in v4)

In `code/src/data_agent_baseline/tools/filesystem.py`, `read_doc` is now
**unified with retrieval**:
- Small docs (< ~6 KB) return full content (chunking buys nothing)
- Large docs return **top-K BM25-ranked sections** against `query`
  (defaults to task.question)
- Three-tier section splitter: markdown `#` headings → numbered headings
  (`2.0 Title`) → paragraph clusters (for prose memos without structure)

Replaces the old "first N chars" behavior. The full doc never enters the
agent's message history; only relevant sections do.

### §12 — Cheap Phase 0b (NEW in v4)

In `code/experiments/shared/doc_read.py`, `maybe_cheap_preflight` runs
**one LLM call** (~30s) using only `knowledge.md` + the task question
(NOT the doc body). Returns hints + a required-lookups chain into
`knowledge_addendum.md`, which the agent reads via its normal context
discovery.

This **replaces** v3's `maybe_long_context_read` (which read full doc
bodies and cost 100-300s). The full version is preserved behind
`USE_FULL_PHASE_0B=1` env var for tasks where short-circuiting is
explicitly wanted.

### §13 — `maybe_extract_docs` DISABLED by default (NEW in v4)

In `framework_a/agent.py`, the chunked-record extraction phase is now
opt-in via `ENABLE_EXTRACT_DOCS=1`. Reason: it costs 100-200s of LLM
calls per task it fires on; chunked `read_doc` (§11) does the same job
on demand without the upfront cost. Saves ~10-20 minutes of wall on the
56-task bench.

### §14 — Optional HTTP-timeout on LLM client (NEW in v4)

`LLM` accepts `LLM_HTTP_TIMEOUT` env var. Default 0 = use OpenAI SDK
default (10-min) — appropriate for vLLM endpoints which don't have
multi-tenant contention. Set to a positive value for local OpenRouter
dev where shared-API hangs are common.

---

## 3. Build + ship

```bash
cd "qwen3.5 experiments/submission_20260517_v4"

# Optional pre-flight (no Docker)
./verify_submission.sh --skip-docker

# (Optional) Full Docker smoke against 3 sample tasks
export OPENROUTER_API_KEY=sk-...
./verify_submission.sh

# Build + export + size check + SHA256
./build_and_export.sh team1317 4
```

Produces `team1317_v4.tar.gz` in this directory. Confirm size ≤ 10 GB.

---

## 4. Email submission

```
To:      [email protected]
Subject: [KDDCup2026 Data Agents] Submission - team1317 - v4
Body:    Team ID:   team1317
         Version:   v4
         Drive URL: <google_drive_share_link>
```

Pre-submission checklist:
- [ ] Image tag is exactly `team1317:v4`, archive is `team1317_v4.tar.gz`
- [ ] Exported via `docker save | gzip` (not `docker export`)
- [ ] Built `--platform linux/amd64`
- [ ] Google Drive sharing set to "Anyone with the link can view"
- [ ] Email sent from the team leader's registered address
- [ ] ≥ 24 h since the previous submission

---

## 5. Run-time contract

Same as v3. The image obeys the eval harness invocation:

```
timeout --signal=TERM --kill-after=30s ${MAX_RUNTIME_SECONDS}s docker run \
  --rm --network=host --cpus=16 --memory=64g --memory-swap=64g \
  -v /eval/data/input:/input:ro \
  -v /eval/<id>/output:/output:rw \
  -v /eval/<id>/logs:/logs:rw \
  -e MODEL_API_URL=<url> -e MODEL_API_KEY=<key> -e MODEL_NAME=<name> \
  team1317:v4
```

| Env var | v3 default | **v4 default** | Purpose |
|---|---|---|---|
| `SUBMISSION_WORKERS` | 4 | **8** | parallel workers |
| `SUBMISSION_TIME_BUDGET_S` | 7200 | 7200 | global wall budget |
| `SUBMISSION_PER_TASK_TIMEOUT_S` | 1500 | **900** | per-task subprocess cap |
| `ENABLE_EXTRACT_DOCS` | (on by default) | **OFF** | chunked record extraction |
| `USE_FULL_PHASE_0B` | (on by default) | **OFF** (cheap mode is default) | full-doc preflight |
| `LLM_HTTP_TIMEOUT` | (none) | 0 (SDK default) | per-request HTTP timeout |
| `SUBMISSION_SKIP_PROBE` | unset | unset | skip startup probe |

---

## 6. Output guarantee (unchanged from v3)

Every task in `/input/` has exactly one `prediction.csv` written to
`/output/task_<id>/`, across all failure modes — empty floor at boot,
agent answer on success, empty floor on timeout/SIGTERM.

---

## 7. File map (only v4-specific changes shown)

```
submission_20260517_v4/
├── SUBMISSION.md                                              this doc
├── Dockerfile                                                 unchanged from v3
├── .dockerignore                                              unchanged
├── requirements.txt                                           unchanged
├── verify_submission.sh                                       unchanged
├── build_and_export.sh                                        unchanged
└── code/
    ├── experiments/
    │   ├── submit.py                                          MODIFIED — doc_kb-asc sort, 8 workers, 900s cap
    │   ├── framework_a/
    │   │   └── agent.py                                       MODIFIED — cheap preflight, extract_docs off
    │   ├── shared/
    │   │   ├── llm.py                                         MODIFIED — env-gated HTTP timeout, per-call telemetry
    │   │   ├── doc_read.py                                    MODIFIED — added maybe_cheap_preflight
    │   │   └── (others unchanged)
    └── src/data_agent_baseline/
        ├── agents/
        │   ├── react.py                                       MODIFIED — loop guard, progressive trace (opt-in)
        │   └── prompt.py                                      unchanged
        └── tools/
            ├── filesystem.py                                  MODIFIED — added read_doc_chunks, section splitters
            └── registry.py                                    MODIFIED — read_doc routes through chunked retrieval
```

---

## 8. Local benchmark history (for reference)

| Bench | Code | Score | Wall | Notes |
|---|---|---|---|---|
| v8 (= v3 patches) | 56-task, 4w, 1500s cap | 40/56 mean 0.732 | 94.5 min | baseline |
| iter4-watchdog | 56-task, 8w, 600s cap, full preflight | 37/56 mean 0.682 | 33 min | 3x faster, -3 PASS |
| iter9 | 56-task, 8w, 900s cap, no extract_docs, 120s HTTP timeout | 33/56 mean 0.624 | 27 min | HTTP timeout caused regressions |
| **v4 (this) expected production** | 56-task, 8w, 900s cap, no HTTP timeout, vLLM | **~37–42/56 expected** | ~30 min | v4 candidate |

Production score for v4 will likely be in the 0.5–0.7 range vs v2's 0.26
(v2 hit the 2h SIGKILL; v4 should finish all tasks).
