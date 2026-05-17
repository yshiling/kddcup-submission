# Review of `submission_20260517_v4`

Prepared: 2026-05-17

## Bottom line

`v4` looks like the right response to the only hard production evidence we have so far: `v2` was interrupted at the 2-hour cap and scored `0.2596`, so runtime economy is a first-order concern.

I would currently treat `v4` as the safer production candidate than `v3` if we need to choose before `v3` results arrive. The reason is not that `v4` is clearly smarter on per-task quality; it is that `v4` is much more explicitly optimized to finish enough tasks before SIGKILL.

## Version read

- `v1`: quality-oriented bundle with a broken runtime contract in practice.
- `v2`: runtime-contract fixes; production still interrupted at the 2-hour cap.
- `v3`: cumulative quality and recovery patches on top of `v2`.
- `v4`: `v3` plus runtime-economy changes designed to reduce wall time and bank easy wins earlier.

The key `v4` changes are real and substantive:

- Default workers increased from `4` to `8`.
- Per-task timeout reduced from `1500s` to `900s`.
- Task dispatch order changed to doc-size ascending.
- Full-doc preflight replaced by cheap preflight by default.
- Doc extraction disabled by default.
- `read_doc` changed to chunked retrieval for large docs.
- Loop guard added for repeated identical tool calls.

These changes directly target the production failure mode seen in `v2`.

## Is `v4` better than `v3`?

Probably yes for production, but not yet proven for pure quality.

My current view:

- If the evaluation endpoint is slow or unstable, `v4` is likely better than `v3`.
- If `v3` already fits comfortably inside the 2-hour envelope on the real endpoint, `v3` may still score higher because it spends more budget per hard task.

So the right framing is:

- `v4` is likely better under a wall-clock-constrained production regime.
- `v3` may still be better on unconstrained or faster infrastructure.

Until the `v3` result arrives, this remains a runtime-vs-quality trade, not a settled win.

## Main strengths of `v4`

- It addresses the exact failure mode observed in production: incomplete progress before container termination.
- The doc-size-based dispatch strategy is a good heuristic for banking easier tasks earlier.
- Chunked doc retrieval is directionally correct for large markdown-heavy tasks.
- Cheap preflight reduces front-loaded LLM cost.
- The loop guard is a reasonable attempt to stop answer-avoidance thrashing.

## Main risks in `v4`

- `8` workers may be too aggressive if the eval vLLM endpoint degrades under concurrency.
- The `900s` cap may cut off recoverable hard tasks that `v3` would eventually solve.
- Disabling doc extraction by default may hurt a subset of doc-bridge tasks.
- Cheap preflight may lose useful context on tasks where the original long preflight was actually doing real work.
- The shipped preflight script does not meaningfully validate most of these `v4`-specific tradeoffs.

## Preflights I would add before trusting `v4`

1. Add a no-LLM preflight that prints the final task dispatch order and each task's `doc_kb` bucket.
2. Add a synthetic timeout test that proves pre-written empty floors, SIGTERM handling, and subprocess timeout behavior work as expected.
3. Add direct tests for chunked `read_doc` on large markdown files, including weak-keyword-overlap cases.
4. Add a regression test for the loop guard so it fires once for repeated identical actions and does not spam the trace.
5. Run a fixed stratified smoke suite covering:
   - easy SQL-only tasks
   - medium join tasks
   - hard doc-heavy tasks
   - at least one historically timeout-prone task
6. Compare `SUBMISSION_WORKERS=4`, `6`, and `8` on the same subset instead of assuming `8` is optimal.
7. Record per-task elapsed time and timeout reason in a compact benchmark summary so we can see whether wall is being spent in preflight, retrieval, or long-tail reasoning.

## Suggested next experiments

The highest-value next step is not another broad patch set. It is a controlled comparison:

1. Run `v3` and `v4` on the same 12-15 task stratified panel.
2. Run `v4` again with `6` workers.
3. Compare:
   - tasks completed
   - mean score
   - timeout count
   - distribution of elapsed time

My prior is that the `v4` architecture is directionally right, but the `8`-worker default is the shakiest part of the package.

## Recommendation

If a submission decision must be made before `v3` production results arrive, I would lean toward shipping `v4`.

If `v3` comes back with a clearly better production score while still finishing enough tasks, then `v3` should remain the quality reference and `v4` should be treated as the speed-oriented branch.

Right now, `v4` is the better hedge against the production constraint we have actually observed.
