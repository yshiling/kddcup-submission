#!/usr/bin/env bash
# verify_submission.sh — local smoke test for the KDD Cup 2026 submission bundle.
#
# Two phases:
#   1. Pre-flight   — Python imports + JSON gating unit tests + wiring check.
#                     No Docker, no API calls. Runs in seconds.
#   2. Docker smoke — builds the image, runs it against 3 sample tasks,
#                     verifies prediction.csv + summary.json exist and the
#                     output layout matches the competition rules.
#
# Usage:
#   ./verify_submission.sh                 # pre-flight + Docker
#   ./verify_submission.sh --skip-docker   # pre-flight only (fast)
#
# Requirements for the Docker phase:
#   - docker on PATH
#   - OPENROUTER_API_KEY env var (the smoke test uses OpenRouter as the dev
#     stand-in for MODEL_API_URL/MODEL_API_KEY)
#   - code/data/public/input/task_<id>/ present (see README § Data layout)
#
# Exit codes:
#   0 — all checks passed
#   1 — one or more checks failed
#   2 — environment problem (missing docker, missing key, no dataset)

set -uo pipefail

# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
if [[ -t 1 ]]; then
  RED=$'\e[31m'; GREEN=$'\e[32m'; YELLOW=$'\e[33m'; RESET=$'\e[0m'
else
  RED=''; GREEN=''; YELLOW=''; RESET=''
fi

TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0
FAIL_MESSAGES=()

pass() {
  printf '  %s✓%s %s\n' "$GREEN" "$RESET" "$1"
  TESTS_RUN=$((TESTS_RUN + 1))
  TESTS_PASSED=$((TESTS_PASSED + 1))
}
fail() {
  printf '  %s✗%s %s\n' "$RED" "$RESET" "$1"
  TESTS_RUN=$((TESTS_RUN + 1))
  TESTS_FAILED=$((TESTS_FAILED + 1))
  FAIL_MESSAGES+=("$1")
}
section() { printf '\n%s== %s ==%s\n' "$YELLOW" "$1" "$RESET"; }
info() { printf '  %s\n' "$1"; }

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
SKIP_DOCKER=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-docker) SKIP_DOCKER=1; shift ;;
    -h|--help)
      sed -n '2,30p' "$0"
      exit 0
      ;;
    *) printf 'Unknown argument: %s\n' "$1"; exit 2 ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="${SCRIPT_DIR}/code"
TAG="${VERIFY_TAG:-dataagent-submission-verify:latest}"

# ---------------------------------------------------------------------------
# Phase 1: Pre-flight (no Docker)
# ---------------------------------------------------------------------------
section "Pre-flight (Python)"

if ! command -v python >/dev/null 2>&1; then
  fail "python not on PATH"
  printf '\n%sCannot continue without python.%s\n' "$RED" "$RESET"
  exit 2
fi

cd "$CODE_DIR"

# Imports
IMPORT_OUT=$(OPENROUTER_API_KEY=dummy python - <<'PY' 2>&1
import sys
sys.path.insert(0, '.')
sys.path.insert(0, 'src')
from experiments.submit import _list_tasks, _run_one, main  # noqa: F401
from experiments.framework_a.agent import run_framework_a, MAX_ENHANCED_STEPS  # noqa: F401
from experiments.shared.llm import LLM  # noqa: F401
from data_agent_baseline.agents.react import (  # noqa: F401
    _sanitize_json_text,
    _load_single_json_object,
    parse_model_step,
)
from data_agent_baseline.run.runner import build_agent  # noqa: F401
from data_agent_baseline.config import AppConfig, AgentConfig  # noqa: F401
print('OK')
PY
)
if [[ "$IMPORT_OUT" == *OK* ]]; then
  pass "submission imports resolve"
else
  fail "imports failed"
  printf '%s\n' "$IMPORT_OUT" | sed 's/^/    /'
fi

# JSON gating unit tests
JSON_OUT=$(OPENROUTER_API_KEY=dummy python - <<'PY' 2>&1
import sys
sys.path.insert(0, '.')
sys.path.insert(0, 'src')
from data_agent_baseline.agents.react import _load_single_json_object, parse_model_step

CASES = [
    ('clean', '{"thought":"hi","action":"x","action_input":{"a":1}}'),
    ('inner_quote', '{"thought":"q","action":"qt","action_input":{"sql":"SELECT \"foo\" FROM t"}}'),
    ('trailing_comma', '{"thought":"hi","action":"x","action_input":{"rows":[[1]],}}'),
    ('literal_newline', '{"thought":"line1\nline2","action":"x","action_input":{}}'),
]
failures = []
for name, text in CASES:
    try:
        result = _load_single_json_object(text)
        if not isinstance(result, dict):
            failures.append(f'{name}: wrong type ({type(result).__name__})')
    except Exception as e:
        failures.append(f'{name}: raised {type(e).__name__}: {e}')

# Fenced + inner quote, via parse_model_step
fenced = (
    '```json\n'
    '{"thought":"t","action":"query_tabular",'
    '"action_input":{"sql":"SELECT COUNT(*) AS \"n\" FROM t","path":"t.csv"}}'
    '\n```'
)
try:
    step = parse_model_step(fenced)
    if 'SELECT COUNT' not in step.action_input.get('sql', ''):
        failures.append('fenced+inner_quote: sql round-trip wrong')
except Exception as e:
    failures.append(f'fenced+inner_quote: raised {type(e).__name__}: {e}')

# Garbage must still raise
try:
    _load_single_json_object('not json at all')
    failures.append('garbage_should_raise: did not raise')
except Exception:
    pass

if failures:
    for f in failures:
        print('FAIL:', f)
    sys.exit(1)
print('OK 6/6')
PY
)
if [[ "$JSON_OUT" == *"OK 6/6"* ]]; then
  pass "JSON gating unit tests (6/6: clean, inner-quote, trailing-comma, newline, fenced+inner-quote, garbage-raises)"
else
  fail "JSON gating unit tests"
  printf '%s\n' "$JSON_OUT" | sed 's/^/    /'
fi

# Enhanced-variant wiring
WIRING_OUT=$(MODEL_API_URL=http://stub:8000/v1 MODEL_API_KEY=verify MODEL_NAME=qwen3.5-35b-a3b python - <<'PY' 2>&1
import sys
sys.path.insert(0, '.')
sys.path.insert(0, 'src')
from experiments.framework_a.agent import MAX_ENHANCED_STEPS
from data_agent_baseline.run.runner import build_agent
from data_agent_baseline.config import AppConfig, AgentConfig
from experiments.shared.llm import LLM
agent = build_agent(AppConfig(agent=AgentConfig(variant='enhanced')))
llm = LLM()
print(f'steps={MAX_ENHANCED_STEPS}')
print(f'prompt_len={len(agent.system_prompt)}')
print(f'guardrails={agent.config.require_plan_before_query}')
print(f'model={llm.model}')
print(f'base_url={llm._client.base_url}')
PY
)
if echo "$WIRING_OUT" | grep -q 'steps=48' \
    && echo "$WIRING_OUT" | grep -q 'prompt_len=11908' \
    && echo "$WIRING_OUT" | grep -q 'guardrails=True' \
    && echo "$WIRING_OUT" | grep -q 'model=qwen3.5-35b-a3b' \
    && echo "$WIRING_OUT" | grep -q 'base_url=http://stub'; then
  pass "enhanced variant wires up (48 steps, prompt=11908, guardrails on, env-var endpoint resolved)"
else
  fail "enhanced variant wiring mismatch"
  printf '%s\n' "$WIRING_OUT" | sed 's/^/    /'
fi

# Empty-key handling
EMPTY_OUT=$(env -u MODEL_API_KEY -u OPENROUTER_API_KEY python - <<'PY' 2>&1
import sys
sys.path.insert(0, '.')
sys.path.insert(0, 'src')
from experiments.shared.llm import LLM
try:
    LLM()
    print('FAIL: should have raised')
except RuntimeError:
    print('OK')
PY
)
if [[ "$EMPTY_OUT" == *OK* ]]; then
  pass "missing API key raises loudly (won't silently hang in eval)"
else
  fail "missing API key did not raise"
  printf '%s\n' "$EMPTY_OUT" | sed 's/^/    /'
fi

# ---------------------------------------------------------------------------
# Phase 2: Docker smoke test
# ---------------------------------------------------------------------------
if [[ $SKIP_DOCKER -eq 1 ]]; then
  section "Skipping Docker phase (--skip-docker)"
else
  section "Docker prerequisites"

  if command -v docker >/dev/null 2>&1; then
    pass "docker installed ($(docker --version 2>/dev/null))"
  else
    fail "docker not on PATH (install Docker Desktop, or rerun with --skip-docker)"
    printf '\n%sCannot continue without docker.%s\n' "$RED" "$RESET"
    exit 2
  fi

  if [[ -n "${OPENROUTER_API_KEY:-}" ]]; then
    pass "OPENROUTER_API_KEY is set"
  else
    fail "OPENROUTER_API_KEY not set (the smoke test needs it for the model call)"
    exit 2
  fi

  if [[ -d "${CODE_DIR}/data/public/input" ]]; then
    pass "public dataset present at code/data/public/input/"
  else
    fail "code/data/public/input/ missing — see README § Data layout"
    exit 2
  fi

  SAMPLE_TASKS=()
  while IFS= read -r line; do
    SAMPLE_TASKS+=("$(basename "$line")")
  done < <(find "${CODE_DIR}/data/public/input" -maxdepth 1 -type d -name 'task_*' 2>/dev/null | sort | head -3)
  if [[ ${#SAMPLE_TASKS[@]} -eq 0 ]]; then
    fail "no task_* directories found under code/data/public/input/"
    exit 2
  fi
  info "sample tasks: ${SAMPLE_TASKS[*]}"

  TMP_INPUT=$(mktemp -d)
  TMP_OUTPUT=$(mktemp -d)
  TMP_LOGS=$(mktemp -d)
  cleanup() { rm -rf "$TMP_INPUT" "$TMP_OUTPUT" "$TMP_LOGS"; }
  trap cleanup EXIT

  for t in "${SAMPLE_TASKS[@]}"; do
    cp -r "${CODE_DIR}/data/public/input/${t}" "${TMP_INPUT}/"
  done

  section "Build image"
  if docker build --platform linux/amd64 -t "$TAG" "$SCRIPT_DIR" >/tmp/verify_build.log 2>&1; then
    pass "image built (tag=$TAG)"
    info "build log: /tmp/verify_build.log"
  else
    fail "docker build failed (see /tmp/verify_build.log)"
    tail -20 /tmp/verify_build.log | sed 's/^/    /'
    exit 3
  fi

  section "Run image"
  info "running ${#SAMPLE_TASKS[@]} tasks with 2 workers, 600s global budget..."
  if docker run --rm \
      -v "${TMP_INPUT}:/input:ro" \
      -v "${TMP_OUTPUT}:/output:rw" \
      -v "${TMP_LOGS}:/logs:rw" \
      -e MODEL_API_URL=https://openrouter.ai/api/v1 \
      -e MODEL_API_KEY="$OPENROUTER_API_KEY" \
      -e MODEL_NAME=qwen/qwen3.5-35b-a3b \
      -e SUBMISSION_WORKERS=2 \
      -e SUBMISSION_TIME_BUDGET_S=600 \
      "$TAG" >/tmp/verify_run.log 2>&1; then
    pass "container ran to completion (exit 0)"
    info "run log: /tmp/verify_run.log (last 5 lines:)"
    tail -5 /tmp/verify_run.log | sed 's/^/      /'
  else
    fail "container exited non-zero (see /tmp/verify_run.log)"
    tail -20 /tmp/verify_run.log | sed 's/^/    /'
  fi

  section "Verify outputs"
  for t in "${SAMPLE_TASKS[@]}"; do
    pred="${TMP_OUTPUT}/${t}/prediction.csv"
    if [[ -f "$pred" ]] && [[ -s "$pred" ]]; then
      # Confirm UTF-8 parseable (i.e. it's a real CSV pandas would accept).
      if python -c "import pandas as pd; pd.read_csv('${pred}', encoding='utf-8', dtype=str, keep_default_na=False)" >/dev/null 2>&1; then
        pass "${t}/prediction.csv exists and parses as UTF-8 CSV"
      else
        fail "${t}/prediction.csv exists but does not parse as UTF-8 CSV"
      fi
    elif [[ -f "$pred" ]]; then
      fail "${t}/prediction.csv exists but is empty"
    else
      fail "${t}/prediction.csv missing"
    fi
  done

  if [[ -f "${TMP_LOGS}/summary.json" ]]; then
    pass "logs/summary.json written"
    OK_COUNT=$(python -c "import json; s=json.load(open('${TMP_LOGS}/summary.json')); print(sum(1 for r in s.get('results',[]) if r.get('status')=='ok'))" 2>/dev/null || echo "?")
    TOTAL=$(python -c "import json; s=json.load(open('${TMP_LOGS}/summary.json')); print(s.get('tasks_run', '?'))" 2>/dev/null || echo "?")
    info "summary: ${OK_COUNT}/${TOTAL} tasks status=ok"
  else
    fail "logs/summary.json missing"
  fi

  STRAY=$(find "${TMP_OUTPUT}"/task_* -mindepth 1 -type d 2>/dev/null | head -3 || true)
  if [[ -z "$STRAY" ]]; then
    pass "no nested subdirectories under /output/task_<id>/ (rules item 5)"
  else
    fail "found nested subdirs under /output/task_<id>/: ${STRAY}"
  fi

  # Files other than prediction.csv inside /output/task_<id>/?
  EXTRA=$(find "${TMP_OUTPUT}"/task_* -mindepth 1 -maxdepth 1 -type f ! -name 'prediction.csv' 2>/dev/null | head -3 || true)
  if [[ -z "$EXTRA" ]]; then
    pass "/output/task_<id>/ contains only prediction.csv"
  else
    fail "extra files in /output/task_<id>/: ${EXTRA}"
  fi
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
section "Summary"
printf '  Tests run:    %d\n' "$TESTS_RUN"
printf '  %sPassed:       %d%s\n' "$GREEN" "$TESTS_PASSED" "$RESET"
if [[ $TESTS_FAILED -gt 0 ]]; then
  printf '  %sFailed:       %d%s\n' "$RED" "$TESTS_FAILED" "$RESET"
  printf '\n  Failures:\n'
  for msg in "${FAIL_MESSAGES[@]}"; do
    printf '    - %s\n' "$msg"
  done
  exit 1
fi

printf '\n  %sAll checks passed.%s\n' "$GREEN" "$RESET"
if [[ $SKIP_DOCKER -eq 1 ]]; then
  printf '  (pre-flight only — rerun without --skip-docker before submitting)\n'
else
  printf '\n  Ready to package for submission:\n'
  printf '    1. docker build --platform linux/amd64 -t <team_id>:v<N> .\n'
  printf '    2. docker save <team_id>:v<N> | gzip > <team_id>_v<N>.tar.gz\n'
  printf '    3. ls -lh <team_id>_v<N>.tar.gz  # confirm under 10 GB\n'
  printf '    4. Upload to Drive and email per SUBMISSION.md § 6.\n'
fi
exit 0
