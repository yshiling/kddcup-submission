"""Thin wrapper over an OpenAI-compatible chat endpoint with token accounting + retry.

Endpoint resolution (in order):
  - `MODEL_API_URL` env var (set inside the eval container per the competition rules)
  - OpenRouter (`https://openrouter.ai/api/v1`) as the dev-time fallback

Key resolution (in order):
  - `MODEL_API_KEY` env var (eval container)
  - `OPENROUTER_API_KEY` env var (dev)

Model resolution (in order):
  - explicit `model=` constructor arg
  - `MODEL_NAME` env var (eval container — typically "qwen3.5-35b-a3b")
  - `EXPERIMENT_MODEL` env var (dev override for cheaper models)
  - module-level `MODEL` default

V3 (2026-05-16) — reasoning-starvation guard. The eval container's vLLM runs
with `--reasoning-parser qwen3`, which causes Qwen3.5 to emit `<think>...</think>`
tokens that consume the `max_tokens` budget before any visible `content` is
emitted. For trivial prompts on OpenRouter we measured 144-218 reasoning tokens;
for complex agent prompts the reasoning chain can be much longer. When
reasoning exhausts the budget, the SDK returns `content=None` with a non-zero
`reasoning_tokens` field — and v1/v2 treated that as a transient retry-and-empty
case, burning every step on `__error__` actions. v3 detects this specific shape
and bumps `max_tokens` on retry, optionally falling back to `message.reasoning`
on the final attempt.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI, APIError, APIConnectionError

MODEL = "moonshotai/kimi-k2.5"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _resolve_api_key() -> str:
    key = os.environ.get("MODEL_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "No model API key available. Set MODEL_API_KEY (eval container) "
            "or OPENROUTER_API_KEY (dev) before instantiating LLM."
        )
    return key


def _resolve_base_url() -> str:
    return os.environ.get("MODEL_API_URL") or OPENROUTER_BASE_URL


def _looks_like_unparseable_tool_wrapper(content: str) -> bool:
    text = (content or "").strip()
    if not text:
        return False
    # Some OpenRouter responses leak an internal tool-call wrapper format instead of
    # the JSON action object the agent expects. Retrying usually yields a normal response.
    markers = [
        "<|tool_calls_section_begin|>",
        "<|tool_call_begin|>",
        "<|tool_call_argument_begin|>",
        "<|tool_call_end|>",
        "<|tool_calls_section_end|>",
    ]
    return any(marker in text for marker in markers)


@dataclass
class TokenCounter:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    calls: int = 0
    # Per-call records: each is {time_s, prompt_tokens, completion_tokens,
    # reasoning_tokens, finish_reason, purpose, content_chars}.
    calls_log: list = None

    def __post_init__(self):
        if self.calls_log is None:
            self.calls_log = []

    def add(self, usage: Any, *, time_s: float = 0.0, finish_reason: str = "",
            purpose: str = "", content_chars: int = 0) -> None:
        self.calls += 1
        prompt = completion = reasoning = 0
        if usage:
            prompt = getattr(usage, "prompt_tokens", 0) or 0
            completion = getattr(usage, "completion_tokens", 0) or 0
            details = getattr(usage, "completion_tokens_details", None)
            reasoning = (getattr(details, "reasoning_tokens", 0) or 0) if details else 0
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.reasoning_tokens += reasoning
        self.calls_log.append({
            "time_s": round(time_s, 2),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "reasoning_tokens": reasoning,
            "finish_reason": finish_reason,
            "purpose": purpose,
            "content_chars": content_chars,
        })

    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total(),
            "calls": self.calls,
        }

    def write_call_log(self, path) -> None:
        """Persist per-call records as JSON for offline analysis."""
        import json as _json
        from pathlib import Path as _Path
        p = _Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            _json.dumps({"summary": self.as_dict(), "calls": self.calls_log},
                        indent=2, default=str),
            encoding="utf-8",
        )


class LLM:
    def __init__(self, model: str | None = None, temperature: float = 0.0):
        # Resolution order: explicit arg > MODEL_NAME (eval) > EXPERIMENT_MODEL (dev) > module default.
        self.model = (
            model
            or os.environ.get("MODEL_NAME")
            or os.environ.get("EXPERIMENT_MODEL")
            or MODEL
        )
        self.temperature = temperature
        # Optional HTTP timeout per request. Default 0 = use the SDK default
        # (10 min) — appropriate for production vLLM endpoints which don't
        # have multi-tenant contention hangs. Set LLM_HTTP_TIMEOUT=120 for
        # local OpenRouter dev where shared-API contention can cause hangs.
        http_timeout = float(os.environ.get("LLM_HTTP_TIMEOUT", "0"))
        client_kwargs: dict = {
            "api_key": _resolve_api_key(),
            "base_url": _resolve_base_url(),
        }
        if http_timeout > 0:
            client_kwargs["timeout"] = http_timeout
        self._client = OpenAI(**client_kwargs)
        self.counter = TokenCounter()

    def chat(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 2000,
        response_format: dict | None = None,
        max_retries: int = 3,
        purpose: str = "",
    ) -> str:
        last_err: Exception | None = None
        # V3: per-attempt token cap that can grow on reasoning-starvation.
        attempt_max_tokens = max_tokens
        # Safety cap so a runaway feedback loop can't blow the eval's per-request
        # ceiling (vLLM default --max-model-len 262144; we stay well under).
        MAX_ATTEMPT_TOKENS = 32000
        for attempt in range(max_retries):
            try:
                kwargs = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_tokens": attempt_max_tokens,
                }
                if response_format:
                    kwargs["response_format"] = response_format
                t_call = time.time()
                r = self._client.chat.completions.create(**kwargs)
                call_elapsed = time.time() - t_call
                raw_content = r.choices[0].message.content
                content = raw_content or ""
                finish_reason = getattr(r.choices[0], "finish_reason", "") or ""
                self.counter.add(
                    r.usage,
                    time_s=call_elapsed,
                    finish_reason=finish_reason,
                    purpose=purpose,
                    content_chars=len(content),
                )

                # V3 reasoning-starvation guard. With --reasoning-parser qwen3,
                # the model emits a <think> block that consumes the max_tokens
                # budget before any visible content. We detect:
                #   - content is None or empty (whitespace-only counts)
                #   - reasoning_tokens > 0 (model DID produce reasoning, just no content)
                # and either bump the budget on the next retry, or — on the
                # final attempt — fall back to message.reasoning if available.
                usage = r.usage
                details = getattr(usage, "completion_tokens_details", None) if usage else None
                reasoning_tokens = (getattr(details, "reasoning_tokens", 0) or 0) if details else 0
                content_starved = (raw_content is None or not content.strip()) and reasoning_tokens > 0

                if content_starved and attempt < max_retries - 1:
                    # Double the budget and retry. We do NOT consume the normal
                    # retry-backoff sleep here — starvation is deterministic, not transient.
                    last_err = RuntimeError(
                        f"reasoning_starvation: reasoning_tokens={reasoning_tokens}, "
                        f"max_tokens={attempt_max_tokens}, content={'None' if raw_content is None else 'empty'}"
                    )
                    attempt_max_tokens = min(attempt_max_tokens * 2, MAX_ATTEMPT_TOKENS)
                    continue

                if content_starved:
                    # Final attempt — fall back to the reasoning text if the SDK
                    # surfaces it. This is better than returning "" because a
                    # well-formed JSON action may have leaked into reasoning.
                    msg_reasoning = getattr(r.choices[0].message, "reasoning", None)
                    if isinstance(msg_reasoning, str) and msg_reasoning.strip():
                        return msg_reasoning

                # OpenRouter occasionally returns a structurally successful response with
                # blank content or an internal tool-wrapper format under concurrency.
                # Treat both as retryable, not final.
                if content.strip() and not _looks_like_unparseable_tool_wrapper(content):
                    return content
                if _looks_like_unparseable_tool_wrapper(content):
                    last_err = RuntimeError("tool_wrapper_llm_content")
                else:
                    last_err = RuntimeError("empty_llm_content")
            except Exception as e:
                # Broad catch: OpenRouter sometimes returns HTML gateway errors that raise
                # JSONDecodeError from within the OpenAI SDK, bypassing APIError.
                last_err = e
            if attempt == max_retries - 1:
                break
            time.sleep(1.5 ** attempt)
        # Give up gracefully — the pipelines tolerate empty responses (they fallback to
        # placeholder prediction). Don't crash the whole task.
        return ""
