from __future__ import annotations

import asyncio
import time
from typing import Any

from src.types import ExecutionResult, ModelConfig

acompletion: Any = None  # set on first use, because importing litellm takes seconds

_MAX_RETRIES = 12


_PROVIDER_PREFIX = {
    "groq": "groq",
    "together": "together_ai",
    "cerebras": "cerebras",
}


def _should_retry(error: BaseException) -> bool:
    """Retry rate limits (429), an overloaded service (503) and server faults (500)."""
    status = getattr(error, "status_code", None)
    if status != 500:
        return status in (429, 503)

    # litellm also reports a missing key or a dead network as 500. Those have no server reply.
    import httpx

    cause: BaseException | None = error
    while cause is not None:
        if isinstance(cause, httpx.HTTPStatusError):
            return True
        cause = cause.__cause__ or cause.__context__
    return False


class LiteLLMBackend:
    def _format_model_id(self, provider: str, model_id: str) -> str:
        prefix = _PROVIDER_PREFIX.get(provider, provider)
        return f"{prefix}/{model_id}"

    async def generate(
        self,
        model: ModelConfig,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> ExecutionResult:
        global acompletion
        if acompletion is None:
            from litellm import acompletion

        litellm_model = self._format_model_id(model.provider, model.model_id)

        for attempt in range(_MAX_RETRIES):
            start = time.perf_counter()  # per attempt, so that latency leaves out the waits
            try:
                response = await acompletion(
                    model=litellm_model,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                break
            except Exception as e:
                if _should_retry(e) and attempt < _MAX_RETRIES - 1:
                    # Longer waits for queue/high-traffic errors (Cerebras burst limits)
                    err = str(e).lower()
                    is_queue = "queue" in err or "high traffic" in err
                    if is_queue:
                        # Exponential-ish backoff capped at 180s
                        wait = min(180, 20 * (attempt + 1))
                    else:
                        wait = 3 * (attempt + 1)   # 3s, 6s, 9s, 12s, 15s
                    await asyncio.sleep(wait)
                else:
                    raise
        elapsed_ms = (time.perf_counter() - start) * 1000

        choice = response.choices[0]
        text = choice.message.content or ""
        token_count = response.usage.completion_tokens if response.usage else len(text.split())

        return ExecutionResult(
            text=text,
            confidence=0.0,
            model_used=model.name,
            latency_ms=elapsed_ms,
            token_count=token_count,
        )
