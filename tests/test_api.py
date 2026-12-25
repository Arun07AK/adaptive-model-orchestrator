import subprocess
import sys

import httpx
import pytest
from unittest.mock import AsyncMock, patch, MagicMock
from src.models.api import LiteLLMBackend
from src.types import ModelConfig, Domain, CostTier


class ApiError(Exception):
    def __init__(self, status_code, message="", server_replied=True):
        super().__init__(message)
        self.status_code = status_code
        if server_replied:
            request = httpx.Request("POST", "http://test")
            response = httpx.Response(status_code, request=request)
            self.__cause__ = httpx.HTTPStatusError("", request=request, response=response)


@pytest.fixture
def groq_model():
    return ModelConfig(
        name="llama-3.3-70b",
        provider="groq",
        domain=Domain.GENERAL,
        size_b=70.0,
        cost_tier=CostTier.FREE_API,
        model_id="llama-3.3-70b-versatile",
    )


def test_litellm_backend_formats_model_id():
    backend = LiteLLMBackend()
    assert backend._format_model_id("groq", "llama-3.3-70b-versatile") == "groq/llama-3.3-70b-versatile"
    assert backend._format_model_id("together", "meta-llama/Llama-3.3-70B") == "together_ai/meta-llama/Llama-3.3-70B"


@pytest.mark.asyncio
async def test_generate_calls_litellm(groq_model):
    backend = LiteLLMBackend()

    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Paris is the capital of France."
    mock_response.usage.completion_tokens = 7

    with patch("src.models.api.acompletion", new_callable=AsyncMock, return_value=mock_response):
        result = await backend.generate(
            model=groq_model,
            prompt="What is the capital of France?",
            max_tokens=100,
        )

    assert result.text == "Paris is the capital of France."
    assert result.model_used == "llama-3.3-70b"
    assert result.token_count == 7
    assert result.latency_ms > 0


@pytest.mark.asyncio
async def test_generate_does_not_wait_after_the_last_attempt(groq_model):
    failing = AsyncMock(side_effect=ApiError(429))
    with (
        patch("src.models.api.acompletion", failing),
        patch("src.models.api.asyncio.sleep", new_callable=AsyncMock) as sleep,
        pytest.raises(ApiError),
    ):
        await LiteLLMBackend().generate(model=groq_model, prompt="q")

    assert failing.await_count == 12
    assert sleep.await_count == 11


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    ApiError(400, "Failed to generate JSON: max_tokens is over the limit of 500"),
    ApiError(401, "Invalid API key, see the rate limits page"),
    ApiError(404, "The model x-503 does not exist"),
    ApiError(500, "Missing credentials", server_replied=False),
    ValueError("rate limit 429"),
])
async def test_permanent_errors_are_not_retried(groq_model, error):
    failing = AsyncMock(side_effect=error)
    with (
        patch("src.models.api.acompletion", failing),
        patch("src.models.api.asyncio.sleep", new_callable=AsyncMock) as sleep,
        pytest.raises(type(error)),
    ):
        await LiteLLMBackend().generate(model=groq_model, prompt="q")

    assert failing.await_count == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 500, 503])
async def test_temporary_errors_are_retried_whatever_they_say(groq_model, status_code):
    response = MagicMock()
    response.choices[0].message.content = "hi"
    flaky = AsyncMock(side_effect=[ApiError(status_code, "please come back later"), response])
    with (
        patch("src.models.api.acompletion", flaky),
        patch("src.models.api.asyncio.sleep", new_callable=AsyncMock),
    ):
        result = await LiteLLMBackend().generate(model=groq_model, prompt="q")

    assert result.text == "hi"


@pytest.mark.asyncio
async def test_latency_does_not_include_retry_waits(groq_model):
    response = MagicMock()
    response.choices[0].message.content = "hi"
    clock = [100.0]

    async def sleep(seconds):
        clock[0] += seconds

    async def call(**kwargs):
        clock[0] += 0.5
        if clock[0] < 103:
            raise ApiError(429)
        return response

    with (
        patch("src.models.api.acompletion", call),
        patch("src.models.api.asyncio.sleep", sleep),
        patch("src.models.api.time.perf_counter", lambda: clock[0]),
    ):
        result = await LiteLLMBackend().generate(model=groq_model, prompt="q")

    assert result.latency_ms == pytest.approx(500)


def test_importing_the_backend_does_not_load_litellm(pytestconfig):
    code = "import sys, src.models.api; sys.exit('litellm' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], cwd=pytestconfig.rootpath, check=True)


@pytest.mark.asyncio
async def test_litellm_is_loaded_on_the_first_call(groq_model, monkeypatch):
    response = MagicMock()
    response.choices[0].message.content = "hi"
    fake = MagicMock(acompletion=AsyncMock(return_value=response))
    monkeypatch.setitem(sys.modules, "litellm", fake)
    monkeypatch.setattr("src.models.api.acompletion", None)

    result = await LiteLLMBackend().generate(model=groq_model, prompt="q")

    assert result.text == "hi"
    assert fake.acompletion.await_args.kwargs["model"] == "groq/llama-3.3-70b-versatile"
