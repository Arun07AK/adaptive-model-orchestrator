import pytest
from src.orchestrator.cascade import (
    CascadePipeline,
    CrossModelConsistencyScorer,
    CrossModelPipeline,
    SelectiveReviewPipeline,
    SelfConsistencyScorer,
    _normalize_answer,
)
from src.orchestrator.executor import Executor
from src.orchestrator.analyzer import TaskAnalyzer
from src.types import CostTier, Domain, ExecutionResult, ModelConfig
from tests.conftest import MockBackend


def _make_model(name, domain=Domain.GENERAL, size=7.0):
    return ModelConfig(
        name=name, provider="mock", domain=domain, size_b=size,
        cost_tier=CostTier.FREE_API, model_id=name,
    )


def test_normalize_answer_letter():
    assert _normalize_answer("The answer is B.") == "B"
    assert _normalize_answer("<think>reasoning</think>A") == "A"


def test_normalize_answer_number():
    assert _normalize_answer("The answer is 42") == "42"
    assert _normalize_answer("#### 72") == "72"


def test_normalize_answer_prefers_final_mcq_answer():
    assert _normalize_answer("A is tempting, but the final answer is B.") == "B"
    assert _normalize_answer("A) eliminate this option.\nTherefore choose D.") == "D"


def test_normalize_answer_prefers_final_numeric_answer():
    assert _normalize_answer("There are 3 groups, so 3 * 24 = 72.\n#### 72") == "72"
    assert _normalize_answer("First compute 10. The answer is 8.") == "8"
    assert _normalize_answer("A total of 12 widgets remain.") == "12"
    assert _normalize_answer("Trial 1 gives 5, but corrected total is \\boxed{12}.") == "12"


@pytest.mark.parametrize("first, second", [
    ("The answer is 72.0", "#### 72"),
    ("#### 1,000.50", "The answer is 1000.5"),
    ("\\boxed{.5}", "#### 0.5"),
])
def test_equal_numbers_normalize_to_the_same_answer(first, second):
    assert _normalize_answer(first) == _normalize_answer(second)


@pytest.mark.parametrize("first, second", [
    ("The answer is 1/2", "The answer is 1/3"),
    (r"\boxed{\frac{3}{4}}", r"\boxed{\frac{3}{5}}"),
    ("#### 720", "#### 72"),
    ("#### 265252859812191058636308480000001", "#### 265252859812191058636308480000002"),
])
def test_different_numbers_normalize_to_different_answers(first, second):
    assert _normalize_answer(first) != _normalize_answer(second)


@pytest.mark.parametrize("text, answer", [
    ("The answer is A? No. The answer is C.", "C"),
    ("First answer: 10. Wait, final answer: 12", "12"),
    ("First answer: 10. Wait, final answer: **12**, up 2", "12"),
    ("First answer: 10. Wait, final answer: $1,200, up 2", "1200"),
    ("Option A costs 5 dollars.\n#### 72", "72"),
    ("**Answer:**\n1. Buy 3 eggs.\n2. Sell them for 12", "12"),
])
def test_normalize_answer_takes_the_last_stated_answer(text, answer):
    assert _normalize_answer(text) == answer


@pytest.mark.parametrize("text, answer", [
    ("The best choice is B because a cell divides.", "B"),
    ("I think it is B, since a cell divides here", "B"),
    ("We choose a variable x.\n#### 72", "72"),
    ("She buys a cow and a pig. That makes 12 animals", "12"),
    ("The answer is based on the text: C", "C"),
    ("The answer is a.", "A"),
    ("the answer is b because it fits", "B"),
    ("Final answer is: (D) because 2 > 1", "D"),
])
def test_normalize_answer_does_not_read_words_as_options(text, answer):
    assert _normalize_answer(text) == answer


@pytest.mark.asyncio
async def test_self_consistency_agreement():
    backend = MockBackend(default_response="B", default_confidence=0.9)
    executor = Executor(backends={"mock": backend})
    scorer = SelfConsistencyScorer(executor)
    attempts, consistent = await scorer.score(_make_model("m1"), "q?", max_tokens=10)
    assert consistent is True
    assert len(attempts) == 2


@pytest.mark.asyncio
async def test_self_consistency_disagreement():
    backend = MockBackend()
    call = [0]

    async def varied(model, prompt, max_tokens=256, temperature=0.0):
        from src.types import ExecutionResult

        call[0] += 1
        text = "A" if call[0] == 1 else "B"
        return ExecutionResult(text=text, confidence=0.5, model_used=model.name, latency_ms=10, token_count=1)

    backend.generate = varied
    executor = Executor(backends={"mock": backend})
    scorer = SelfConsistencyScorer(executor)
    attempts, consistent = await scorer.score(_make_model("m1"), "q?", max_tokens=10)
    assert consistent is False


@pytest.mark.asyncio
async def test_selective_review_no_escalation():
    backend = MockBackend(default_response="B")
    executor = Executor(backends={"mock": backend})
    pipeline = SelectiveReviewPipeline(
        executor=executor,
        specialist_selector=lambda d: _make_model("specialist"),
        senior_reviewer=_make_model("senior"),
        analyzer=TaskAnalyzer(),
    )
    result = await pipeline.run("What is 2+2?")
    assert not result.escalated
    assert pipeline.review_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    "",
    "<think>Is it A? The numbers give 12",
    "I don't know.",
    "I cannot determine the answer",
])
async def test_replies_without_an_answer_are_not_agreement(reply):
    backend = MockBackend(default_response=reply)
    pipeline = CrossModelPipeline(
        executor=Executor(backends={"mock": backend}),
        model_a=_make_model("a"), model_b=_make_model("b"),
        senior_reviewer=_make_model("senior"), analyzer=TaskAnalyzer(),
    )
    selective = SelectiveReviewPipeline(
        executor=Executor(backends={"mock": backend}),
        specialist_selector=lambda d: _make_model("a"),
        senior_reviewer=_make_model("senior"), analyzer=TaskAnalyzer(),
    )

    assert (await pipeline.run("q?")).escalated
    assert "Model a: no answer\nModel b: no answer" in backend.last_prompt
    assert (await selective.run("q?")).escalated


@pytest.mark.asyncio
async def test_same_text_answer_still_counts_as_agreement():
    backend = MockBackend(default_response="Paris")
    scorer = SelfConsistencyScorer(Executor(backends={"mock": backend}))
    assert (await scorer.score(_make_model("a"), "Capital of France?"))[1] is True


@pytest.mark.asyncio
async def test_self_consistency_uses_final_numeric_answer():
    backend = MockBackend()
    call = [0]

    async def varied(model, prompt, max_tokens=256, temperature=0.0):
        from src.types import ExecutionResult

        call[0] += 1
        final = "72" if call[0] == 1 else "71"
        text = f"A total is computed from the same setup.\n#### {final}"
        return ExecutionResult(
            text=text,
            confidence=0.5,
            model_used=model.name,
            latency_ms=10,
            token_count=8,
        )

    backend.generate = varied
    executor = Executor(backends={"mock": backend})
    scorer = SelfConsistencyScorer(executor)
    attempts, consistent = await scorer.score(_make_model("m1"), "q?", max_tokens=10)

    assert [a.text for a in attempts] == [
        "A total is computed from the same setup.\n#### 72",
        "A total is computed from the same setup.\n#### 71",
    ]
    assert consistent is False


@pytest.mark.asyncio
async def test_cross_model_consistency_uses_final_mcq_answer():
    backend = MockBackend()

    async def by_model(model, prompt, max_tokens=256, temperature=0.0):
        from src.types import ExecutionResult

        text = (
            "A is an attractive distractor. Final answer: B"
            if model.name == "model-a"
            else "A is an attractive distractor. Final answer: C"
        )
        return ExecutionResult(
            text=text,
            confidence=0.5,
            model_used=model.name,
            latency_ms=10,
            token_count=8,
        )

    backend.generate = by_model
    executor = Executor(backends={"mock": backend})
    scorer = CrossModelConsistencyScorer(executor)
    _, consistent = await scorer.score(
        _make_model("model-a"), _make_model("model-b"), "q?", max_tokens=10
    )

    assert consistent is False


@pytest.mark.asyncio
async def test_cascade_skips_laborer_specialist_without_duplicate_attempts():
    laborer = _make_model("laborer")
    senior = _make_model("senior")
    calls = []

    async def generate(model, prompt, max_tokens=256, temperature=0.0):
        calls.append((model.name, prompt))
        if model.name == "senior":
            return ExecutionResult(
                text="C",
                confidence=0.9,
                model_used=model.name,
                latency_ms=30,
                token_count=1,
            )

        text = "A" if len(calls) == 1 else "B"
        latency = 10 if len(calls) == 1 else 20
        return ExecutionResult(
            text=text,
            confidence=0.5,
            model_used=model.name,
            latency_ms=latency,
            token_count=1,
        )

    backend = MockBackend()
    backend.generate = generate
    executor = Executor(backends={"mock": backend})
    pipeline = CascadePipeline(
        executor=executor,
        laborer=laborer,
        specialist_selector=lambda d: laborer,
        senior_reviewer=senior,
        analyzer=TaskAnalyzer(),
    )

    result = await pipeline.run("If all bloops are razzies, what follows?")

    assert [name for name, _ in calls] == ["laborer", "laborer", "senior"]
    assert pipeline.specialist_count == 0
    assert pipeline.senior_count == 1
    assert result.model_used == "laborer -> senior"
    assert result.total_latency_ms == 60

    review_prompt = calls[-1][1]
    assert "Attempt 1 (laborer): A" in review_prompt
    assert "Attempt 2 (laborer): B" in review_prompt
    assert "Attempt 3" not in review_prompt
