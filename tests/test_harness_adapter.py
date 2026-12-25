from types import SimpleNamespace

import pytest
from src.benchmarks.harness_adapter import OrchestratorLM
from src.orchestrator.pipeline import OrchestratorPipeline
from src.orchestrator.analyzer import TaskAnalyzer
from src.orchestrator.router import Router
from src.orchestrator.executor import Executor
from src.orchestrator.escalation import EscalationStrategy
from src.orchestrator.aggregator import Aggregator
from src.models.registry import ModelRegistry
from tests.conftest import MockBackend


@pytest.fixture
def orchestrator_lm():
    backend = MockBackend(default_response="A", default_confidence=0.9)
    registry = ModelRegistry()
    executor = Executor(backends={"mlx": backend, "groq": backend})
    pipeline = OrchestratorPipeline(
        analyzer=TaskAnalyzer(),
        router=Router(registry=registry),
        executor=executor,
        escalation=EscalationStrategy(executor=executor, registry=registry),
        aggregator=Aggregator(),
    )
    return OrchestratorLM(pipeline=pipeline)


def test_generate_until_answers_each_request_with_its_subject(orchestrator_lm, monkeypatch):
    seen = []
    run = orchestrator_lm._pipeline.run

    async def spy(prompt, subject_hint=None):
        seen.append((prompt, subject_hint))
        return await run(prompt, subject_hint=subject_hint)

    monkeypatch.setattr(orchestrator_lm._pipeline, "run", spy)
    requests = [
        SimpleNamespace(args=("q1", {}), doc={"subject": "abstract_algebra"}),
        SimpleNamespace(args=("q2", {})),
    ]

    assert orchestrator_lm.generate_until(requests) == ["A", "A"]
    assert seen == [("q1", "abstract_algebra"), ("q2", None)]


def test_loglikelihood_does_not_show_the_expected_answer(orchestrator_lm, monkeypatch):
    seen = []
    run = orchestrator_lm._pipeline.run

    async def spy(prompt, subject_hint=None):
        seen.append(prompt)
        return await run(prompt, subject_hint=subject_hint)

    monkeypatch.setattr(orchestrator_lm._pipeline, "run", spy)
    requests = [
        SimpleNamespace(args=("Pick one:\nAnswer:", " A")),
        SimpleNamespace(args=("Pick one:\nAnswer:", " B")),
    ]

    assert orchestrator_lm.loglikelihood(requests) == [(0.0, True), (-10.0, False)]
    assert seen == ["Pick one:\nAnswer:"] * 2
