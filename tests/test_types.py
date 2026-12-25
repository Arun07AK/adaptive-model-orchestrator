from src.types import (
    Domain, CostTier, Complexity,
    TaskAnalysis, RoutingDecision,
    ExecutionResult, OrchestratorResult,
)


def test_domain_enum_values():
    assert Domain.MATH.value == "math"
    assert Domain.CODE.value == "code"
    assert Domain.REASONING.value == "reasoning"
    assert Domain.GENERAL.value == "general"


def test_cost_tier_ordering():
    assert CostTier.LOCAL.value < CostTier.FREE_API.value < CostTier.PAID_API.value


def test_task_analysis_defaults():
    analysis = TaskAnalysis(
        text="What is 2+2?",
        domain=Domain.MATH,
        complexity=Complexity.SIMPLE,
        confidence=0.95,
    )
    assert analysis.subtasks == []
    assert analysis.complexity == Complexity.SIMPLE


def test_execution_result_creation():
    result = ExecutionResult(
        text="4",
        confidence=0.98,
        model_used="deepseek-r1-distill-qwen-7b",
        latency_ms=150.0,
        token_count=1,
    )
    assert result.log_probs is None
    assert result.confidence == 0.98


def test_orchestrator_result_no_escalation():
    result = OrchestratorResult(
        text="4",
        model_used="deepseek-r1-distill-qwen-7b",
        escalated=False,
        total_latency_ms=200.0,
        confidence=0.98,
    )
    assert result.escalation_model is None
    assert not result.escalated
