from __future__ import annotations

import re
from decimal import Decimal

from src.orchestrator.executor import Executor
from src.types import ExecutionResult, ModelConfig, OrchestratorResult

_REVIEW_PROMPT = """You are reviewing answers from other models for this question:

Question: {question}

Previous attempts:
{attempts}

The previous models gave different answers. Provide the CORRECT answer.
Answer directly and concisely - do not explain unless required by the question format."""


_NUMBER = r'(-?\d+(?:\.\d+)?(?:/\d+)?|(?<![\w.])-?\.\d+)'
# A small "a" is usually the word, so it only counts when no other word follows it.
_LETTER = r'([A-Db-d]\b|a(?=[).,:*]|\s*$))'
_GAVE_UP = r"(?i)^(?:sorry,? )?(?:i'm not sure|i (?:do not|don't|cannot|can't) (?:know|say|tell|determine|answer))"


def _normalize_answer(text: str) -> str:
    """Normalize answer for comparison: strip <think> tags, extract final answer.

    Returns "" when there is no answer. An unclosed <think> means that the reply was cut off.
    """
    text = re.sub(r'<think>[\s\S]*?(?:</think>|\Z)', '', text).strip()

    last_line = re.search(r'####\s*' + _NUMBER + r'[^\n]*\Z', text.replace(",", ""))
    if last_line:
        return _canonical_number(last_line.group(1))

    explicit_letter = _extract_explicit_letter_answer(text)
    if explicit_letter is not None:
        return explicit_letter

    explicit_number = _extract_explicit_number_answer(text)
    if explicit_number is not None:
        return explicit_number

    terminal_letter = _extract_terminal_letter_answer(text)
    if terminal_letter is not None:
        return terminal_letter

    fallback_number = _extract_fallback_number_answer(text)
    fallback_letter = _extract_fallback_letter_answer(text)

    if fallback_number is not None and fallback_letter is not None:
        # Avoid treating the article "A" in numeric answers like "A total of 12"
        # as an MCQ answer, while preserving common elimination-style MCQ prose.
        return fallback_letter if len(_standalone_letters(text)) > 1 else fallback_number
    if fallback_number is not None:
        return fallback_number
    if fallback_letter is not None:
        return fallback_letter

    if re.search(_GAVE_UP, text.replace("’", "'")):
        return ""
    return text.strip()[:50].lower()


def _answers_agree(first: str, second: str) -> bool:
    """Two replies agree if they give the same answer. Two missing answers do not agree."""
    answer = _normalize_answer(first)
    return answer != "" and answer == _normalize_answer(second)


def _extract_explicit_letter_answer(text: str) -> str | None:
    stripped = text.upper().strip().rstrip(".").rstrip(")").strip()
    if len(stripped) == 1 and stripped in "ABCD":
        return stripped

    # A model can correct itself, so the last stated answer counts.
    stated: list[str] = re.findall(
        r'(?i:answer|choice|option)\s*(?i:is:?|:)\s*\*{0,2}\(?' + _LETTER, text, re.MULTILINE
    )
    if stated:
        return stated[-1].upper()

    for pattern in [
        r'\*\*([A-Da-d])\*\*',
        r'(?i:choose|select)\s+' + _LETTER,
        r'(?i:option|choice)\s*' + _LETTER,
        r'^\s*\(?([A-Da-d])[\.\)]',
        r'^\s*([A-Da-d])\s*$',
    ]:
        match = re.search(pattern, text, re.MULTILINE)
        if match:
            return match.group(1).upper()
    return None


def _extract_terminal_letter_answer(text: str) -> str | None:
    match = re.search(r'\b([A-Db-d])\b\s*[\.\)]?\s*$', text)
    return match.group(1).upper() if match else None


def _canonical_number(number: str) -> str:
    """Write equal decimals the same way: 72.0 as 72, .5 as 0.5. Fractions stay as they are."""
    if "/" in number:
        return number
    plain = format(Decimal(number), "f")
    return plain.rstrip("0").rstrip(".") if "." in plain else plain


def _numbers(text: str) -> list[str]:
    text = re.sub(r'\\d?frac\{(\d+)\}\{(\d+)\}', r'\1/\2', text.replace(",", ""))
    return [_canonical_number(n) for n in re.findall(_NUMBER, text)]


def _extract_explicit_number_answer(text: str) -> str | None:
    clean = text.replace(",", "")

    hash_match = re.findall(r'####\s*' + _NUMBER, clean)
    if hash_match:
        return _canonical_number(hash_match[-1])

    stated = re.findall(r'answer\s*(?:is:?|:)[ *$]*' + _NUMBER, clean, re.IGNORECASE)
    if stated:
        return _canonical_number(stated[-1])

    boxed = re.findall(r'\\boxed\{((?:[^{}]|\{[^{}]*\})+)\}', clean)
    if boxed:
        nums = _numbers(boxed[-1])
        if nums:
            return nums[-1]

    return None


def _extract_fallback_number_answer(text: str) -> str | None:
    nums = _numbers(text)
    return nums[-1] if nums else None


def _extract_fallback_letter_answer(text: str) -> str | None:
    letters = _standalone_letters(text)
    return letters[-1] if letters else None


def _standalone_letters(text: str) -> list[str]:
    return re.findall(r'\b([A-D])\b', text)


class SelfConsistencyScorer:
    """Generates 2 answers from a model, checks if they agree."""

    def __init__(self, executor: Executor) -> None:
        self._executor = executor

    async def score(
        self, model: ModelConfig, prompt: str, max_tokens: int = 256,
    ) -> tuple[list[ExecutionResult], bool]:
        """Returns (attempts, is_consistent). Is_consistent if both normalize to same answer."""
        r1 = await self._executor.execute(
            model=model, prompt=prompt, max_tokens=max_tokens, temperature=0.0,
        )
        r2 = await self._executor.execute(
            model=model, prompt=prompt, max_tokens=max_tokens, temperature=0.5,
        )
        return [r1, r2], _answers_agree(r1.text, r2.text)


class CrossModelConsistencyScorer:
    """Runs TWO DIFFERENT models in parallel, checks if they agree.

    Motivation (from Sushant Gagneja's critique):
    Self-consistency with the same model tests stochastic variance, not
    competence. A model with a systematic knowledge gap will generate the
    same wrong answer at both temperatures.

    Cross-model consistency uses architecturally-orthogonal models (e.g., Llama
    family + Qwen family). They have different training data, different
    failure modes, so agreement between them is a much stronger signal of
    correctness than self-agreement.
    """

    def __init__(self, executor: Executor) -> None:
        self._executor = executor

    async def score(
        self, model_a: ModelConfig, model_b: ModelConfig,
        prompt: str, max_tokens: int = 256,
    ) -> tuple[list[ExecutionResult], bool]:
        """Returns (attempts, is_consistent). Both models at temp=0 (deterministic)."""
        r_a = await self._executor.execute(
            model=model_a, prompt=prompt, max_tokens=max_tokens, temperature=0.0,
        )
        r_b = await self._executor.execute(
            model=model_b, prompt=prompt, max_tokens=max_tokens, temperature=0.0,
        )
        return [r_a, r_b], _answers_agree(r_a.text, r_b.text)


class CrossModelPipeline:
    """V3: Cross-model consistency. Two architecturally-orthogonal models
    (Llama + Qwen family) answer in parallel. Escalate only if they disagree.

    Much stronger confidence signal than same-model self-consistency because
    the two models have different failure modes — a systematic knowledge gap
    in one is unlikely to be shared by the other.
    """

    def __init__(
        self,
        executor: Executor,
        model_a: ModelConfig,  # e.g., Llama-3.3-70B (Llama family)
        model_b: ModelConfig,  # e.g., Qwen3-32B (Qwen family)
        senior_reviewer: ModelConfig,
        analyzer,
    ) -> None:
        self._executor = executor
        self._model_a = model_a
        self._model_b = model_b
        self._senior = senior_reviewer
        self._analyzer = analyzer
        self._scorer = CrossModelConsistencyScorer(executor)
        self.review_count = 0
        self.total_count = 0

    async def run(
        self, prompt: str, subject_hint: str | None = None, max_tokens: int = 256,
    ) -> OrchestratorResult:
        self.total_count += 1
        # Subject hint used for logging consistency with other pipelines
        _ = self._analyzer.classify(prompt, subject_hint=subject_hint)

        attempts, consistent = await self._scorer.score(
            self._model_a, self._model_b, prompt, max_tokens,
        )

        if consistent:
            # Both models agree - high confidence
            total_latency = attempts[0].latency_ms + attempts[1].latency_ms
            return OrchestratorResult(
                text=attempts[0].text,
                model_used=f"{self._model_a.name} + {self._model_b.name}",
                escalated=False,
                total_latency_ms=total_latency,
                confidence=1.0,
            )

        # Models disagree - escalate to senior
        self.review_count += 1
        attempts_text = "\n".join(
            f"Model {attempts[i].model_used}: {_normalize_answer(a.text) or 'no answer'}"
            for i, a in enumerate(attempts)
        )
        review_prompt = _REVIEW_PROMPT.format(question=prompt, attempts=attempts_text)
        review = await self._executor.execute(
            model=self._senior, prompt=review_prompt, max_tokens=max_tokens,
        )
        total_latency = sum(a.latency_ms for a in attempts) + review.latency_ms
        return OrchestratorResult(
            text=review.text,
            model_used=f"{self._model_a.name} + {self._model_b.name} -> {self._senior.name}",
            escalated=True,
            escalation_model=self._senior.name,
            total_latency_ms=total_latency,
            confidence=0.5,
        )


class SelectiveReviewPipeline:
    """Specialist answers. If uncertain (self-consistency fails), Senior reviewer corrects."""

    def __init__(
        self,
        executor: Executor,
        specialist_selector,  # callable(domain) -> ModelConfig
        senior_reviewer: ModelConfig,
        analyzer,  # TaskAnalyzer
    ) -> None:
        self._executor = executor
        self._select_specialist = specialist_selector
        self._senior = senior_reviewer
        self._analyzer = analyzer
        self._scorer = SelfConsistencyScorer(executor)
        self.review_count = 0
        self.total_count = 0

    async def run(
        self, prompt: str, subject_hint: str | None = None, max_tokens: int = 256,
    ) -> OrchestratorResult:
        self.total_count += 1
        analysis = self._analyzer.classify(prompt, subject_hint=subject_hint)
        specialist = self._select_specialist(analysis.domain)

        attempts, consistent = await self._scorer.score(specialist, prompt, max_tokens)

        if consistent:
            # High confidence - return specialist answer
            total_latency = attempts[0].latency_ms + attempts[1].latency_ms
            return OrchestratorResult(
                text=attempts[0].text,
                model_used=specialist.name,
                escalated=False,
                total_latency_ms=total_latency,
                confidence=1.0,
            )

        # Disagree - senior reviews
        self.review_count += 1
        attempts_text = "\n".join(
            f"Attempt {i+1}: {_normalize_answer(a.text) or 'no answer'}" for i, a in enumerate(attempts)
        )
        review_prompt = _REVIEW_PROMPT.format(question=prompt, attempts=attempts_text)
        review = await self._executor.execute(
            model=self._senior, prompt=review_prompt, max_tokens=max_tokens,
        )
        total_latency = sum(a.latency_ms for a in attempts) + review.latency_ms
        return OrchestratorResult(
            text=review.text,
            model_used=f"{specialist.name} + {self._senior.name}",
            escalated=True,
            escalation_model=self._senior.name,
            total_latency_ms=total_latency,
            confidence=0.5,
        )


class CascadePipeline:
    """3-Tier: Laborer -> Specialist -> Senior. Escalates on inconsistency."""

    def __init__(
        self,
        executor: Executor,
        laborer: ModelConfig,
        specialist_selector,
        senior_reviewer: ModelConfig,
        analyzer,
    ) -> None:
        self._executor = executor
        self._laborer = laborer
        self._select_specialist = specialist_selector
        self._senior = senior_reviewer
        self._analyzer = analyzer
        self._scorer = SelfConsistencyScorer(executor)
        self.laborer_count = 0
        self.specialist_count = 0
        self.senior_count = 0
        self.total_count = 0

    async def run(
        self, prompt: str, subject_hint: str | None = None, max_tokens: int = 256,
    ) -> OrchestratorResult:
        self.total_count += 1
        analysis = self._analyzer.classify(prompt, subject_hint=subject_hint)

        # Tier 1: Laborer
        self.laborer_count += 1
        lab_attempts, lab_consistent = await self._scorer.score(
            self._laborer, prompt, max_tokens,
        )
        if lab_consistent:
            return OrchestratorResult(
                text=lab_attempts[0].text,
                model_used=self._laborer.name,
                escalated=False,
                total_latency_ms=lab_attempts[0].latency_ms + lab_attempts[1].latency_ms,
                confidence=1.0,
            )

        # Tier 2: Specialist
        specialist = self._select_specialist(analysis.domain)
        if specialist.name == self._laborer.name:
            # Skip the tier entirely when no distinct specialist is available.
            spec_attempts: list[ExecutionResult] = []
            spec_consistent = False
        else:
            self.specialist_count += 1
            spec_attempts, spec_consistent = await self._scorer.score(
                specialist, prompt, max_tokens,
            )
        if spec_consistent:
            total_latency = sum(a.latency_ms for a in lab_attempts + spec_attempts)
            return OrchestratorResult(
                text=spec_attempts[0].text,
                model_used=f"{self._laborer.name} -> {specialist.name}",
                escalated=True,
                escalation_model=specialist.name,
                total_latency_ms=total_latency,
                confidence=0.8,
            )

        # Tier 3: Senior reviewer
        self.senior_count += 1
        all_attempts = lab_attempts + spec_attempts
        attempts_text = "\n".join(
            f"Attempt {i+1} ({all_attempts[i].model_used}): {_normalize_answer(a.text) or 'no answer'}"
            for i, a in enumerate(all_attempts)
        )
        review_prompt = _REVIEW_PROMPT.format(question=prompt, attempts=attempts_text)
        review = await self._executor.execute(
            model=self._senior, prompt=review_prompt, max_tokens=max_tokens,
        )
        total_latency = sum(a.latency_ms for a in all_attempts) + review.latency_ms
        model_used = (
            f"{self._laborer.name} -> {self._senior.name}"
            if not spec_attempts
            else f"{self._laborer.name} -> {specialist.name} -> {self._senior.name}"
        )
        return OrchestratorResult(
            text=review.text,
            model_used=model_used,
            escalated=True,
            escalation_model=self._senior.name,
            total_latency_ms=total_latency,
            confidence=0.5,
        )
