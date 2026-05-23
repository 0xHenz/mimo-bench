"""Base benchmark class providing common evaluation infrastructure."""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class BenchmarkResult:
    """Result from a single benchmark problem evaluation."""

    problem_id: str
    problem_text: str
    expected_answer: str
    model_response: str
    extracted_answer: str
    is_correct: bool
    latency_ms: float
    tokens_used: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BenchmarkSummary:
    """Aggregated results for a benchmark run."""

    benchmark_name: str
    model_name: str
    total_problems: int
    correct: int
    accuracy: float
    avg_latency_ms: float
    median_latency_ms: float
    total_tokens: int
    results: list[BenchmarkResult] = field(default_factory=list)
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["results"] = [r.to_dict() for r in self.results]
        return data

    def save(self, path: str | Path) -> None:
        """Save summary to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


@dataclass
class Problem:
    """A single benchmark problem."""

    id: str
    text: str
    answer: str
    difficulty: str = "medium"
    category: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseBenchmark(ABC):
    """Abstract base class for all benchmarks."""

    def __init__(self, name: str, config: dict[str, Any] | None = None):
        self.name = name
        self.config = config or {}
        self._problems: list[Problem] | None = None

    @property
    def problems(self) -> list[Problem]:
        if self._problems is None:
            self._problems = self.load_problems()
        return self._problems

    @abstractmethod
    def load_problems(self) -> list[Problem]:
        """Load benchmark problems. Override in subclasses."""
        ...

    @abstractmethod
    def extract_answer(self, response: str) -> str:
        """Extract the final answer from model response text."""
        ...

    @abstractmethod
    def check_answer(self, extracted: str, expected: str) -> bool:
        """Check if extracted answer matches expected answer."""
        ...

    def evaluate(self, runner, max_problems: int | None = None) -> BenchmarkSummary:
        """Run the benchmark against a model runner and return results."""
        import statistics

        problems = self.problems[:max_problems] if max_problems else self.problems
        results: list[BenchmarkResult] = []

        for problem in problems:
            prompt = self._format_prompt(problem)

            start = time.perf_counter()
            response = runner.generate(prompt)
            latency_ms = (time.perf_counter() - start) * 1000

            extracted = self.extract_answer(response.text)
            is_correct = self.check_answer(extracted, problem.answer)

            results.append(
                BenchmarkResult(
                    problem_id=problem.id,
                    problem_text=problem.text,
                    expected_answer=problem.answer,
                    model_response=response.text,
                    extracted_answer=extracted,
                    is_correct=is_correct,
                    latency_ms=latency_ms,
                    tokens_used=response.tokens_used,
                )
            )

        correct = sum(1 for r in results if r.is_correct)
        latencies = [r.latency_ms for r in results]

        return BenchmarkSummary(
            benchmark_name=self.name,
            model_name=runner.model_name,
            total_problems=len(results),
            correct=correct,
            accuracy=correct / len(results) if results else 0.0,
            avg_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
            median_latency_ms=statistics.median(latencies) if latencies else 0.0,
            total_tokens=sum(r.tokens_used for r in results),
            results=results,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    def _format_prompt(self, problem: Problem) -> str:
        """Format a problem into a prompt for the model."""
        return (
            f"Solve the following problem step by step. "
            f"Put your final answer in \\boxed{{}}.\n\n{problem.text}"
        )
