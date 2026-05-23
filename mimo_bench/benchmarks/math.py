"""Math reasoning benchmark for evaluating arithmetic, algebra, and calculus capabilities."""

from __future__ import annotations

import re
from typing import Any

from mimo_bench.benchmarks.base import BaseBenchmark, Problem


class MathBenchmark(BaseBenchmark):
    """Benchmark for mathematical reasoning tasks.

    Covers arithmetic, algebra, number theory, combinatorics, and calculus.
    Problems are sourced from competition math and graduate-level problem sets.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(name="math_reasoning", config=config)
        self.difficulty_filter = (config or {}).get("difficulty", None)

    def load_problems(self) -> list[Problem]:
        """Load built-in math benchmark problems."""
        problems = [
            Problem(
                id="math_001",
                text="Find the sum of all positive integers n such that n^2 + n + 1 divides n^4 + 3n^2 + 9.",
                answer="4",
                difficulty="hard",
                category="number_theory",
            ),
            Problem(
                id="math_002",
                text="If f(x) = x^3 - 3x + 1, find the number of real roots of f(f(x)) = 0.",
                answer="9",
                difficulty="hard",
                category="algebra",
            ),
            Problem(
                id="math_003",
                text="Compute the value of the infinite series: sum_{n=1}^{infinity} n^2 / 2^n.",
                answer="6",
                difficulty="medium",
                category="calculus",
            ),
            Problem(
                id="math_004",
                text="How many ways can you tile a 2×10 grid with 1×2 dominoes?",
                answer="89",
                difficulty="medium",
                category="combinatorics",
            ),
            Problem(
                id="math_005",
                text="Find the remainder when 2^100 is divided by 101.",
                answer="1",
                difficulty="medium",
                category="number_theory",
            ),
            Problem(
                id="math_006",
                text="Let a, b, c be positive reals with a + b + c = 1. Find the minimum value of (1/a - 1)(1/b - 1)(1/c - 1).",
                answer="8",
                difficulty="hard",
                category="algebra",
            ),
            Problem(
                id="math_007",
                text="Compute the integral of ln(x)/(1+x^2) from 0 to infinity.",
                answer="0",
                difficulty="hard",
                category="calculus",
            ),
            Problem(
                id="math_008",
                text="Find the last two digits of 7^2025.",
                answer="07",
                difficulty="medium",
                category="number_theory",
            ),
            Problem(
                id="math_009",
                text="In how many ways can 8 non-attacking rooks be placed on an 8×8 chessboard?",
                answer="40320",
                difficulty="easy",
                category="combinatorics",
            ),
            Problem(
                id="math_010",
                text="Find the value of x if log_2(x) + log_4(x) + log_8(x) = 11.",
                answer="64",
                difficulty="easy",
                category="algebra",
            ),
            Problem(
                id="math_011",
                text="Evaluate the determinant of the 3×3 matrix [[1,2,3],[4,5,6],[7,8,9]].",
                answer="0",
                difficulty="easy",
                category="algebra",
            ),
            Problem(
                id="math_012",
                text="Find the number of integer solutions to x^2 + y^2 <= 25.",
                answer="81",
                difficulty="medium",
                category="number_theory",
            ),
            Problem(
                id="math_013",
                text="Compute the sum: C(10,0) + C(10,1) + C(10,2) + ... + C(10,10).",
                answer="1024",
                difficulty="easy",
                category="combinatorics",
            ),
            Problem(
                id="math_014",
                text="Find the coefficient of x^5 in the expansion of (1 + x + x^2)^6.",
                answer="246",
                difficulty="hard",
                category="combinatorics",
            ),
            Problem(
                id="math_015",
                text="If p(x) = x^4 - 4x^3 + 6x^2 - 4x + 1, find p(2025).",
                answer="2024^4",
                difficulty="medium",
                category="algebra",
                metadata={"note": "Recognize as (x-1)^4"},
            ),
        ]

        if self.difficulty_filter:
            problems = [p for p in problems if p.difficulty == self.difficulty_filter]

        return problems

    def extract_answer(self, response: str) -> str:
        """Extract answer from \\boxed{} or last numerical value."""
        # Try \boxed{} first
        boxed_match = re.findall(r"\\boxed\{([^}]+)\}", response)
        if boxed_match:
            return boxed_match[-1].strip()

        # Try "the answer is" pattern
        answer_match = re.search(
            r"(?:the\s+)?(?:final\s+)?answer\s+is[:\s]*([^\n.,]+)", response, re.IGNORECASE
        )
        if answer_match:
            return answer_match.group(1).strip()

        # Fall back to last number in response
        numbers = re.findall(r"-?\d+(?:\.\d+)?", response)
        if numbers:
            return numbers[-1]

        return ""

    def check_answer(self, extracted: str, expected: str) -> bool:
        """Check if extracted answer matches expected, with numeric tolerance."""
        if not extracted:
            return False

        # Normalize whitespace
        extracted = extracted.strip()
        expected = expected.strip()

        # Direct string match
        if extracted == expected:
            return True

        # Try numeric comparison
        try:
            ext_val = float(extracted.replace(",", ""))
            exp_val = float(expected.replace(",", ""))
            return abs(ext_val - exp_val) < 1e-6
        except (ValueError, TypeError):
            pass

        # Normalize common math notation
        extracted_norm = extracted.lower().replace(" ", "").replace("^", "**")
        expected_norm = expected.lower().replace(" ", "").replace("^", "**")

        return extracted_norm == expected_norm
