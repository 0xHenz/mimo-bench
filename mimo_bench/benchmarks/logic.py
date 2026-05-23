"""Logical reasoning and deduction benchmark."""

from __future__ import annotations

import re
from typing import Any

from mimo_bench.benchmarks.base import BaseBenchmark, Problem


class LogicBenchmark(BaseBenchmark):
    """Benchmark for logical reasoning and deduction tasks.

    Tests syllogistic reasoning, propositional logic, constraint satisfaction,
    and common-sense logical inference.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(name="logic_reasoning", config=config)

    def load_problems(self) -> list[Problem]:
        """Load logic reasoning problems."""
        problems = [
            Problem(
                id="logic_001",
                text="All roses are flowers. Some flowers fade quickly. Can we conclude that some roses fade quickly?",
                answer="no",
                difficulty="easy",
                category="syllogism",
            ),
            Problem(
                id="logic_002",
                text="If it rains, the ground is wet. The ground is not wet. What can we conclude?",
                answer="it does not rain",
                difficulty="easy",
                category="modus_tollens",
            ),
            Problem(
                id="logic_003",
                text="Alice, Bob, and Carol each have a different pet: cat, dog, fish. Alice doesn't have the cat. Bob doesn't have the dog or the fish. What pet does Carol have?",
                answer="cat",
                difficulty="medium",
                category="constraint_satisfaction",
            ),
            Problem(
                id="logic_004",
                text="In a room of 5 people, everyone shakes hands with everyone else exactly once. How many handshakes occur?",
                answer="10",
                difficulty="easy",
                category="combinatorial_logic",
            ),
            Problem(
                id="logic_005",
                text="A says 'B is a liar.' B says 'C is a liar.' C says 'A and B are both liars.' If exactly one person is telling the truth, who is it?",
                answer="B",
                difficulty="hard",
                category="knights_knaves",
            ),
            Problem(
                id="logic_006",
                text="If P → Q and Q → R are both true, and R is false, what can we determine about P?",
                answer="P is false",
                difficulty="easy",
                category="propositional",
            ),
            Problem(
                id="logic_007",
                text="Five houses in a row are painted different colors. The red house is to the left of the blue house. The green house is between the red and yellow houses. The white house is at the far right. What position (1-5, left to right) is the green house?",
                answer="2",
                difficulty="medium",
                category="constraint_satisfaction",
            ),
            Problem(
                id="logic_008",
                text="A farmer needs to cross a river with a wolf, a goat, and a cabbage. The boat holds the farmer and one item. The wolf eats the goat if left alone, the goat eats the cabbage if left alone. What is the minimum number of crossings needed?",
                answer="7",
                difficulty="medium",
                category="planning",
            ),
            Problem(
                id="logic_009",
                text="In a tournament with 8 teams where every team plays every other team exactly once, how many games are played in total?",
                answer="28",
                difficulty="easy",
                category="combinatorial_logic",
            ),
            Problem(
                id="logic_010",
                text="Three boxes are labeled 'Apples', 'Oranges', and 'Mixed'. All labels are wrong. You pick one fruit from the box labeled 'Mixed' and it's an apple. What does the box labeled 'Oranges' contain?",
                answer="mixed",
                difficulty="hard",
                category="deduction",
            ),
            Problem(
                id="logic_011",
                text="If no A are B, and all C are A, what is the relationship between B and C?",
                answer="no C are B",
                difficulty="medium",
                category="syllogism",
            ),
            Problem(
                id="logic_012",
                text="You have 12 coins, one is counterfeit (lighter or heavier). Using a balance scale, what is the minimum number of weighings needed to identify the counterfeit coin and determine if it's lighter or heavier?",
                answer="3",
                difficulty="hard",
                category="information_theory",
            ),
        ]

        return problems

    def extract_answer(self, response: str) -> str:
        """Extract answer from logic benchmark response."""
        # Try \boxed{} first
        boxed_match = re.findall(r"\\boxed\{([^}]+)\}", response)
        if boxed_match:
            return boxed_match[-1].strip().lower()

        # Try "answer is" pattern
        answer_match = re.search(
            r"(?:the\s+)?(?:final\s+)?answer\s+is[:\s]*([^\n.]+)", response, re.IGNORECASE
        )
        if answer_match:
            return answer_match.group(1).strip().lower()

        # Try "conclusion" pattern
        conclusion_match = re.search(
            r"(?:we\s+can\s+)?conclude[:\s]*([^\n.]+)", response, re.IGNORECASE
        )
        if conclusion_match:
            return conclusion_match.group(1).strip().lower()

        # Try yes/no extraction
        yn_match = re.search(r"\b(yes|no)\b", response.lower())
        if yn_match:
            return yn_match.group(1)

        # Try last number
        numbers = re.findall(r"\b\d+\b", response)
        if numbers:
            return numbers[-1]

        # Return last sentence as fallback
        sentences = [s.strip() for s in response.split(".") if s.strip()]
        if sentences:
            return sentences[-1].lower()

        return ""

    def check_answer(self, extracted: str, expected: str) -> bool:
        """Check logic answers with flexible matching."""
        if not extracted:
            return False

        extracted = extracted.strip().lower()
        expected = expected.strip().lower()

        if extracted == expected:
            return True

        # Numeric comparison
        try:
            return abs(float(extracted) - float(expected)) < 1e-6
        except (ValueError, TypeError):
            pass

        # Check if expected is contained in extracted
        if expected in extracted:
            return True

        # Handle yes/no variants
        yes_variants = {"yes", "true", "correct", "valid"}
        no_variants = {"no", "false", "incorrect", "invalid", "cannot"}

        if expected in yes_variants and extracted in yes_variants:
            return True
        if expected in no_variants and extracted in no_variants:
            return True

        return False
