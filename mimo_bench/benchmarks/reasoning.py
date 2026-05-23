"""General reasoning and chain-of-thought benchmark."""

from __future__ import annotations

import re
from typing import Any

from mimo_bench.benchmarks.base import BaseBenchmark, Problem


class ReasoningBenchmark(BaseBenchmark):
    """Benchmark for general reasoning and chain-of-thought tasks.

    Tests multi-step reasoning, analogical thinking, causal inference,
    and abstract pattern recognition.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(name="general_reasoning", config=config)

    def load_problems(self) -> list[Problem]:
        """Load general reasoning problems."""
        problems = [
            Problem(
                id="reason_001",
                text="A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in cents?",
                answer="5",
                difficulty="easy",
                category="cognitive_reflection",
            ),
            Problem(
                id="reason_002",
                text="If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it take 100 machines to make 100 widgets?",
                answer="5",
                difficulty="easy",
                category="cognitive_reflection",
            ),
            Problem(
                id="reason_003",
                text="A lily pad doubles in size every day. If it takes 48 days to cover the entire lake, how many days does it take to cover half the lake?",
                answer="47",
                difficulty="easy",
                category="cognitive_reflection",
            ),
            Problem(
                id="reason_004",
                text="You have two ropes. Each takes exactly 60 minutes to burn completely, but they burn at non-uniform rates. How can you measure exactly 45 minutes? Describe the method and confirm the time measured.",
                answer="45",
                difficulty="medium",
                category="lateral_thinking",
            ),
            Problem(
                id="reason_005",
                text="Three people check into a hotel room that costs $30. They each pay $10. The manager realizes the room is only $25 and gives $5 to the bellboy to return. The bellboy keeps $2 and gives $1 back to each person. Each person paid $9 (total $27), the bellboy has $2. That's $29. Where is the missing dollar?",
                answer="there is no missing dollar",
                difficulty="medium",
                category="fallacy_detection",
            ),
            Problem(
                id="reason_006",
                text="What is the next number in the sequence: 1, 1, 2, 3, 5, 8, 13, 21, ?",
                answer="34",
                difficulty="easy",
                category="pattern_recognition",
            ),
            Problem(
                id="reason_007",
                text="A train leaves Station A at 9:00 AM traveling at 60 mph toward Station B. Another train leaves Station B at 10:00 AM traveling at 80 mph toward Station A. The stations are 280 miles apart. At what time do the trains meet?",
                answer="11:34",
                difficulty="medium",
                category="multi_step",
                metadata={"note": "After 10AM: 60+80=140mph, remaining=220mi, t=220/140≈1.571hr≈1h34m"},
            ),
            Problem(
                id="reason_008",
                text="You have 3 boxes. One contains only apples, one contains only oranges, and one contains both. The boxes are labeled incorrectly. You can pick one fruit from one box. From which labeled box should you pick to determine all contents?",
                answer="both",
                difficulty="medium",
                category="deduction",
                metadata={"note": "Pick from 'Both' box - since label is wrong, it has only one type"},
            ),
            Problem(
                id="reason_009",
                text="If APPLE = 50, BANANA = 42, what does CHERRY equal? (A=1, B=2, ... Z=26, sum the letters)",
                answer="70",
                difficulty="easy",
                category="pattern_recognition",
            ),
            Problem(
                id="reason_010",
                text="A clock shows 3:15. What is the angle between the hour and minute hands?",
                answer="7.5",
                difficulty="medium",
                category="spatial_reasoning",
            ),
            Problem(
                id="reason_011",
                text="You're in a race and pass the person in 2nd place. What place are you now in?",
                answer="2nd",
                difficulty="easy",
                category="cognitive_reflection",
            ),
            Problem(
                id="reason_012",
                text="A farmer has 17 sheep. All but 9 die. How many sheep does the farmer have left?",
                answer="9",
                difficulty="easy",
                category="cognitive_reflection",
            ),
            Problem(
                id="reason_013",
                text="Two fathers and two sons go fishing. They each catch one fish. They bring home exactly 3 fish. How is this possible?",
                answer="grandfather father son",
                difficulty="medium",
                category="lateral_thinking",
                metadata={"note": "Three generations: grandfather, father, son"},
            ),
            Problem(
                id="reason_014",
                text="If you rearrange the letters 'CIFAIPC', you get the name of a(n): ocean, country, city, or animal?",
                answer="ocean",
                difficulty="easy",
                category="wordplay",
                metadata={"note": "PACIFIC"},
            ),
            Problem(
                id="reason_015",
                text="A cube is painted red on all faces, then cut into 27 equal smaller cubes. How many small cubes have exactly two red faces?",
                answer="12",
                difficulty="medium",
                category="spatial_reasoning",
            ),
        ]

        return problems

    def extract_answer(self, response: str) -> str:
        """Extract answer from reasoning response."""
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

        # Try number extraction for numeric answers
        numbers = re.findall(r"-?\d+(?:\.\d+)?", response)
        if numbers:
            return numbers[-1]

        return ""

    def check_answer(self, extracted: str, expected: str) -> bool:
        """Check reasoning answers with flexible matching."""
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

        # Check containment
        if expected in extracted or extracted in expected:
            return True

        # Handle ordinal variants
        ordinal_map = {"1st": "1", "2nd": "2", "3rd": "3", "first": "1", "second": "2", "third": "3"}
        ext_norm = ordinal_map.get(extracted, extracted)
        exp_norm = ordinal_map.get(expected, expected)
        if ext_norm == exp_norm:
            return True

        return False
