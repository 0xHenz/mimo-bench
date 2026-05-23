"""Code generation and reasoning benchmark."""

from __future__ import annotations

import re
import textwrap
from typing import Any

from mimo_bench.benchmarks.base import BaseBenchmark, Problem


class CodeBenchmark(BaseBenchmark):
    """Benchmark for code generation and algorithmic reasoning.

    Tests ability to write correct algorithms, debug code, and reason
    about computational complexity.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(name="code_reasoning", config=config)
        self.language = (config or {}).get("language", "python")

    def load_problems(self) -> list[Problem]:
        """Load code reasoning problems."""
        problems = [
            Problem(
                id="code_001",
                text="Write a Python function that finds the longest increasing subsequence in a list of integers. What is the length of the LIS for [10, 9, 2, 5, 3, 7, 101, 18]?",
                answer="4",
                difficulty="medium",
                category="dynamic_programming",
            ),
            Problem(
                id="code_002",
                text="What is the output of the following Python code?\n\ndef f(n, memo={}):\n    if n <= 1: return n\n    if n in memo: return memo[n]\n    memo[n] = f(n-1) + f(n-2)\n    return memo[n]\n\nprint(f(10))",
                answer="55",
                difficulty="easy",
                category="recursion",
            ),
            Problem(
                id="code_003",
                text="Given a binary tree where each node has value 1, and the tree has depth 5 (root at depth 0), how many nodes are in the complete binary tree?",
                answer="63",
                difficulty="easy",
                category="data_structures",
            ),
            Problem(
                id="code_004",
                text="What is the time complexity of finding the kth smallest element in a BST with n nodes? Express as O(?) where ? uses n and/or k. Give the worst case.",
                answer="O(n)",
                difficulty="medium",
                category="complexity",
            ),
            Problem(
                id="code_005",
                text=textwrap.dedent("""\
                    Consider this graph represented as an adjacency list:
                    {0: [1, 2], 1: [0, 3, 4], 2: [0, 4], 3: [1, 5], 4: [1, 2, 5], 5: [3, 4]}
                    What is the shortest path length (number of edges) from node 0 to node 5?"""),
                answer="3",
                difficulty="medium",
                category="graphs",
            ),
            Problem(
                id="code_006",
                text="How many comparisons does merge sort make in the worst case to sort an array of 8 elements? Give the exact number.",
                answer="17",
                difficulty="hard",
                category="sorting",
            ),
            Problem(
                id="code_007",
                text="What is the maximum number of elements that can be stored in a min-heap of height 3 (root at height 0)?",
                answer="15",
                difficulty="easy",
                category="data_structures",
            ),
            Problem(
                id="code_008",
                text=textwrap.dedent("""\
                    What does this function return for n=6?
                    
                    def mystery(n):
                        if n == 0: return 1
                        if n == 1: return 1
                        return mystery(n-1) + mystery(n-2) + mystery(n-3) if n >= 3 else mystery(n-1) + mystery(n-2)"""),
                answer="24",
                difficulty="medium",
                category="recursion",
                metadata={"note": "Tribonacci-like: 1,1,2,4,7,13,24"},
            ),
            Problem(
                id="code_009",
                text="In a hash table with 16 slots using linear probing, if 12 elements are inserted, what is the load factor?",
                answer="0.75",
                difficulty="easy",
                category="data_structures",
            ),
            Problem(
                id="code_010",
                text=textwrap.dedent("""\
                    Given the following Python code, what is printed?
                    
                    def solve(coins, amount):
                        dp = [float('inf')] * (amount + 1)
                        dp[0] = 0
                        for coin in coins:
                            for x in range(coin, amount + 1):
                                dp[x] = min(dp[x], dp[x - coin] + 1)
                        return dp[amount] if dp[amount] != float('inf') else -1
                    
                    print(solve([1, 5, 10, 25], 37))"""),
                answer="4",
                difficulty="medium",
                category="dynamic_programming",
            ),
            Problem(
                id="code_011",
                text="What is the maximum depth of recursion (number of stack frames including the initial call) when running quicksort on an already-sorted array of 7 elements, using the first element as pivot?",
                answer="7",
                difficulty="hard",
                category="sorting",
            ),
            Problem(
                id="code_012",
                text="How many distinct binary search trees can be formed with 5 distinct keys?",
                answer="42",
                difficulty="hard",
                category="data_structures",
            ),
        ]

        return problems

    def extract_answer(self, response: str) -> str:
        """Extract answer from code benchmark response."""
        # Try \boxed{} first
        boxed_match = re.findall(r"\\boxed\{([^}]+)\}", response)
        if boxed_match:
            return boxed_match[-1].strip()

        # Try "answer is" pattern
        answer_match = re.search(
            r"(?:the\s+)?(?:final\s+)?answer\s+is[:\s]*([^\n.,]+)", response, re.IGNORECASE
        )
        if answer_match:
            return answer_match.group(1).strip()

        # Try "output is" pattern
        output_match = re.search(
            r"(?:the\s+)?output\s+(?:is|will be)[:\s]*([^\n.,]+)", response, re.IGNORECASE
        )
        if output_match:
            return output_match.group(1).strip()

        # Try "returns" pattern
        returns_match = re.search(
            r"(?:returns?|result\s+is)[:\s]*([^\n.,]+)", response, re.IGNORECASE
        )
        if returns_match:
            return returns_match.group(1).strip()

        # Fall back to last number/expression
        numbers = re.findall(r"O\([^)]+\)|-?\d+(?:\.\d+)?", response)
        if numbers:
            return numbers[-1]

        return ""

    def check_answer(self, extracted: str, expected: str) -> bool:
        """Check code benchmark answers with flexibility for format differences."""
        if not extracted:
            return False

        extracted = extracted.strip()
        expected = expected.strip()

        if extracted == expected:
            return True

        # Numeric comparison
        try:
            return abs(float(extracted) - float(expected)) < 1e-6
        except (ValueError, TypeError):
            pass

        # Normalize O-notation
        ext_norm = re.sub(r"\s+", "", extracted.lower())
        exp_norm = re.sub(r"\s+", "", expected.lower())

        return ext_norm == exp_norm
