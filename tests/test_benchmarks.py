"""Tests for math benchmark."""

import pytest

from mimo_bench.benchmarks.math import MathBenchmark


class TestMathBenchmark:
    def setup_method(self):
        self.bench = MathBenchmark()

    def test_load_problems(self):
        problems = self.bench.load_problems()
        assert len(problems) >= 10
        assert all(p.id.startswith("math_") for p in problems)
        assert all(p.answer for p in problems)

    def test_difficulty_filter(self):
        bench = MathBenchmark(config={"difficulty": "easy"})
        problems = bench.load_problems()
        assert all(p.difficulty == "easy" for p in problems)

    def test_extract_answer_boxed(self):
        response = "The answer is found by computing... \\boxed{42}"
        assert self.bench.extract_answer(response) == "42"

    def test_extract_answer_pattern(self):
        response = "After calculation, the final answer is 89."
        assert self.bench.extract_answer(response) == "89"

    def test_extract_answer_last_number(self):
        response = "We compute 5 + 3 = 8, then 8 * 2 = 16"
        assert self.bench.extract_answer(response) == "16"

    def test_check_answer_exact(self):
        assert self.bench.check_answer("42", "42")
        assert not self.bench.check_answer("41", "42")

    def test_check_answer_numeric(self):
        assert self.bench.check_answer("6.0", "6")
        assert self.bench.check_answer("1,024", "1024")

    def test_check_answer_empty(self):
        assert not self.bench.check_answer("", "42")


class TestCodeBenchmark:
    def setup_method(self):
        from mimo_bench.benchmarks.code import CodeBenchmark
        self.bench = CodeBenchmark()

    def test_load_problems(self):
        problems = self.bench.load_problems()
        assert len(problems) >= 10
        assert all(p.id.startswith("code_") for p in problems)

    def test_extract_answer(self):
        response = "The output is 55"
        assert self.bench.extract_answer(response) == "55"

    def test_check_answer_numeric(self):
        assert self.bench.check_answer("0.75", "0.75")
        assert self.bench.check_answer("4", "4")


class TestLogicBenchmark:
    def setup_method(self):
        from mimo_bench.benchmarks.logic import LogicBenchmark
        self.bench = LogicBenchmark()

    def test_load_problems(self):
        problems = self.bench.load_problems()
        assert len(problems) >= 10

    def test_extract_answer_yes_no(self):
        response = "Based on the premises, no, we cannot conclude that."
        assert self.bench.extract_answer(response) == "no"

    def test_check_answer_flexible(self):
        assert self.bench.check_answer("no", "no")
        assert self.bench.check_answer("false", "no")
        assert self.bench.check_answer("10", "10")


class TestReasoningBenchmark:
    def setup_method(self):
        from mimo_bench.benchmarks.reasoning import ReasoningBenchmark
        self.bench = ReasoningBenchmark()

    def test_load_problems(self):
        problems = self.bench.load_problems()
        assert len(problems) >= 10

    def test_cognitive_reflection(self):
        # Ball costs 5 cents
        response = "The ball costs \\boxed{5} cents."
        assert self.bench.extract_answer(response) == "5"
        assert self.bench.check_answer("5", "5")
