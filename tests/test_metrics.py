"""Tests for metrics utilities."""

import pytest

from mimo_bench.utils.metrics import (
    calculate_accuracy,
    calculate_pass_at_k,
    bootstrap_confidence_interval,
    compare_models,
    calculate_accuracy_by_category,
    elo_rating,
)


class TestAccuracy:
    def test_perfect_accuracy(self):
        results = [{"is_correct": True}] * 10
        assert calculate_accuracy(results) == 1.0

    def test_zero_accuracy(self):
        results = [{"is_correct": False}] * 10
        assert calculate_accuracy(results) == 0.0

    def test_partial_accuracy(self):
        results = [{"is_correct": True}] * 7 + [{"is_correct": False}] * 3
        assert abs(calculate_accuracy(results) - 0.7) < 1e-6

    def test_empty_results(self):
        assert calculate_accuracy([]) == 0.0


class TestPassAtK:
    def test_all_correct(self):
        assert calculate_pass_at_k(10, 10, 1) == 1.0

    def test_none_correct(self):
        assert calculate_pass_at_k(10, 0, 1) == 0.0

    def test_half_correct_k1(self):
        result = calculate_pass_at_k(10, 5, 1)
        assert 0.4 < result < 0.6

    def test_high_k(self):
        # With k=5 and 5/10 correct, very likely to get at least one
        result = calculate_pass_at_k(10, 5, 5)
        assert result > 0.95


class TestBootstrap:
    def test_perfect_results(self):
        results = [True] * 100
        mean, lower, upper = bootstrap_confidence_interval(results)
        assert mean == 1.0
        assert lower == 1.0
        assert upper == 1.0

    def test_mixed_results(self):
        results = [True] * 70 + [False] * 30
        mean, lower, upper = bootstrap_confidence_interval(results)
        assert 0.65 < mean < 0.75
        assert lower < mean
        assert upper > mean

    def test_empty_results(self):
        mean, lower, upper = bootstrap_confidence_interval([])
        assert mean == 0.0


class TestCompareModels:
    def test_basic_comparison(self):
        results_a = [
            {"problem_id": "p1", "is_correct": True},
            {"problem_id": "p2", "is_correct": True},
            {"problem_id": "p3", "is_correct": False},
        ]
        results_b = [
            {"problem_id": "p1", "is_correct": True},
            {"problem_id": "p2", "is_correct": False},
            {"problem_id": "p3", "is_correct": True},
        ]

        comp = compare_models(results_a, results_b, "A", "B")
        assert comp["a_wins"] == 1
        assert comp["b_wins"] == 1
        assert comp["ties"] == 1


class TestByCategory:
    def test_category_breakdown(self):
        results = [
            {"is_correct": True, "category": "algebra"},
            {"is_correct": False, "category": "algebra"},
            {"is_correct": True, "category": "geometry"},
            {"is_correct": True, "category": "geometry"},
        ]
        breakdown = calculate_accuracy_by_category(results)
        assert abs(breakdown["algebra"] - 0.5) < 1e-6
        assert abs(breakdown["geometry"] - 1.0) < 1e-6
