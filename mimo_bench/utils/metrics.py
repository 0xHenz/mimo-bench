"""Metrics calculation for benchmark evaluation."""

from __future__ import annotations

import math
import random
from typing import Any


def calculate_accuracy(results: list[dict[str, Any]]) -> float:
    """Calculate overall accuracy from a list of results.

    Args:
        results: List of result dicts with 'is_correct' field.

    Returns:
        Accuracy as a float between 0 and 1.
    """
    if not results:
        return 0.0
    correct = sum(1 for r in results if r.get("is_correct", False))
    return correct / len(results)


def calculate_accuracy_by_category(results: list[dict[str, Any]]) -> dict[str, float]:
    """Calculate accuracy broken down by category.

    Args:
        results: List of result dicts with 'is_correct' and 'category' fields.

    Returns:
        Dict mapping category name to accuracy.
    """
    categories: dict[str, list[bool]] = {}
    for r in results:
        cat = r.get("category", "unknown")
        categories.setdefault(cat, []).append(r.get("is_correct", False))

    return {cat: sum(vals) / len(vals) for cat, vals in categories.items()}


def calculate_accuracy_by_difficulty(results: list[dict[str, Any]]) -> dict[str, float]:
    """Calculate accuracy broken down by difficulty level.

    Args:
        results: List of result dicts with 'is_correct' and 'difficulty' fields.

    Returns:
        Dict mapping difficulty to accuracy.
    """
    difficulties: dict[str, list[bool]] = {}
    for r in results:
        diff = r.get("difficulty", "unknown")
        difficulties.setdefault(diff, []).append(r.get("is_correct", False))

    return {diff: sum(vals) / len(vals) for diff, vals in difficulties.items()}


def calculate_pass_at_k(n: int, c: int, k: int) -> float:
    """Calculate pass@k metric.

    Estimates the probability that at least one of k samples passes,
    given n total samples with c correct ones.

    Uses the unbiased estimator from the Codex paper:
    pass@k = 1 - C(n-c, k) / C(n, k)

    Args:
        n: Total number of samples generated.
        c: Number of correct samples.
        k: Number of samples to consider.

    Returns:
        pass@k probability.
    """
    if n - c < k:
        return 1.0
    return 1.0 - math.prod(range(n - c - k + 1, n - c + 1)) / math.prod(range(n - k + 1, n + 1))


def bootstrap_confidence_interval(
    results: list[bool],
    confidence: float = 0.95,
    n_bootstrap: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Calculate bootstrap confidence interval for accuracy.

    Args:
        results: List of boolean correctness values.
        confidence: Confidence level (default 0.95 for 95% CI).
        n_bootstrap: Number of bootstrap samples.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (mean_accuracy, lower_bound, upper_bound).
    """
    if not results:
        return 0.0, 0.0, 0.0

    rng = random.Random(seed)
    n = len(results)
    accuracies = []

    for _ in range(n_bootstrap):
        sample = [rng.choice(results) for _ in range(n)]
        accuracies.append(sum(sample) / n)

    accuracies.sort()
    alpha = 1 - confidence
    lower_idx = int(alpha / 2 * n_bootstrap)
    upper_idx = int((1 - alpha / 2) * n_bootstrap)

    mean_acc = sum(results) / n
    return mean_acc, accuracies[lower_idx], accuracies[upper_idx]


def compare_models(
    results_a: list[dict[str, Any]],
    results_b: list[dict[str, Any]],
    model_a_name: str = "Model A",
    model_b_name: str = "Model B",
) -> dict[str, Any]:
    """Compare two models' performance on the same benchmark.

    Args:
        results_a: Results from model A.
        results_b: Results from model B.
        model_a_name: Display name for model A.
        model_b_name: Display name for model B.

    Returns:
        Comparison dict with accuracy, win/loss counts, and per-category breakdown.
    """
    acc_a = calculate_accuracy(results_a)
    acc_b = calculate_accuracy(results_b)

    # Build lookup for problem-level comparison
    a_by_id = {r["problem_id"]: r["is_correct"] for r in results_a if "problem_id" in r}
    b_by_id = {r["problem_id"]: r["is_correct"] for r in results_b if "problem_id" in r}

    common_ids = set(a_by_id.keys()) & set(b_by_id.keys())

    a_wins = sum(1 for pid in common_ids if a_by_id[pid] and not b_by_id[pid])
    b_wins = sum(1 for pid in common_ids if b_by_id[pid] and not a_by_id[pid])
    ties = sum(1 for pid in common_ids if a_by_id[pid] == b_by_id[pid])

    return {
        "model_a": model_a_name,
        "model_b": model_b_name,
        "accuracy_a": acc_a,
        "accuracy_b": acc_b,
        "accuracy_diff": acc_a - acc_b,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "ties": ties,
        "total_compared": len(common_ids),
    }


def elo_rating(
    results: dict[str, list[dict[str, Any]]],
    k_factor: float = 32.0,
    initial_rating: float = 1500.0,
) -> dict[str, float]:
    """Calculate Elo ratings for multiple models based on head-to-head results.

    Args:
        results: Dict mapping model name to list of result dicts.
        k_factor: Elo K-factor for rating updates.
        initial_rating: Starting rating for all models.

    Returns:
        Dict mapping model name to Elo rating.
    """
    models = list(results.keys())
    ratings = {m: initial_rating for m in models}

    # Compare all pairs on common problems
    for i, model_a in enumerate(models):
        for model_b in models[i + 1:]:
            a_by_id = {r["problem_id"]: r["is_correct"] for r in results[model_a]}
            b_by_id = {r["problem_id"]: r["is_correct"] for r in results[model_b]}
            common = set(a_by_id.keys()) & set(b_by_id.keys())

            if not common:
                continue

            a_score = sum(1 for pid in common if a_by_id[pid] and not b_by_id[pid])
            b_score = sum(1 for pid in common if b_by_id[pid] and not a_by_id[pid])
            total = a_score + b_score

            if total == 0:
                continue

            actual_a = a_score / total
            expected_a = 1 / (1 + 10 ** ((ratings[model_b] - ratings[model_a]) / 400))

            ratings[model_a] += k_factor * (actual_a - expected_a)
            ratings[model_b] += k_factor * ((1 - actual_a) - (1 - expected_a))

    return ratings
