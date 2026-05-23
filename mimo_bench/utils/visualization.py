"""Visualization utilities for benchmark results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def format_results_table(summaries: list[dict[str, Any]], sort_by: str = "accuracy") -> str:
    """Format benchmark results as an ASCII table.

    Args:
        summaries: List of BenchmarkSummary dicts.
        sort_by: Column to sort by (accuracy, latency, model_name).

    Returns:
        Formatted ASCII table string.
    """
    if not summaries:
        return "No results to display."

    # Sort results
    reverse = sort_by != "model_name"
    summaries = sorted(summaries, key=lambda x: x.get(sort_by, 0), reverse=reverse)

    # Build table
    headers = ["Model", "Benchmark", "Accuracy", "Correct", "Avg Latency", "Tokens"]
    rows = []

    for s in summaries:
        rows.append([
            s.get("model_name", "unknown"),
            s.get("benchmark_name", "unknown"),
            f"{s.get('accuracy', 0) * 100:.1f}%",
            f"{s.get('correct', 0)}/{s.get('total_problems', 0)}",
            f"{s.get('avg_latency_ms', 0):.0f}ms",
            str(s.get("total_tokens", 0)),
        ])

    # Calculate column widths
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(cell))

    # Format
    sep = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"
    header_line = "|" + "|".join(f" {h:<{col_widths[i]}} " for i, h in enumerate(headers)) + "|"

    lines = [sep, header_line, sep]
    for row in rows:
        line = "|" + "|".join(f" {cell:<{col_widths[i]}} " for i, cell in enumerate(row)) + "|"
        lines.append(line)
    lines.append(sep)

    return "\n".join(lines)


def format_comparison_table(comparison: dict[str, Any]) -> str:
    """Format a model comparison as a readable string.

    Args:
        comparison: Output from compare_models().

    Returns:
        Formatted comparison string.
    """
    lines = [
        f"Model Comparison: {comparison['model_a']} vs {comparison['model_b']}",
        "=" * 60,
        f"  {comparison['model_a']}: {comparison['accuracy_a'] * 100:.1f}%",
        f"  {comparison['model_b']}: {comparison['accuracy_b'] * 100:.1f}%",
        f"  Difference: {comparison['accuracy_diff'] * 100:+.1f}%",
        "",
        f"  Head-to-head ({comparison['total_compared']} problems):",
        f"    {comparison['model_a']} wins: {comparison['a_wins']}",
        f"    {comparison['model_b']} wins: {comparison['b_wins']}",
        f"    Ties: {comparison['ties']}",
    ]
    return "\n".join(lines)


def generate_markdown_report(
    summaries: list[dict[str, Any]],
    output_path: str | Path | None = None,
) -> str:
    """Generate a Markdown report from benchmark results.

    Args:
        summaries: List of BenchmarkSummary dicts.
        output_path: Optional path to write the report.

    Returns:
        Markdown report string.
    """
    lines = [
        "# MiMo-Bench Results Report",
        "",
        f"**Models evaluated:** {len(set(s.get('model_name', '') for s in summaries))}",
        f"**Total evaluations:** {len(summaries)}",
        "",
        "## Results Summary",
        "",
        "| Model | Benchmark | Accuracy | Avg Latency |",
        "|-------|-----------|----------|-------------|",
    ]

    for s in sorted(summaries, key=lambda x: x.get("accuracy", 0), reverse=True):
        lines.append(
            f"| {s.get('model_name', 'unknown')} "
            f"| {s.get('benchmark_name', 'unknown')} "
            f"| {s.get('accuracy', 0) * 100:.1f}% "
            f"| {s.get('avg_latency_ms', 0):.0f}ms |"
        )

    lines.extend(["", "## Per-Difficulty Breakdown", ""])

    # Group by model
    models: dict[str, list] = {}
    for s in summaries:
        models.setdefault(s.get("model_name", "unknown"), []).append(s)

    for model_name, model_summaries in models.items():
        lines.append(f"### {model_name}")
        lines.append("")
        for s in model_summaries:
            lines.append(f"- **{s.get('benchmark_name', '')}**: {s.get('accuracy', 0) * 100:.1f}%")
        lines.append("")

    report = "\n".join(lines)

    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(report)

    return report


def load_results(path: str | Path) -> dict[str, Any]:
    """Load benchmark results from a JSON file.

    Args:
        path: Path to results JSON file.

    Returns:
        Parsed results dict.
    """
    with open(path) as f:
        return json.load(f)
