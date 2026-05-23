"""Command-line interface for MiMo-Bench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mimo_bench import __version__


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="mimo-bench",
        description="MiMo-Bench: Evaluate LLM reasoning capabilities",
    )
    parser.add_argument("--version", action="version", version=f"mimo-bench {__version__}")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run command
    run_parser = subparsers.add_parser("run", help="Run benchmarks")
    run_parser.add_argument(
        "--model", required=True, help="Model name or path"
    )
    run_parser.add_argument(
        "--benchmark",
        choices=["math", "code", "logic", "reasoning", "all"],
        default="all",
        help="Benchmark to run (default: all)",
    )
    run_parser.add_argument(
        "--backend",
        choices=["api", "local-transformers", "local-vllm"],
        default="api",
        help="Inference backend",
    )
    run_parser.add_argument("--api-base", help="API base URL")
    run_parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="API key env var")
    run_parser.add_argument("--max-problems", type=int, help="Limit number of problems")
    run_parser.add_argument("--output", "-o", help="Output file path")
    run_parser.add_argument("--config", help="Path to YAML config file")

    # Report command
    report_parser = subparsers.add_parser("report", help="Generate report from results")
    report_parser.add_argument("results", nargs="+", help="Result JSON files")
    report_parser.add_argument("--format", choices=["table", "markdown", "json"], default="table")
    report_parser.add_argument("--output", "-o", help="Output file path")

    # Compare command
    compare_parser = subparsers.add_parser("compare", help="Compare two model results")
    compare_parser.add_argument("result_a", help="First model results JSON")
    compare_parser.add_argument("result_b", help="Second model results JSON")

    args = parser.parse_args()

    if args.command == "run":
        _handle_run(args)
    elif args.command == "report":
        _handle_report(args)
    elif args.command == "compare":
        _handle_compare(args)
    else:
        parser.print_help()
        sys.exit(1)


def _handle_run(args):
    """Handle the run command."""
    from mimo_bench.benchmarks import MathBenchmark, CodeBenchmark, LogicBenchmark, ReasoningBenchmark
    from mimo_bench.runners import APIRunner, LocalRunner

    # Set up runner
    if args.backend == "api":
        runner = APIRunner(
            model_name=args.model,
            api_base=args.api_base or "https://api.openai.com/v1",
            api_key_env=args.api_key_env,
        )
    elif args.backend == "local-transformers":
        runner = LocalRunner(model_name=args.model, backend="transformers")
    else:
        runner = LocalRunner(model_name=args.model, backend="vllm")

    # Select benchmarks
    benchmark_map = {
        "math": MathBenchmark,
        "code": CodeBenchmark,
        "logic": LogicBenchmark,
        "reasoning": ReasoningBenchmark,
    }

    if args.benchmark == "all":
        benchmarks = [cls() for cls in benchmark_map.values()]
    else:
        benchmarks = [benchmark_map[args.benchmark]()]

    # Run benchmarks
    all_summaries = []
    for bench in benchmarks:
        print(f"Running {bench.name}...")
        summary = bench.evaluate(runner, max_problems=args.max_problems)
        all_summaries.append(summary)
        print(f"  Accuracy: {summary.accuracy * 100:.1f}% ({summary.correct}/{summary.total_problems})")

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results = [s.to_dict() for s in all_summaries]
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {output_path}")


def _handle_report(args):
    """Handle the report command."""
    from mimo_bench.utils.visualization import format_results_table, generate_markdown_report

    summaries = []
    for path in args.results:
        with open(path) as f:
            data = json.load(f)
            if isinstance(data, list):
                summaries.extend(data)
            else:
                summaries.append(data)

    if args.format == "table":
        print(format_results_table(summaries))
    elif args.format == "markdown":
        report = generate_markdown_report(summaries, output_path=args.output)
        if not args.output:
            print(report)
    else:
        output = json.dumps(summaries, indent=2)
        if args.output:
            Path(args.output).write_text(output)
        else:
            print(output)


def _handle_compare(args):
    """Handle the compare command."""
    from mimo_bench.utils.metrics import compare_models
    from mimo_bench.utils.visualization import format_comparison_table

    with open(args.result_a) as f:
        data_a = json.load(f)
    with open(args.result_b) as f:
        data_b = json.load(f)

    # Extract results lists
    results_a = data_a if isinstance(data_a, list) else data_a.get("results", [])
    results_b = data_b if isinstance(data_b, list) else data_b.get("results", [])

    comparison = compare_models(results_a, results_b)
    print(format_comparison_table(comparison))


if __name__ == "__main__":
    main()
