# Contributing to MiMo-Bench

Thank you for your interest in contributing to MiMo-Bench! This document provides guidelines and instructions for contributing.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/mimo-bench.git`
3. Create a virtual environment: `python -m venv venv && source venv/bin/activate`
4. Install in development mode: `pip install -e ".[dev]"`
5. Create a branch: `git checkout -b feature/your-feature-name`

## Development Setup

```bash
# Install all development dependencies
pip install -e ".[dev,viz]"

# Run tests
pytest tests/ -v

# Run linter
ruff check mimo_bench/ tests/

# Run type checker
mypy mimo_bench/ --ignore-missing-imports
```

## Adding New Benchmarks

To add a new benchmark category:

1. Create a new file in `mimo_bench/benchmarks/` (e.g., `science.py`)
2. Inherit from `BaseBenchmark` and implement:
   - `load_problems()` - Return a list of `Problem` instances
   - `extract_answer()` - Parse model output to extract the answer
   - `check_answer()` - Compare extracted answer to expected
3. Register the benchmark in `mimo_bench/benchmarks/__init__.py`
4. Add corresponding tests in `tests/`
5. Update the CLI in `mimo_bench/cli.py` if needed

## Adding New Problems

Problems should be:
- Clearly stated with unambiguous answers
- Categorized by difficulty (easy, medium, hard)
- Tagged with a category for analysis
- Verified for correctness

## Code Style

- We use `ruff` for linting and formatting
- Line length limit: 100 characters
- Type hints are required for all public functions
- Docstrings follow Google style

## Pull Request Process

1. Ensure all tests pass: `pytest tests/ -v`
2. Ensure linting passes: `ruff check .`
3. Update documentation if needed
4. Write a clear PR description explaining your changes
5. Link any related issues

## Reporting Issues

When reporting bugs, please include:
- Python version
- Operating system
- Steps to reproduce
- Expected vs actual behavior
- Full error traceback if applicable

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
