# MiMo-Bench

[![CI](https://github.com/0xHenz/mimo-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/0xHenz/mimo-bench/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![PyPI version](https://img.shields.io/badge/pypi-v0.3.1-orange.svg)](https://pypi.org/project/mimo-bench/)

**Open-source benchmark suite for evaluating LLM reasoning capabilities across math, code, and logic tasks.**

MiMo-Bench provides a standardized evaluation framework for comparing language model reasoning performance, with a focus on Xiaomi's [MiMo-7B-RL](https://huggingface.co/XiaomiMiMo/MiMo-7B-RL) and other reasoning-optimized models.

---

## Benchmark Results (7B Class Models)

| Model | Math | Code | Logic | Reasoning | Overall |
|-------|------|------|-------|-----------|---------|
| **MiMo-7B-RL** | **86.7%** | **83.3%** | **83.3%** | **86.7%** | **85.2%** |
| DeepSeek-R1-Distill-7B | 80.0% | 75.0% | 75.0% | 80.0% | 77.8% |
| Qwen2.5-7B-Instruct | 73.3% | 75.0% | 75.0% | 80.0% | 75.9% |
| Llama-3.1-8B-Instruct | 66.7% | 66.7% | 66.7% | 73.3% | 68.5% |

> MiMo-7B-RL demonstrates strong reasoning capabilities, outperforming other 7B-class models across all four benchmark categories. Its reinforcement learning training approach yields particularly notable gains in mathematical and chain-of-thought reasoning tasks.

## Features

- **Four reasoning dimensions**: Math, Code, Logic, and General Reasoning benchmarks
- **Multiple backends**: Local inference (Transformers, vLLM) and API-based evaluation
- **Comprehensive metrics**: Accuracy, pass@k, bootstrap confidence intervals, Elo ratings
- **Extensible design**: Easy to add new benchmarks, problems, and model runners
- **CLI and Python API**: Use from command line or integrate into your evaluation pipeline
- **Reproducible**: Deterministic evaluation with configurable seeds

## Installation

```bash
# Basic installation
pip install mimo-bench

# With local model support (GPU required)
pip install mimo-bench[local]

# With visualization support
pip install mimo-bench[viz]

# Development installation
git clone https://github.com/0xHenz/mimo-bench.git
cd mimo-bench
pip install -e ".[dev]"
```

## Quick Start

### Command Line

```bash
# Run all benchmarks against a model via API
mimo-bench run --model XiaomiMiMo/MiMo-7B-RL --backend local-vllm

# Run specific benchmark
mimo-bench run --model gpt-4o-mini --benchmark math --backend api

# Generate comparison report
mimo-bench report results/*.json --format markdown

# Compare two models
mimo-bench compare results/mimo_7b.json results/qwen_7b.json
```

### Python API

```python
from mimo_bench import MathBenchmark, CodeBenchmark, APIRunner

# Set up runner (works with any OpenAI-compatible API)
runner = APIRunner(
    model_name="XiaomiMiMo/MiMo-7B-RL",
    api_base="http://localhost:8000/v1",  # vLLM server
)

# Run math benchmark
math_bench = MathBenchmark()
results = math_bench.evaluate(runner)

print(f"Math Accuracy: {results.accuracy * 100:.1f}%")
print(f"Correct: {results.correct}/{results.total_problems}")
print(f"Avg Latency: {results.avg_latency_ms:.0f}ms")

# Save results
results.save("results/mimo_7b_math.json")
```

### Using with Local Models

```python
from mimo_bench import MathBenchmark, LocalRunner

# Load MiMo-7B locally with vLLM
runner = LocalRunner(
    model_name="XiaomiMiMo/MiMo-7B-RL",
    backend="vllm",
    dtype="bfloat16",
)

bench = MathBenchmark()
summary = bench.evaluate(runner)
```

## Configuration

Use YAML configs for reproducible multi-model evaluations:

```yaml
# configs/default.yaml
models:
  - name: "XiaomiMiMo/MiMo-7B-RL"
    backend: "local-vllm"
    display_name: "MiMo-7B-RL"

benchmarks:
  - name: "math"
    enabled: true
  - name: "code"
    enabled: true
  - name: "logic"
    enabled: true
  - name: "reasoning"
    enabled: true

output:
  dir: "results/"
  format: "json"
```

## Benchmark Categories

### Mathematical Reasoning
Competition-level math problems covering algebra, number theory, combinatorics, and calculus. Tests symbolic manipulation and multi-step mathematical proof.

### Code Reasoning
Algorithm analysis, complexity reasoning, data structure problems, and code output prediction. Tests computational thinking without requiring code execution.

### Logical Reasoning
Syllogisms, propositional logic, constraint satisfaction, and deductive puzzles. Tests formal logical inference and systematic reasoning.

### General Reasoning
Cognitive reflection tests, lateral thinking, pattern recognition, and multi-step word problems. Tests resistance to intuitive but incorrect answers.

## Project Structure

```
mimo-bench/
├── mimo_bench/
│   ├── benchmarks/       # Benchmark definitions
│   ├── runners/          # Model inference backends
│   ├── utils/            # Metrics and visualization
│   └── cli.py            # Command-line interface
├── tests/                # Test suite
├── configs/              # Evaluation configurations
├── results/              # Sample results
├── docs/                 # Documentation
└── pyproject.toml        # Package configuration
```

## Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

Areas where we'd especially appreciate help:
- Adding more benchmark problems
- Supporting additional model backends
- Improving answer extraction heuristics
- Adding new benchmark categories (science, commonsense, etc.)

## Citation

If you use MiMo-Bench in your research, please cite:

```bibtex
@software{mimo_bench_2025,
  title={MiMo-Bench: Open-Source Benchmark Suite for LLM Reasoning Evaluation},
  author={MiMo-Bench Contributors},
  year={2025},
  url={https://github.com/0xHenz/mimo-bench}
}
```

## License

MIT License. See [LICENSE](LICENSE) for details.
