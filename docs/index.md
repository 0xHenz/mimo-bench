# MiMo-Bench Documentation

## Overview

MiMo-Bench is an open-source benchmark suite designed to evaluate the reasoning capabilities of large language models, with a focus on Xiaomi's MiMo series. It provides standardized evaluation across four key reasoning dimensions:

- **Mathematical Reasoning** - Algebra, number theory, combinatorics, calculus
- **Code Reasoning** - Algorithm analysis, complexity, data structures
- **Logical Reasoning** - Deduction, constraint satisfaction, propositional logic
- **General Reasoning** - Multi-step inference, pattern recognition, cognitive reflection

## Architecture

```
mimo_bench/
├── benchmarks/       # Benchmark definitions and problems
│   ├── base.py       # BaseBenchmark abstract class
│   ├── math.py       # Mathematical reasoning
│   ├── code.py       # Code and algorithmic reasoning
│   ├── logic.py      # Logical deduction
│   └── reasoning.py  # General reasoning
├── runners/          # Model inference backends
│   ├── base.py       # BaseRunner interface
│   ├── local.py      # Local inference (Transformers/vLLM)
│   └── api.py        # API-based inference
├── utils/            # Utilities
│   ├── metrics.py    # Accuracy, pass@k, Elo, confidence intervals
│   └── visualization.py  # Result formatting and reports
└── cli.py            # Command-line interface
```

## Quick Start

### Installation

```bash
pip install mimo-bench

# For local model inference
pip install mimo-bench[local]

# For visualization
pip install mimo-bench[viz]
```

### Running Benchmarks

```bash
# Via API
mimo-bench run --model gpt-4o --benchmark all --backend api

# Via local model
mimo-bench run --model XiaomiMiMo/MiMo-7B-RL --backend local-vllm

# Generate report
mimo-bench report results/*.json --format markdown
```

### Python API

```python
from mimo_bench import MathBenchmark, APIRunner

runner = APIRunner(model_name="XiaomiMiMo/MiMo-7B-RL", api_base="http://localhost:8000/v1")
bench = MathBenchmark()
summary = bench.evaluate(runner)

print(f"Accuracy: {summary.accuracy * 100:.1f}%")
```

## Evaluation Methodology

Each problem is presented to the model with a standardized prompt asking for step-by-step reasoning with the final answer in `\\boxed{}` format. The evaluation pipeline:

1. Formats the problem into a prompt
2. Sends to the model runner
3. Extracts the answer using regex patterns
4. Compares against the ground truth
5. Records latency and token usage

## Metrics

- **Accuracy** - Fraction of correctly answered problems
- **Pass@k** - Probability of at least one correct answer in k samples
- **Bootstrap CI** - 95% confidence intervals via bootstrap resampling
- **Elo Rating** - Head-to-head model comparison ratings
- **Per-category breakdown** - Performance by problem type and difficulty
