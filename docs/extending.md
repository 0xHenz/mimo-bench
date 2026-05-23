# Extending MiMo-Bench

## Custom Benchmarks

Create a custom benchmark by subclassing `BaseBenchmark`:

```python
from mimo_bench.benchmarks.base import BaseBenchmark, Problem

class PhysicsBenchmark(BaseBenchmark):
    def __init__(self, config=None):
        super().__init__(name="physics", config=config)

    def load_problems(self):
        return [
            Problem(
                id="phys_001",
                text="A ball is thrown upward at 20 m/s. How high does it go? (g=10 m/s²)",
                answer="20",
                difficulty="easy",
                category="kinematics",
            ),
            # ... more problems
        ]

    def extract_answer(self, response):
        # Implement answer extraction logic
        import re
        match = re.findall(r"\\boxed\{([^}]+)\}", response)
        return match[-1] if match else ""

    def check_answer(self, extracted, expected):
        try:
            return abs(float(extracted) - float(expected)) < 0.1
        except ValueError:
            return extracted.strip() == expected.strip()
```

## Custom Runners

Implement a custom runner for different inference backends:

```python
from mimo_bench.runners.base import BaseRunner, GenerationResult

class CustomRunner(BaseRunner):
    def __init__(self, model_name, endpoint, **kwargs):
        super().__init__(model_name, **kwargs)
        self.endpoint = endpoint

    def generate(self, prompt, **kwargs):
        # Your inference logic here
        response = call_your_api(self.endpoint, prompt)
        return GenerationResult(
            text=response.text,
            tokens_used=response.usage,
        )

    def is_available(self):
        return check_endpoint(self.endpoint)
```

## Adding Problems from External Datasets

```python
import json
from mimo_bench.benchmarks.base import Problem

def load_from_jsonl(path):
    problems = []
    with open(path) as f:
        for line in f:
            data = json.loads(line)
            problems.append(Problem(
                id=data["id"],
                text=data["question"],
                answer=data["answer"],
                difficulty=data.get("difficulty", "medium"),
                category=data.get("category", ""),
            ))
    return problems
```
