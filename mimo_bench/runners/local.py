"""Local model runner using HuggingFace Transformers or vLLM."""

from __future__ import annotations

import logging
from typing import Any

from mimo_bench.runners.base import BaseRunner, GenerationResult

logger = logging.getLogger(__name__)


class LocalRunner(BaseRunner):
    """Run models locally using HuggingFace Transformers or vLLM.

    Supports loading models from HuggingFace Hub and running inference
    with configurable generation parameters.

    Args:
        model_name: HuggingFace model ID (e.g., 'XiaomiMiMo/MiMo-7B-RL')
        backend: 'transformers' or 'vllm'
        device: Device to use ('cuda', 'cpu', 'auto')
        max_new_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        dtype: Model dtype ('float16', 'bfloat16', 'auto')
    """

    def __init__(
        self,
        model_name: str,
        backend: str = "transformers",
        device: str = "auto",
        max_new_tokens: int = 2048,
        temperature: float = 0.0,
        dtype: str = "auto",
        **kwargs: Any,
    ):
        super().__init__(model_name, **kwargs)
        self.backend = backend
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.dtype = dtype
        self._model = None
        self._tokenizer = None

    def _load_transformers(self) -> None:
        """Load model using HuggingFace Transformers."""
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch

            dtype_map = {
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
                "auto": "auto",
            }
            torch_dtype = dtype_map.get(self.dtype, "auto")

            logger.info(f"Loading tokenizer: {self.model_name}")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True
            )

            logger.info(f"Loading model: {self.model_name}")
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch_dtype,
                device_map=self.device,
                trust_remote_code=True,
            )
            self._model.eval()
        except ImportError as e:
            raise RuntimeError(
                "transformers backend requires: pip install transformers torch accelerate"
            ) from e

    def _load_vllm(self) -> None:
        """Load model using vLLM for optimized inference."""
        try:
            from vllm import LLM

            logger.info(f"Loading model with vLLM: {self.model_name}")
            self._model = LLM(
                model=self.model_name,
                dtype=self.dtype if self.dtype != "auto" else "half",
                trust_remote_code=True,
            )
        except ImportError as e:
            raise RuntimeError("vllm backend requires: pip install vllm") from e

    def _ensure_loaded(self) -> None:
        """Ensure model is loaded."""
        if self._model is not None:
            return

        if self.backend == "vllm":
            self._load_vllm()
        else:
            self._load_transformers()

    def generate(self, prompt: str, **kwargs) -> GenerationResult:
        """Generate response using local model."""
        self._ensure_loaded()

        max_tokens = kwargs.get("max_new_tokens", self.max_new_tokens)
        temperature = kwargs.get("temperature", self.temperature)

        if self.backend == "vllm":
            return self._generate_vllm(prompt, max_tokens, temperature)
        else:
            return self._generate_transformers(prompt, max_tokens, temperature)

    def _generate_transformers(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> GenerationResult:
        """Generate using transformers pipeline."""
        import torch

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        input_len = inputs["input_ids"].shape[1]

        gen_kwargs = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self._tokenizer.eos_token_id,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature

        with torch.no_grad():
            outputs = self._model.generate(**inputs, **gen_kwargs)

        new_tokens = outputs[0][input_len:]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        tokens_used = len(new_tokens)

        return GenerationResult(text=text, tokens_used=tokens_used)

    def _generate_vllm(
        self, prompt: str, max_tokens: int, temperature: float
    ) -> GenerationResult:
        """Generate using vLLM."""
        from vllm import SamplingParams

        params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature if temperature > 0 else 0.0,
        )

        outputs = self._model.generate([prompt], params)
        result = outputs[0].outputs[0]

        return GenerationResult(
            text=result.text,
            tokens_used=len(result.token_ids),
            finish_reason=result.finish_reason or "stop",
        )

    def is_available(self) -> bool:
        """Check if local inference is available."""
        try:
            if self.backend == "vllm":
                import vllm  # noqa: F401
            else:
                import transformers  # noqa: F401
                import torch  # noqa: F401
            return True
        except ImportError:
            return False
