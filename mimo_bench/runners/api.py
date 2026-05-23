"""API-based model runner for OpenAI-compatible endpoints."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import requests

from mimo_bench.runners.base import BaseRunner, GenerationResult

logger = logging.getLogger(__name__)


class APIRunner(BaseRunner):
    """Run models via OpenAI-compatible API endpoints.

    Supports OpenAI, Together AI, Fireworks, local vLLM servers,
    and any OpenAI-compatible API.

    Args:
        model_name: Model identifier for the API
        api_base: Base URL for the API (default: OpenAI)
        api_key: API key (or set via environment variable)
        api_key_env: Environment variable name for API key
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        timeout: Request timeout in seconds
        max_retries: Maximum number of retries on failure
    """

    def __init__(
        self,
        model_name: str,
        api_base: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        max_tokens: int = 2048,
        temperature: float = 0.0,
        timeout: int = 120,
        max_retries: int = 3,
        **kwargs: Any,
    ):
        super().__init__(model_name, **kwargs)
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key or os.environ.get(api_key_env, "")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries

    def generate(self, prompt: str, **kwargs) -> GenerationResult:
        """Generate response via API call."""
        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        temperature = kwargs.get("temperature", self.temperature)

        messages = [{"role": "user", "content": prompt}]

        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        url = f"{self.api_base}/chat/completions"

        for attempt in range(self.max_retries):
            try:
                response = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )

                if response.status_code == 429:
                    retry_after = int(response.headers.get("Retry-After", 2 ** attempt))
                    logger.warning(f"Rate limited, retrying in {retry_after}s...")
                    time.sleep(retry_after)
                    continue

                response.raise_for_status()
                data = response.json()

                choice = data["choices"][0]
                text = choice["message"]["content"]
                tokens_used = data.get("usage", {}).get("total_tokens", 0)
                finish_reason = choice.get("finish_reason", "stop")

                return GenerationResult(
                    text=text,
                    tokens_used=tokens_used,
                    finish_reason=finish_reason,
                    metadata={"model": data.get("model", self.model_name)},
                )

            except requests.exceptions.Timeout:
                logger.warning(f"Request timed out (attempt {attempt + 1}/{self.max_retries})")
                if attempt == self.max_retries - 1:
                    return GenerationResult(
                        text="[ERROR: Request timed out]",
                        tokens_used=0,
                        finish_reason="error",
                    )

            except requests.exceptions.RequestException as e:
                logger.error(f"API request failed: {e}")
                if attempt == self.max_retries - 1:
                    return GenerationResult(
                        text=f"[ERROR: {str(e)}]",
                        tokens_used=0,
                        finish_reason="error",
                    )
                time.sleep(2 ** attempt)

        return GenerationResult(text="[ERROR: Max retries exceeded]", tokens_used=0, finish_reason="error")

    def is_available(self) -> bool:
        """Check if the API endpoint is reachable."""
        try:
            response = requests.get(
                f"{self.api_base}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=10,
            )
            return response.status_code in (200, 401)  # 401 means endpoint exists
        except requests.exceptions.RequestException:
            return False
