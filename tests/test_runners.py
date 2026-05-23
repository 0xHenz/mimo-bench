"""Tests for model runners."""

import pytest
from unittest.mock import patch, MagicMock

from mimo_bench.runners.base import BaseRunner, GenerationResult
from mimo_bench.runners.api import APIRunner


class TestGenerationResult:
    def test_defaults(self):
        result = GenerationResult(text="hello")
        assert result.text == "hello"
        assert result.tokens_used == 0
        assert result.finish_reason == "stop"
        assert result.metadata == {}


class TestAPIRunner:
    def test_init(self):
        runner = APIRunner(model_name="gpt-4", api_base="http://localhost:8000/v1")
        assert runner.model_name == "gpt-4"
        assert runner.api_base == "http://localhost:8000/v1"

    @patch("mimo_bench.runners.api.requests.post")
    def test_generate_success(self, mock_post):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "The answer is 42"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 50},
            "model": "gpt-4",
        }
        mock_response.raise_for_status = MagicMock()
        mock_post.return_value = mock_response

        runner = APIRunner(model_name="gpt-4", api_key="test-key")
        result = runner.generate("What is 6*7?")

        assert result.text == "The answer is 42"
        assert result.tokens_used == 50

    @patch("mimo_bench.runners.api.requests.get")
    def test_is_available(self, mock_get):
        mock_get.return_value = MagicMock(status_code=200)
        runner = APIRunner(model_name="gpt-4", api_key="test-key")
        assert runner.is_available()
