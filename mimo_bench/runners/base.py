"""Base runner interface for model inference."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class GenerationResult:
    """Result from a model generation call."""

    text: str
    tokens_used: int = 0
    finish_reason: str = "stop"
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BaseRunner(ABC):
    """Abstract base class for model runners."""

    def __init__(self, model_name: str, **kwargs):
        self.model_name = model_name
        self.config = kwargs

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> GenerationResult:
        """Generate a response for the given prompt."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the runner backend is available."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model_name!r})"
