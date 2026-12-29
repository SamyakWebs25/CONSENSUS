"""
Abstract interface for an AI response source. Real integrations (OpenAI,
Anthropic, local LLMs, etc.) should subclass this. CONSENSUS's core
reasoning engine only ever consumes plain {"model": ..., "answer": ...}
dicts, so a Model's only job is to produce those.
"""
from abc import ABC, abstractmethod
from models.base import ModelResponse


class Model(ABC):
    name: str = "base-model"

    @abstractmethod
    def ask(self, question: str) -> ModelResponse:
        """Return this model's answer to `question`."""
        raise NotImplementedError
