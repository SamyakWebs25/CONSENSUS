"""
MockModel — returns a fixed, pre-scripted answer. Used by tests and the
benchmark so CONSENSUS's reasoning engine can be exercised without any
external API keys or network calls.
"""
from models.model import Model
from models.base import ModelResponse


class MockModel(Model):
    def __init__(self, name: str, fixed_answer: str):
        self.name = name
        self.fixed_answer = fixed_answer

    def ask(self, question: str) -> ModelResponse:
        return ModelResponse(model=self.name, answer=self.fixed_answer)
