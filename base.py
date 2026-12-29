"""Base data structures for representing model responses."""
from dataclasses import dataclass


@dataclass
class ModelResponse:
    model: str
    answer: str

    def to_dict(self) -> dict:
        return {"model": self.model, "answer": self.answer}
