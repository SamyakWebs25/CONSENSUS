"""Collects responses from a set of registered Models for a question."""
from typing import List
from models.model import Model


class ModelManager:
    def __init__(self):
        self._models: List[Model] = []

    def register(self, model: Model) -> None:
        self._models.append(model)

    def collect(self, question: str) -> List[dict]:
        return [m.ask(question).to_dict() for m in self._models]
