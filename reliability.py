"""
Reliability Engine (future extension, PRD section 22).

Assigns weights to models based on historical accuracy / trust signals.
Reliability influences CONSENSUS weighting only — it must never be used
to declare a claim factually true. Truth is out of scope for CONSENSUS.
"""
from typing import Dict


class ReliabilityEngine:
    def __init__(self, default_weight: float = 0.7):
        self.default_weight = default_weight
        self._weights: Dict[str, float] = {}

    def set_weight(self, model: str, weight: float) -> None:
        if not 0.0 <= weight <= 1.0:
            raise ValueError("weight must be between 0 and 1")
        self._weights[model] = weight

    def get_weight(self, model: str) -> float:
        return self._weights.get(model, self.default_weight)

    def weighted_agreement_score(self, agreeing_models: list) -> float:
        """Sum of reliability weights for models that agree on a claim.
        NOT a truth score — purely a weighting for consensus strength."""
        return sum(self.get_weight(m) for m in agreeing_models)
