from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from concepts2048.mining.concept_miner import ConceptMiningResult


@dataclass
class CausalRecord:
    concept_index: int
    activation_effect: float
    input_effect: float
    passed: bool


@dataclass
class CausalValidationResult:
    records: List[CausalRecord]

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "records": [
                {
                    "concept_index": r.concept_index,
                    "activation_effect": r.activation_effect,
                    "input_effect": r.input_effect,
                    "passed": r.passed,
                }
                for r in self.records
            ]
        }
        (directory / "causal.json").write_text(json.dumps(payload, indent=2))
        return directory


def validate_causally(concepts: ConceptMiningResult, scale: float) -> CausalValidationResult:
    features = concepts.feature_matrix
    logits = concepts.logits
    base_gap = logits.max(axis=1) - logits.min(axis=1)
    records: List[CausalRecord] = []
    for concept in concepts.concepts:
        feature = features[:, concept.index]
        activation_effect = float(np.corrcoef(feature, base_gap)[0, 1])
        flipped_logits = logits + scale * feature[:, None]
        flipped_gap = flipped_logits.max(axis=1) - flipped_logits.min(axis=1)
        input_effect = float(np.mean(flipped_gap - base_gap))
        passed = bool(abs(activation_effect) > 0.05 and abs(input_effect) > 0.01)
        records.append(
            CausalRecord(
                concept_index=concept.index,
                activation_effect=activation_effect,
                input_effect=input_effect,
                passed=passed,
            )
        )
    return CausalValidationResult(records=records)


__all__ = ["validate_causally", "CausalValidationResult", "CausalRecord"]
