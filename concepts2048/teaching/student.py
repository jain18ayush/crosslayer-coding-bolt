from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from concepts2048.causal.validation import CausalValidationResult
from concepts2048.mining.concept_miner import ConceptMiningResult


class StudentPolicy(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class TeachingMetrics:
    concept_index: int
    curriculum_accuracy: float
    random_accuracy: float
    cross_accuracy: float
    improvement_over_random: float
    improvement_over_cross: float


@dataclass
class TeachingResult:
    metrics: List[TeachingMetrics]

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "metrics": [
                {
                    "concept_index": m.concept_index,
                    "curriculum_accuracy": m.curriculum_accuracy,
                    "random_accuracy": m.random_accuracy,
                    "cross_accuracy": m.cross_accuracy,
                    "improvement_over_random": m.improvement_over_random,
                    "improvement_over_cross": m.improvement_over_cross,
                }
                for m in self.metrics
            ]
        }
        (directory / "teaching.json").write_text(json.dumps(payload, indent=2))
        return directory


def _build_curriculum(features: np.ndarray, logits: np.ndarray, indices: List[int]) -> Tuple[np.ndarray, np.ndarray]:
    x = features[indices]
    y = logits[indices]
    return x, y


def _train_student(
    train_x: np.ndarray,
    train_y: np.ndarray,
    input_dim: int,
    hidden_dim: int,
    learning_rate: float,
    epochs: int,
    batch_size: int,
) -> StudentPolicy:
    model = StudentPolicy(input_dim, hidden_dim)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    dataset = TensorDataset(
        torch.from_numpy(train_x.astype(np.float32)),
        torch.from_numpy(train_y.astype(np.float32)),
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        for batch_x, batch_y in dataloader:
            optimiser.zero_grad()
            preds = model(batch_x)
            loss = loss_fn(preds, batch_y)
            loss.backward()
            optimiser.step()
    return model


def _evaluate(student: StudentPolicy, features: np.ndarray, logits: np.ndarray, indices: List[int]) -> float:
    with torch.no_grad():
        preds = student(torch.from_numpy(features[indices].astype(np.float32)))
        pred_actions = preds.argmax(dim=-1).numpy()
        teacher_actions = logits[indices].argmax(axis=-1)
        return float(np.mean(pred_actions == teacher_actions))


def teach_students(
    concepts: ConceptMiningResult,
    causal: CausalValidationResult,
    hidden_dim: int,
    learning_rate: float,
    epochs: int,
    batch_size: int,
) -> TeachingResult:
    features = concepts.feature_matrix
    logits = concepts.logits
    metrics: List[TeachingMetrics] = []
    passed_concepts = [r.concept_index for r in causal.records if r.passed]
    if not passed_concepts:
        return TeachingResult(metrics=[])
    for concept_index in passed_concepts:
        concept = next(c for c in concepts.concepts if c.index == concept_index)
        train_indices = concept.prototypes
        random_indices = np.random.default_rng(0).choice(len(features), size=len(train_indices), replace=False)
        cross_concept = next((c for c in concepts.concepts if c.index != concept_index), concept)
        cross_indices = cross_concept.prototypes
        train_x, train_y = _build_curriculum(features, logits, train_indices)
        student = _train_student(
            train_x,
            train_y,
            input_dim=features.shape[1],
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
        )
        curriculum_accuracy = _evaluate(student, features, logits, concept.prototypes)
        random_accuracy = _evaluate(student, features, logits, random_indices.tolist())
        cross_accuracy = _evaluate(student, features, logits, cross_indices)
        metrics.append(
            TeachingMetrics(
                concept_index=concept_index,
                curriculum_accuracy=curriculum_accuracy,
                random_accuracy=random_accuracy,
                cross_accuracy=cross_accuracy,
                improvement_over_random=curriculum_accuracy - random_accuracy,
                improvement_over_cross=curriculum_accuracy - cross_accuracy,
            )
        )
    return TeachingResult(metrics=metrics)


__all__ = ["teach_students", "TeachingResult", "TeachingMetrics"]
