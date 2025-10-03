from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

from concepts2048.logger.rollout_logger import RolloutBatch
from concepts2048.sae.sparse_autoencoder import SparseAutoencoder


@dataclass
class Concept:
    index: int
    score: float
    prototypes: List[int]
    counter_prototypes: List[int]
    flip_examples: List[int]


@dataclass
class ConceptMiningResult:
    concepts: List[Concept]
    feature_matrix: np.ndarray
    logits: np.ndarray
    values: np.ndarray
    states: np.ndarray

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        summary = {
            "concepts": [
                {
                    "index": c.index,
                    "score": float(c.score),
                    "prototypes": c.prototypes,
                    "counter_prototypes": c.counter_prototypes,
                    "flip_examples": c.flip_examples,
                }
                for c in self.concepts
            ]
        }
        (directory / "concepts.json").write_text(json.dumps(summary, indent=2))
        np.save(directory / "features.npy", self.feature_matrix)
        np.save(directory / "logits.npy", self.logits)
        np.save(directory / "values.npy", self.values)
        np.save(directory / "states.npy", self.states)
        return directory


def mine_concepts(
    rollout: RolloutBatch,
    sae: SparseAutoencoder,
    top_fraction: float,
    bottom_fraction: float,
    max_concepts: int,
    min_prototypes: int,
) -> ConceptMiningResult:
    features = sae.encode(rollout.latents)
    logits = rollout.policy_logits
    value_targets = rollout.values
    action_gap = logits.max(axis=1) - logits.min(axis=1)
    corr = np.array([
        0.0 if np.std(features[:, i]) < 1e-6 else np.corrcoef(features[:, i], action_gap)[0, 1]
        for i in range(features.shape[1])
    ])
    scores = np.nan_to_num(np.abs(corr))
    top_indices = np.argsort(scores)[::-1][:max_concepts]
    num_top = max(1, int(len(rollout.states) * top_fraction))
    num_bottom = max(1, int(len(rollout.states) * bottom_fraction))
    concepts: List[Concept] = []
    for idx in top_indices:
        feature_column = features[:, idx]
        order = np.argsort(feature_column)
        prototypes = order[-num_top:][::-1].tolist()
        counter = order[:num_bottom].tolist()
        diffs = np.linalg.norm(
            rollout.counterfactual_logits.reshape(len(rollout.states), -1, 4) - logits[:, None, :],
            axis=-1,
        )
        flip_candidates = np.argsort(diffs[:, 0])[: num_top].tolist()
        if len(prototypes) >= min_prototypes:
            concepts.append(
                Concept(
                    index=int(idx),
                    score=float(scores[idx]),
                    prototypes=prototypes,
                    counter_prototypes=counter,
                    flip_examples=flip_candidates,
                )
            )
    return ConceptMiningResult(
        concepts=concepts,
        feature_matrix=features,
        logits=logits,
        values=value_targets,
        states=rollout.states,
    )


def load_concept_run(directory: Path) -> ConceptMiningResult:
    data = json.loads((directory / "concepts.json").read_text())
    features = np.load(directory / "features.npy")
    logits = np.load(directory / "logits.npy")
    values = np.load(directory / "values.npy")
    states = np.load(directory / "states.npy")
    concept_objs = [
        Concept(
            index=int(entry["index"]),
            score=float(entry["score"]),
            prototypes=[int(i) for i in entry["prototypes"]],
            counter_prototypes=[int(i) for i in entry["counter_prototypes"]],
            flip_examples=[int(i) for i in entry["flip_examples"]],
        )
        for entry in data["concepts"]
    ]
    return ConceptMiningResult(
        concepts=concept_objs,
        feature_matrix=features,
        logits=logits,
        values=values,
        states=states,
    )


__all__ = ["mine_concepts", "ConceptMiningResult", "Concept", "load_concept_run"]
