from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from concepts2048.envs.simple2048 import Simple2048Env
from concepts2048.teacher.heuristic_teacher import HeuristicTeacher


@dataclass
class RolloutBatch:
    states: np.ndarray
    latents: np.ndarray
    policy_logits: np.ndarray
    values: np.ndarray
    counterfactual_states: np.ndarray
    counterfactual_logits: np.ndarray

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            states=self.states,
            latents=self.latents,
            policy_logits=self.policy_logits,
            values=self.values,
            counterfactual_states=self.counterfactual_states,
            counterfactual_logits=self.counterfactual_logits,
        )
        return path

    @classmethod
    def load(cls, path: Path) -> "RolloutBatch":
        data = np.load(path)
        return cls(
            states=data["states"],
            latents=data["latents"],
            policy_logits=data["policy_logits"],
            values=data["values"],
            counterfactual_states=data["counterfactual_states"],
            counterfactual_logits=data["counterfactual_logits"],
        )


def _generate_counterfactuals(board: np.ndarray, rng: np.random.Generator, num_cf: int) -> np.ndarray:
    cfs = []
    for _ in range(num_cf):
        cf = board.copy()
        i, j = rng.integers(0, 4, size=2)
        di, dj = rng.integers(-1, 2, size=2)
        ni, nj = np.clip(i + di, 0, 3), np.clip(j + dj, 0, 3)
        cf[i, j], cf[ni, nj] = cf[ni, nj], cf[i, j]
        cfs.append(cf)
    return np.stack(cfs, axis=0)


def collect_rollouts(
    num_states: int,
    latent_dim: int,
    counterfactuals_per_state: int,
    seed: int,
) -> RolloutBatch:
    env = Simple2048Env(seed)
    teacher = HeuristicTeacher(latent_dim=latent_dim, seed=seed)
    rng = np.random.default_rng(seed + 1)
    states = env.sample_batch(num_states)
    latents = np.zeros((num_states, latent_dim), dtype=np.float32)
    logits = np.zeros((num_states, 4), dtype=np.float32)
    values = np.zeros((num_states,), dtype=np.float32)
    cf_states = np.zeros((num_states, counterfactuals_per_state, 4, 4), dtype=np.float32)
    cf_logits = np.zeros((num_states, counterfactuals_per_state, 4), dtype=np.float32)
    for idx, state in enumerate(states):
        outputs = teacher(state)
        latents[idx] = outputs.latent
        logits[idx] = outputs.policy_logits
        values[idx] = outputs.value
        cfs = _generate_counterfactuals(state, rng, counterfactuals_per_state)
        cf_states[idx] = cfs
        for cf_idx, cf_state in enumerate(cfs):
            cf_logits[idx, cf_idx] = teacher(cf_state).policy_logits
    return RolloutBatch(
        states=states,
        latents=latents,
        policy_logits=logits,
        values=values,
        counterfactual_states=cf_states,
        counterfactual_logits=cf_logits,
    )


__all__ = ["collect_rollouts", "RolloutBatch"]
