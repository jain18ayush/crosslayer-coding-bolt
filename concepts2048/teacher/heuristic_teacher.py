from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class TeacherOutputs:
    latent: np.ndarray
    policy_logits: np.ndarray
    value: float


class HeuristicTeacher:
    """Lightweight teacher that produces latents, logits, and value estimates.

    The teacher relies on hand-crafted heuristics inspired by classic 2048
    expectimax agents. The latent vector concatenates a flattened log2 board
    representation with monotonicity and smoothness indicators. Policy logits
    are obtained by projecting the latent through a random but fixed matrix so
    that different actions emphasise different heuristics.
    """

    def __init__(self, latent_dim: int = 32, seed: int = 0):
        self.latent_dim = latent_dim
        self.rng = np.random.default_rng(seed)
        self.action_matrix = self.rng.standard_normal((4, latent_dim))
        self.value_head = self.rng.standard_normal(latent_dim)

    def _board_features(self, board: np.ndarray) -> np.ndarray:
        log_board = np.where(board > 0, np.log2(np.clip(board, a_min=1.0, a_max=None)), 0.0)
        flat = log_board.flatten()
        row_monotonicity = np.sum(np.diff(log_board, axis=1), axis=1)
        col_monotonicity = np.sum(np.diff(log_board, axis=0), axis=0)
        smoothness = -np.mean(np.abs(np.diff(log_board, axis=1))) - np.mean(
            np.abs(np.diff(log_board, axis=0))
        )
        max_tile = np.max(log_board)
        occupied = np.count_nonzero(board) / board.size
        features = np.concatenate(
            [
                flat,
                row_monotonicity,
                col_monotonicity,
                np.array([smoothness, max_tile, occupied], dtype=np.float32),
            ]
        )
        if features.size >= self.latent_dim:
            return features[: self.latent_dim]
        padded = np.zeros(self.latent_dim, dtype=np.float32)
        padded[: features.size] = features
        return padded

    def __call__(self, board: np.ndarray) -> TeacherOutputs:
        features = self._board_features(board)
        latent = features
        logits = self.action_matrix @ latent
        value = float(self.value_head @ latent)
        return TeacherOutputs(latent=latent, policy_logits=logits, value=value)


__all__ = ["HeuristicTeacher", "TeacherOutputs"]
