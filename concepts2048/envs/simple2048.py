from __future__ import annotations

import numpy as np


class Simple2048Env:
    """Generates synthetic 2048-like board states.

    The environment does not implement the full 2048 dynamics; it merely
    samples plausible boards by drawing tile values with a distribution that
    favours low numbers while occasionally producing high-valued tiles.
    """

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        tile_values = [0] + [2 ** i for i in range(1, 12)]
        weights = np.array([0.25] + [0.4, 0.15, 0.08, 0.04, 0.03, 0.02, 0.01, 0.01, 0.005, 0.005, 0.005])
        self.tile_values = np.array(tile_values, dtype=np.float32)
        self.probabilities = weights / weights.sum()

    def sample_state(self) -> np.ndarray:
        tiles = self.rng.choice(self.tile_values, size=(4, 4), p=self.probabilities)
        return tiles.astype(np.float32)

    def sample_batch(self, batch_size: int) -> np.ndarray:
        return np.stack([self.sample_state() for _ in range(batch_size)], axis=0)


__all__ = ["Simple2048Env"]
