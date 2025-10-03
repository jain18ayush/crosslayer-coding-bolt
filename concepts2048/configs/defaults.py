from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from concepts2048.utils.paths import ARTIFACTS_DIR, DATA_DIR, REPORTS_DIR


@dataclass
class RolloutConfig:
    """Configuration for synthetic roll-out logging."""

    num_states: int = 4096
    latent_dim: int = 32
    random_seed: int = 42
    counterfactuals_per_state: int = 2

    def output_path(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return DATA_DIR / f"rollouts_{timestamp}.npz"


@dataclass
class SAEConfig:
    """Configuration for sparse autoencoder training."""

    latent_dim: int = 32
    num_features: int = 64
    l1_lambda: float = 1e-3
    learning_rate: float = 1e-3
    batch_size: int = 256
    epochs: int = 25
    random_seed: int = 123
    rollout_path: Optional[Path] = None

    def output_dir(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return ARTIFACTS_DIR / "sae" / f"run_{timestamp}"


@dataclass
class MiningConfig:
    """Configuration for concept mining."""

    top_k_fraction: float = 0.05
    bottom_k_fraction: float = 0.05
    min_prototypes: int = 12
    min_counterfactuals: int = 1
    max_concepts: int = 10
    sae_run_dir: Optional[Path] = None
    rollout_path: Optional[Path] = None

    def output_dir(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return ARTIFACTS_DIR / "concepts" / f"run_{timestamp}"


@dataclass
class CausalConfig:
    """Configuration for causal validation."""

    perturbation_scale: float = 0.5
    mining_run_dir: Optional[Path] = None

    def output_dir(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return ARTIFACTS_DIR / "causal" / f"run_{timestamp}"


@dataclass
class TeachingConfig:
    """Configuration for student teaching."""

    mining_run_dir: Optional[Path] = None
    causal_run_dir: Optional[Path] = None
    learning_rate: float = 5e-3
    epochs: int = 50
    batch_size: int = 128
    hidden_dim: int = 64

    def output_dir(self) -> Path:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        return ARTIFACTS_DIR / "teaching" / f"run_{timestamp}"


@dataclass
class VizConfig:
    """Configuration for visualisation rendering."""

    teaching_run_dir: Optional[Path] = None
    out_dir: Path = field(default_factory=lambda: REPORTS_DIR)


__all__ = [
    "RolloutConfig",
    "SAEConfig",
    "MiningConfig",
    "CausalConfig",
    "TeachingConfig",
    "VizConfig",
]
