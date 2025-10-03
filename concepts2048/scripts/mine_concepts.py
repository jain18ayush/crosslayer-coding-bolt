from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from concepts2048.configs.defaults import MiningConfig
from concepts2048.logger.rollout_logger import RolloutBatch
from concepts2048.mining.concept_miner import mine_concepts
from concepts2048.sae.sparse_autoencoder import SparseAutoencoder


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine concepts from SAE features.")
    parser.add_argument("--rollout", type=str, required=True)
    parser.add_argument("--sae", type=str, required=True)
    parser.add_argument("--top", type=float, default=MiningConfig.top_k_fraction)
    parser.add_argument("--bottom", type=float, default=MiningConfig.bottom_k_fraction)
    parser.add_argument("--max", type=int, default=MiningConfig.max_concepts)
    parser.add_argument("--min-prototypes", type=int, default=MiningConfig.min_prototypes)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    rollout = RolloutBatch.load(Path(args.rollout))
    sae_dir = Path(args.sae)
    hidden_dim = int(np.load(sae_dir / "feature_activations.npy").shape[1])
    sae = SparseAutoencoder(input_dim=rollout.latents.shape[1], hidden_dim=hidden_dim)
    sae.load_state(sae_dir)
    concepts = mine_concepts(
        rollout=rollout,
        sae=sae,
        top_fraction=args.top,
        bottom_fraction=args.bottom,
        max_concepts=args.max,
        min_prototypes=args.min_prototypes,
    )
    output_dir = MiningConfig().output_dir() if args.output is None else Path(args.output)
    concepts.save(output_dir)
    print(f"Saved concept mining run to {output_dir} with {len(concepts.concepts)} concepts")


if __name__ == "__main__":
    main()
