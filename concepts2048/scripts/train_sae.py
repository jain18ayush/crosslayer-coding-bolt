from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from concepts2048.configs.defaults import SAEConfig
from concepts2048.logger.rollout_logger import RolloutBatch
from concepts2048.sae.sparse_autoencoder import train_sae


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a sparse autoencoder on latents.")
    parser.add_argument("--rollout", type=str, help="Path to a roll-out npz file.")
    parser.add_argument("--hidden", type=int, default=SAEConfig.num_features)
    parser.add_argument("--l1", type=float, default=SAEConfig.l1_lambda)
    parser.add_argument("--lr", type=float, default=SAEConfig.learning_rate)
    parser.add_argument("--batch-size", type=int, default=SAEConfig.batch_size)
    parser.add_argument("--epochs", type=int, default=SAEConfig.epochs)
    parser.add_argument("--seed", type=int, default=SAEConfig.random_seed)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    rollout = RolloutBatch.load(Path(args.rollout))
    config = SAEConfig(
        latent_dim=rollout.latents.shape[1],
        num_features=args.hidden,
        l1_lambda=args.l1,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        epochs=args.epochs,
        random_seed=args.seed,
        rollout_path=Path(args.rollout),
    )
    output_dir = config.output_dir() if args.output is None else Path(args.output)
    result = train_sae(
        latents=rollout.latents,
        input_dim=config.latent_dim,
        hidden_dim=config.num_features,
        l1_lambda=config.l1_lambda,
        learning_rate=config.learning_rate,
        batch_size=config.batch_size,
        epochs=config.epochs,
        seed=config.random_seed,
    )
    result.model.save(output_dir)
    result.save_metadata(output_dir)
    print(
        f"Saved SAE run to {output_dir} | mse={result.history['mse']:.4f} sparsity={result.history['sparsity']:.4f}"
    )


if __name__ == "__main__":
    main()
