from __future__ import annotations

import argparse

from concepts2048.configs.defaults import RolloutConfig
from concepts2048.logger.rollout_logger import collect_rollouts


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic roll-out data.")
    parser.add_argument("--num-states", type=int, default=RolloutConfig.num_states)
    parser.add_argument("--latent-dim", type=int, default=RolloutConfig.latent_dim)
    parser.add_argument("--seed", type=int, default=RolloutConfig.random_seed)
    parser.add_argument(
        "--counterfactuals", type=int, default=RolloutConfig.counterfactuals_per_state
    )
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    config = RolloutConfig(
        num_states=args.num_states,
        latent_dim=args.latent_dim,
        random_seed=args.seed,
        counterfactuals_per_state=args.counterfactuals,
    )
    output_path = config.output_path() if args.output is None else args.output

    batch = collect_rollouts(
        num_states=config.num_states,
        latent_dim=config.latent_dim,
        counterfactuals_per_state=config.counterfactuals_per_state,
        seed=config.random_seed,
    )
    path = batch.save(output_path)
    print(f"Saved roll-out batch to {path}")


if __name__ == "__main__":
    main()
