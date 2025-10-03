from __future__ import annotations

import argparse

from concepts2048.configs import defaults
from concepts2048.logger.rollout_logger import collect_rollouts
from concepts2048.mining.concept_miner import mine_concepts
from concepts2048.sae.sparse_autoencoder import SparseAutoencoder, train_sae
from concepts2048.causal.validation import validate_causally
from concepts2048.teaching.student import teach_students
from concepts2048.viz.cards import render_concept_cards


def main() -> None:
    base_rollout_cfg = defaults.RolloutConfig()
    parser = argparse.ArgumentParser(description="Run the full demo pipeline.")
    parser.add_argument("--num-states", type=int, default=base_rollout_cfg.num_states)
    parser.add_argument("--latent-dim", type=int, default=base_rollout_cfg.latent_dim)
    parser.add_argument("--seed", type=int, default=base_rollout_cfg.random_seed)
    parser.add_argument("--counterfactuals", type=int, default=base_rollout_cfg.counterfactuals_per_state)
    args = parser.parse_args()

    rollout_cfg = defaults.RolloutConfig(
        num_states=args.num_states,
        latent_dim=args.latent_dim,
        random_seed=args.seed,
        counterfactuals_per_state=args.counterfactuals,
    )
    rollout_path = rollout_cfg.output_path()
    batch = collect_rollouts(
        num_states=rollout_cfg.num_states,
        latent_dim=rollout_cfg.latent_dim,
        counterfactuals_per_state=rollout_cfg.counterfactuals_per_state,
        seed=rollout_cfg.random_seed,
    )
    batch.save(rollout_path)

    sae_cfg = defaults.SAEConfig(latent_dim=rollout_cfg.latent_dim, rollout_path=rollout_path)
    sae_dir = sae_cfg.output_dir()
    sae_result = train_sae(
        latents=batch.latents,
        input_dim=sae_cfg.latent_dim,
        hidden_dim=sae_cfg.num_features,
        l1_lambda=sae_cfg.l1_lambda,
        learning_rate=sae_cfg.learning_rate,
        batch_size=sae_cfg.batch_size,
        epochs=sae_cfg.epochs,
        seed=sae_cfg.random_seed,
    )
    sae_result.model.save(sae_dir)
    sae_result.save_metadata(sae_dir)

    concepts_cfg = defaults.MiningConfig(sae_run_dir=sae_dir, rollout_path=rollout_path)
    concepts_dir = concepts_cfg.output_dir()
    sae_model = SparseAutoencoder(input_dim=sae_cfg.latent_dim, hidden_dim=sae_cfg.num_features)
    sae_model.load_state(sae_dir)
    concepts = mine_concepts(
        rollout=batch,
        sae=sae_model,
        top_fraction=concepts_cfg.top_k_fraction,
        bottom_fraction=concepts_cfg.bottom_k_fraction,
        max_concepts=concepts_cfg.max_concepts,
        min_prototypes=concepts_cfg.min_prototypes,
    )
    concepts.save(concepts_dir)

    causal_cfg = defaults.CausalConfig(mining_run_dir=concepts_dir)
    causal_dir = causal_cfg.output_dir()
    causal = validate_causally(concepts, scale=causal_cfg.perturbation_scale)
    causal.save(causal_dir)

    teaching_cfg = defaults.TeachingConfig(mining_run_dir=concepts_dir, causal_run_dir=causal_dir)
    teaching_dir = teaching_cfg.output_dir()
    teaching = teach_students(
        concepts=concepts,
        causal=causal,
        hidden_dim=teaching_cfg.hidden_dim,
        learning_rate=teaching_cfg.learning_rate,
        epochs=teaching_cfg.epochs,
        batch_size=teaching_cfg.batch_size,
    )
    teaching.save(teaching_dir)

    viz_cfg = defaults.VizConfig(teaching_run_dir=teaching_dir)
    render_concept_cards(concepts, teaching, viz_cfg.out_dir)

    print("Pipeline complete")
    print(f"Roll-outs saved to: {rollout_path}")
    print(f"SAE artifacts saved to: {sae_dir}")
    print(f"Concepts saved to: {concepts_dir}")
    print(f"Causal results saved to: {causal_dir}")
    print(f"Teaching results saved to: {teaching_dir}")
    print(f"Reports available in: {viz_cfg.out_dir}")


if __name__ == "__main__":
    main()
