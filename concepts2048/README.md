# Machine-Space Concept Mining & Teaching (Demo Pipeline)

This folder contains a lightweight, fully runnable prototype of the
"Machine-Space Concept Mining & Teaching" project described in the prompt.
The goal of the demo is to provide an end-to-end executable pipeline that
mimics the structure of the intended research system without depending on
large downloads or expensive training runs.

The demo pipeline implements the following steps:

1. **Synthetic roll-out logging** – generates mock 2048 boards, evaluates
   them with a heuristic "teacher", and stores latent features, policy
   logits, values, and counterfactual perturbations.
2. **Sparse autoencoder training** – trains a small one-layer SAE on the
   teacher latents with an L1 penalty to encourage sparsity.
3. **Concept mining** – scores SAE features, extracts prototype boards and
   counterfactuals, and records a concept catalog.
4. **Causal validation** – performs lightweight interventions that verify
   whether the mined features correlate with the teacher's policy/value
   predictions and whether decoder directions can steer those outputs.
5. **Teaching** – trains a small student network on each concept-specific
   curriculum and evaluates performance against multiple control curricula.
6. **Visualisation** – renders compact "concept cards" that summarise the
   findings in the `reports/` directory.

Although the components operate on synthetic data, the code paths closely
mirror what would be required for the real project: all modules are factored
into dedicated packages, every step writes timestamped artifacts, and the
scripts can be swapped out with real environment and model implementations.

## Quick start

From the repository root:

```bash
python -m concepts2048.scripts.run_all
```

This command executes the complete demo pipeline with configuration defaults
that finish in well under a minute on CPU-only machines. Intermediate
artifacts are written to the `concepts2048/data`, `concepts2048/artifacts`,
and `concepts2048/reports` directories.

Each stage can also be executed independently via its respective script,
e.g.:

```bash
python -m concepts2048.scripts.log_rollouts
python -m concepts2048.scripts.train_sae
python -m concepts2048.scripts.mine_concepts
python -m concepts2048.scripts.causal_validate
python -m concepts2048.scripts.teach_student
python -m concepts2048.scripts.render_cards
```

Configuration values can be customised with CLI arguments; run any script
with `--help` to see the available options.

## Layout

```
concepts2048/
  envs/              # lightweight 2048 board generator
  teacher/           # heuristic teacher that produces latents and logits
  logger/            # synthetic roll-out collection utilities
  sae/               # sparse autoencoder definition and training helpers
  mining/            # concept scoring and prototype extraction
  causal/            # simple causal probes and steering experiments
  teaching/          # student model training & evaluation utilities
  viz/               # report rendering helpers
  scripts/           # CLI entrypoints for each pipeline stage
  configs/           # default configuration dataclasses
  data/              # generated datasets (gitignored)
  artifacts/         # model checkpoints, mined concepts, metrics (gitignored)
  reports/           # rendered concept cards (gitignored)
```

The implementation intentionally avoids external dependencies beyond
NumPy, PyTorch, and standard-library modules – all of which are already
available in the host environment.

## Extending the demo

To adapt the prototype for real experiments, replace the synthetic roll-out
logger with calls into the actual 2048 Gymnasium environment and your chosen
teacher agent. The remaining modules are written so that their public APIs
closely resemble the real research pipeline, making it straightforward to
swap in genuine datasets and models.
