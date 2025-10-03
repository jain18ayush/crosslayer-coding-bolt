from __future__ import annotations

import argparse
from pathlib import Path

from concepts2048.causal.validation import validate_causally
from concepts2048.configs.defaults import CausalConfig
from concepts2048.mining.concept_miner import ConceptMiningResult, load_concept_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run causal validation checks.")
    parser.add_argument("--concepts", type=str, required=True)
    parser.add_argument("--scale", type=float, default=CausalConfig.perturbation_scale)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    concepts = load_concept_run(Path(args.concepts))
    result = validate_causally(concepts, scale=args.scale)
    output_dir = CausalConfig().output_dir() if args.output is None else Path(args.output)
    result.save(output_dir)
    passed = sum(1 for record in result.records if record.passed)
    print(f"Saved causal validation to {output_dir} | passed={passed}/{len(result.records)}")


if __name__ == "__main__":
    main()
