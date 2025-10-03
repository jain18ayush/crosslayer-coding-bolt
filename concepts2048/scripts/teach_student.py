from __future__ import annotations

import argparse
from pathlib import Path

from concepts2048.configs.defaults import TeachingConfig
from concepts2048.causal.validation import CausalValidationResult
from concepts2048.mining.concept_miner import ConceptMiningResult, load_concept_run
from concepts2048.teaching.student import TeachingResult, teach_students


def load_causal(directory: Path) -> CausalValidationResult:
    import json

    data = json.loads((directory / "causal.json").read_text())
    records = data["records"]
    from concepts2048.causal.validation import CausalRecord

    return CausalValidationResult(
        records=[
            CausalRecord(
                concept_index=int(entry["concept_index"]),
                activation_effect=float(entry["activation_effect"]),
                input_effect=float(entry["input_effect"]),
                passed=bool(entry["passed"]),
            )
            for entry in records
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Teach student policies using concepts.")
    parser.add_argument("--concepts", type=str, required=True)
    parser.add_argument("--causal", type=str, required=True)
    parser.add_argument("--hidden", type=int, default=TeachingConfig.hidden_dim)
    parser.add_argument("--lr", type=float, default=TeachingConfig.learning_rate)
    parser.add_argument("--epochs", type=int, default=TeachingConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TeachingConfig.batch_size)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    concepts = load_concept_run(Path(args.concepts))
    causal = load_causal(Path(args.causal))
    result = teach_students(
        concepts=concepts,
        causal=causal,
        hidden_dim=args.hidden,
        learning_rate=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    output_dir = TeachingConfig().output_dir() if args.output is None else Path(args.output)
    result.save(output_dir)
    print(f"Saved teaching results to {output_dir} with {len(result.metrics)} metrics entries")


if __name__ == "__main__":
    main()
