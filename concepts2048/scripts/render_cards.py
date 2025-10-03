from __future__ import annotations

import argparse
from pathlib import Path

from concepts2048.configs.defaults import VizConfig
from concepts2048.mining.concept_miner import load_concept_run
from concepts2048.teaching.student import TeachingResult
from concepts2048.viz.cards import render_concept_cards


def load_teaching(directory: Path) -> TeachingResult:
    import json

    from concepts2048.teaching.student import TeachingMetrics

    data = json.loads((directory / "teaching.json").read_text())
    metrics = [
        TeachingMetrics(
            concept_index=int(entry["concept_index"]),
            curriculum_accuracy=float(entry["curriculum_accuracy"]),
            random_accuracy=float(entry["random_accuracy"]),
            cross_accuracy=float(entry["cross_accuracy"]),
            improvement_over_random=float(entry["improvement_over_random"]),
            improvement_over_cross=float(entry["improvement_over_cross"]),
        )
        for entry in data["metrics"]
    ]
    return TeachingResult(metrics=metrics)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render concept cards.")
    parser.add_argument("--concepts", type=str, required=True)
    parser.add_argument("--teaching", type=str, required=True)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    config = VizConfig(out_dir=Path(args.out) if args.out else VizConfig().out_dir)
    concepts = load_concept_run(Path(args.concepts))
    teaching = load_teaching(Path(args.teaching))
    paths = render_concept_cards(concepts, teaching, config.out_dir)
    print(f"Rendered {len(paths)} concept cards to {config.out_dir}")


if __name__ == "__main__":
    main()
