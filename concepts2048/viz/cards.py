from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from concepts2048.mining.concept_miner import ConceptMiningResult
from concepts2048.teaching.student import TeachingResult


def _board_to_ascii(board: np.ndarray) -> str:
    rows = []
    for row in board:
        rows.append(" | ".join(f"{int(value):4d}" for value in row))
    return "\n".join(rows)


def render_concept_cards(
    concepts: ConceptMiningResult,
    teaching: TeachingResult,
    out_dir: Path,
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    teaching_lookup = {metric.concept_index: metric for metric in teaching.metrics}
    paths: List[Path] = []
    for concept in concepts.concepts:
        metric = teaching_lookup.get(concept.index)
        lines = [f"Concept {concept.index}"]
        lines.append(f"Score: {concept.score:.4f}")
        if metric:
            lines.append(
                "Teaching metrics: "
                f"curriculum={metric.curriculum_accuracy:.3f}, "
                f"random={metric.random_accuracy:.3f}, "
                f"cross={metric.cross_accuracy:.3f}, "
                f"Δrand={metric.improvement_over_random:.3f}, "
                f"Δcross={metric.improvement_over_cross:.3f}"
            )
        lines.append("Prototypes:")
        for idx in concept.prototypes[:5]:
            board = concepts.states[idx]
            lines.append(f"- idx {idx}")
            lines.append(_board_to_ascii(board))
        lines.append("Counter-prototypes:")
        for idx in concept.counter_prototypes[:5]:
            board = concepts.states[idx]
            lines.append(f"- idx {idx}")
            lines.append(_board_to_ascii(board))
        path = out_dir / f"concept_{concept.index}.txt"
        path.write_text("\n".join(lines))
        paths.append(path)
    return paths


__all__ = ["render_concept_cards"]
