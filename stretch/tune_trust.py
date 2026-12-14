"""ST1. Chạy từ gốc repo với `python -m stretch.tune_trust`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lib.io import load_pack
from starter.label_trust import box_area, box_iou
from stretch.experiments import adapted_sim, compare_mix, curated_gen, real_split


def tune_thresholds(gen: dict, min_precision: float = 0.98) -> tuple[float, float]:
    mask = gen["audit_mask"].astype(bool)
    verifier = gen["verifier_boxes"][mask]
    ious = box_iou(gen["prompt_boxes"][mask], verifier)
    scores = gen["verifier_scores"][mask]
    clean = gen["audit_is_clean"].astype(bool)
    has_object = (box_area(verifier) > 0) & (gen["ghost_count"][mask] == 0)

    # Chỉ cần thử các mốc làm thay đổi tập giữ lại, cộng hai ngưỡng mặc định.
    iou_grid = np.unique(np.concatenate(([0.0, 0.60, 1.0], ious[has_object])))
    score_grid = np.unique(np.concatenate(([0.0, 0.55, 1.0], scores[has_object])))
    best_key = None
    best_thresholds = None
    for min_iou in iou_grid.tolist():
        box_pass = has_object & (ious >= min_iou)
        for min_score in score_grid.tolist():
            keep = box_pass & (scores >= min_score)
            count = np.count_nonzero(keep)
            precision = np.count_nonzero(keep & clean) / count if count else 0.0
            if precision >= min_precision:
                distance = abs(min_iou - 0.60) + abs(min_score - 0.55)
                key = (count, precision, -distance, min_iou, min_score)
                if best_key is None or key > best_key:
                    best_key = key
                    best_thresholds = (min_iou, min_score)
    if best_thresholds is None:
        raise ValueError("Không có cặp ngưỡng giữ được mẫu đạt precision yêu cầu trên tập kiểm tay.")
    return best_thresholds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/my_data"))
    args = parser.parse_args()
    pack = load_pack(args.data)
    split = real_split(pack)
    sim_x, sim_y = adapted_sim(pack)
    tuned = tune_thresholds(pack.gen)
    result = {"audit_size": int(np.count_nonzero(pack.gen["audit_mask"]))}
    for name, (min_iou, min_score) in (("default", (0.60, 0.55)), ("tuned", tuned)):
        gen_x, gen_y, trust = curated_gen(pack.gen, split[2], min_iou, min_score)
        result[name] = {
            "min_iou": min_iou,
            "min_score": min_score,
            "trust": trust,
            "curated_gen": len(gen_y),
            **compare_mix(split, np.vstack([gen_x, sim_x]), np.concatenate([gen_y, sim_y])),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
