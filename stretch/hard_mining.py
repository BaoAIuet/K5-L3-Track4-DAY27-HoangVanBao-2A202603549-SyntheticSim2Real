"""ST2. Chạy từ gốc repo với `python -m stretch.hard_mining`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lib.io import load_pack
from lib.model import train_detector_head
from stretch.experiments import adapted_sim, compare_mix, curated_gen, real_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/my_data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    pack = load_pack(args.data)
    split = real_split(pack)
    gen_x, gen_y, _ = curated_gen(pack.gen, split[2])
    sim_x, sim_y = adapted_sim(pack)
    synth_x, synth_y = np.vstack([gen_x, sim_x]), np.concatenate([gen_y, sim_y])

    head = train_detector_head(split[0], split[1])
    margin = np.abs(head.predict_proba(synth_x) - 0.5)
    count = len(synth_y) // 2
    hard_ids = np.argsort(margin, kind="stable")[:count]
    random_ids = np.random.default_rng(args.seed).choice(len(synth_y), count, replace=False)
    result = {"synthetic_pool": len(synth_y), "kept_each": count, "random_seed": args.seed}
    for name, indices in (("random", random_ids), ("hard", hard_ids)):
        result[name] = {
            "mean_margin": float(np.mean(margin[indices])) if count else None,
            "positive_share": float(np.mean(synth_y[indices])) if count else None,
            **compare_mix(split, synth_x[indices], synth_y[indices]),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
