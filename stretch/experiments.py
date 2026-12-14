"""Dùng cùng bản chia, lưới alpha và ngân sách với CP5 cho hai thí nghiệm bonus."""
from __future__ import annotations

import numpy as np

from lib.io import DataPack
from lib.model import train_detector_head
from run import ALPHAS, MAX_DAY_DROP
from starter import audit, curation, label_trust, mixing, sim_adapt


def real_split(pack: DataPack) -> tuple[np.ndarray, ...]:
    real = pack.real
    val = real["honest_val_mask"].astype(bool)
    x, y = real["emb"], real["label"]
    return x[~val], y[~val], x[val], y[val], real["slice_id"][val]


def adapted_sim(pack: DataPack) -> tuple[np.ndarray, np.ndarray]:
    x, y, _ = sim_adapt.sanitize_sim_pool(pack.sim["emb"], pack.sim["label"])
    gap = sim_adapt.estimate_real_gap(x, pack.real["unlabeled_night_rain_emb"])
    return sim_adapt.apply_targeted_dr(x, gap, seed=12), y


def curated_gen(
    gen: dict, val_x: np.ndarray, min_iou: float = 0.60, min_score: float = 0.55,
) -> tuple[np.ndarray, np.ndarray, dict]:
    keep, trust = label_trust.filter_label_trust(gen, min_iou, min_score)
    quality = label_trust.audit_filter_quality(keep, gen["audit_mask"], gen["audit_is_clean"])
    clean, _ = curation.dedup_and_decontaminate(gen["emb"], keep, val_x)
    return gen["emb"][clean], gen["label"][clean], {**trust, **quality}


def compare_mix(
    split: tuple[np.ndarray, ...], synth_x: np.ndarray, synth_y: np.ndarray,
) -> dict:
    train_x, train_y, val_x, val_y, val_slices = split
    rows = []
    scores = {}
    for alpha in ALPHAS:
        x, y, weights = mixing.make_same_budget_mix(train_x, train_y, synth_x, synth_y, alpha)
        np.testing.assert_allclose(weights.sum(), len(train_y))
        probs = train_detector_head(x, y, weights).predict_proba(val_x)
        metrics = audit.slice_metrics(val_y, probs, val_slices)["per_slice"]
        scores[alpha] = probs
        rows.append({
            "alpha": alpha,
            "night_rain_recall": metrics["night_rain"]["recall"],
            "day_clear_recall": metrics["day_clear"]["recall"],
            "day_clear_f1": metrics["day_clear"]["f1"],
        })
    choice = mixing.select_mix_ratio(rows, max_day_drop=MAX_DAY_DROP)
    calibrated = mixing.calibrate_decision_threshold(val_y, scores[choice["selected_alpha"]], val_slices)
    return {"weight_budget": len(train_y), "sweep": rows, "selection": choice, "calibration": calibrated}
