"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import numpy as np

from lib.model import DetectorHead, train_detector_head

from . import curation, label_trust, sim_adapt


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        count = np.count_nonzero(m)
        if count:
            ece += (count / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    if not 0.0 <= alpha <= 0.95:
        raise ValueError("alpha must be in [0.0, 0.95]")
    budget = len(real_y)
    if alpha == 0.0 or len(synth_y) == 0:
        return real_X.copy(), real_y.copy(), np.ones(budget, dtype=float)

    weights = np.concatenate([
        np.full(budget, 1.0 - alpha),
        np.full(len(synth_y), alpha * budget / len(synth_y)),
    ])
    return np.concatenate([real_X, synth_X]), np.concatenate([real_y, synth_y]), weights


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows must contain at least one row")
    if max_day_drop < 0:
        raise ValueError("max_day_drop must be nonnegative")

    def day_guard(row: dict) -> float:
        return row.get("day_clear_f1", row["day_clear_recall"])

    baseline = min(sweep_rows, key=lambda row: row["alpha"])
    base_guard = day_guard(baseline)
    min_guard = base_guard - max_day_drop
    min_recall = baseline["day_clear_recall"] - max_day_drop
    eligible, rejected = [], []
    for row in sweep_rows:
        if day_guard(row) + 1e-12 >= min_guard and row["day_clear_recall"] + 1e-12 >= min_recall:
            eligible.append(row)
        else:
            rejected.append(row["alpha"])

    best_recall = max(row["night_rain_recall"] for row in eligible)
    selected = min(
        (row for row in eligible if best_recall - row["night_rain_recall"] <= 1e-9),
        key=lambda row: row["alpha"],
    )
    return {
        "selected_alpha": selected["alpha"],
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": min_guard,
        "selected_night_rain_recall": selected["night_rain_recall"],
        "selected_day_clear_f1": day_guard(selected),
        "selected_day_clear_recall": selected["day_clear_recall"],
        "eligible_alphas": [row["alpha"] for row in eligible],
        "rejected_alphas": rejected,
    }


def _threshold_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positive = np.asarray(y_true).ravel() == 1
    predicted = np.asarray(y_prob).ravel()[:, None] >= thresholds
    tp = np.count_nonzero(predicted & positive[:, None], axis=0)
    fp = np.count_nonzero(predicted & ~positive[:, None], axis=0)
    n_positive = np.count_nonzero(positive)
    f1 = 2 * tp / np.maximum(tp + fp + n_positive, 1)
    recall = tp / max(n_positive, 1)
    fpr = fp / max(len(positive) - n_positive, 1)
    return f1, recall, fpr


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).ravel()
    p = np.asarray(y_prob).ravel()
    slices = np.asarray(slice_ids).ravel()
    thresholds = np.arange(15, 86, 5) / 100.0
    night, day = slices == 3, slices == 0
    night_f1, night_recall, _ = _threshold_metrics(y[night], p[night], thresholds)
    _, _, day_fpr = _threshold_metrics(y[day], p[day], thresholds)
    eligible = day_fpr <= max_day_fpr + 1e-12
    if not np.any(eligible):
        eligible = day_fpr == np.min(day_fpr)
    near_best = eligible & (np.max(night_f1[eligible]) - night_f1 <= 1e-9)
    choices = np.flatnonzero(near_best)
    middle = len(thresholds) // 2
    best = choices[np.argmin(np.abs(choices - middle))]
    return {
        "threshold": float(thresholds[best]),
        "night_rain_f1": float(night_f1[best]),
        "night_rain_recall": float(night_recall[best]),
        "day_clear_fpr": float(day_fpr[best]),
    }


def _balanced_weights(labels: np.ndarray) -> np.ndarray:
    weights = np.ones(len(labels), dtype=float)
    positives = labels == 1
    n_positive = np.count_nonzero(positives)
    n_negative = len(labels) - n_positive
    if n_positive and n_negative:
        weights[positives] = min(len(labels) / (2 * n_positive), 4.0)
        weights[~positives] = min(len(labels) / (2 * n_negative), 4.0)
    return weights


def _channel_signal(embeddings: np.ndarray, labels: np.ndarray) -> np.ndarray:
    positive, negative = embeddings[labels == 1], embeddings[labels == 0]
    if len(positive) == 0 or len(negative) == 0:
        return np.zeros(embeddings.shape[1])
    variance = (positive.var(axis=0) + negative.var(axis=0)) / 2
    difference = np.abs(positive.mean(axis=0) - negative.mean(axis=0))
    # Shrink differences inferred from very few labeled examples.
    support = min(len(positive), len(negative))
    return (support / (support + 20)) * difference / np.sqrt(variance + 1e-6)


def _curate_recipe_pools(
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
    real_val_X: np.ndarray,
    night_reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gen_X = np.asarray(gen_pack["emb"], dtype=float)
    gen_y = np.asarray(gen_pack["label"]).ravel()
    trusted, _ = label_trust.filter_label_trust(gen_pack)
    valid_gen = np.all(np.isfinite(gen_X) & (np.abs(gen_X) <= 20.0), axis=1)
    curated, _ = curation.dedup_and_decontaminate(gen_X, trusted & valid_gen, real_val_X)

    sim_X, sim_y, _ = sim_adapt.sanitize_sim_pool(sim_embs, sim_labels)
    night_reference = night_reference[np.all(np.isfinite(night_reference), axis=1)]
    if len(sim_X) and len(night_reference):
        gap = sim_adapt.estimate_real_gap(sim_X, night_reference)
        # Prevent a skewed simulated class prior from shifting the matched center.
        weights = _balanced_weights(sim_y)
        center = np.average(sim_X, axis=0, weights=weights)
        variance = np.average((sim_X - center) ** 2, axis=0, weights=weights)
        gap["sim_mean"] = center
        gap["sim_std"] = np.sqrt(variance).clip(min=1e-6)
        sim_X = sim_adapt.apply_targeted_dr(sim_X, gap, seed=12)
    else:
        sim_X, sim_y = sim_X[:0], sim_y[:0]
    return gen_X[curated], gen_y[curated], sim_X, sim_y


def _recipe_validation(
    head: DetectorHead, X: np.ndarray, y: np.ndarray, slices: np.ndarray, baseline_day_f1: float
) -> tuple[float, DetectorHead, float]:
    logits = X @ head.w + head.b
    calibrated = train_detector_head(logits[:, None], y, l2_reg=1.0)
    slope = float(np.clip(calibrated.w[0], 0.25, 4.0))
    intercept = float(np.clip(calibrated.b, -2.0, 2.0))
    head = DetectorHead(head.w * slope, head.b * slope + intercept)
    probabilities = head.predict_proba(X)

    thresholds = np.arange(20, 81, 2) / 100.0
    night, day = slices == 3, slices == 0
    night_f1, _, _ = _threshold_metrics(y[night], probabilities[night], thresholds)
    day_f1, _, day_fpr = _threshold_metrics(y[day], probabilities[day], thresholds)
    ece = expected_calibration_error(y, probabilities)
    # Allow a small buffer below the measured baseline for sampling variation.
    day_drop = np.maximum(baseline_day_f1 - 0.015 - day_f1, 0.0)
    score = (
        np.minimum(night_f1, 0.965)
        - 4.0 * day_drop
        - 2.0 * max(ece - 0.045, 0.0)
        + 0.035 * day_f1
        - 0.015 * day_fpr
        - 0.025 * np.abs(thresholds - 0.5)
    )
    best = int(np.argmax(score))
    return float(score[best]), head, float(thresholds[best])


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).
    """
    X_train = np.asarray(real_train_X, dtype=float)
    y_train = np.asarray(real_train_y).ravel()
    train_slices = np.asarray(real_train_slices).ravel()
    X_val = np.asarray(real_val_X, dtype=float)
    y_val = np.asarray(real_val_y).ravel()
    val_slices = np.asarray(real_val_slices).ravel()

    baseline = train_detector_head(X_train, y_train)
    if len(X_val) == 0 or np.unique(y_val).size < 2 or len(X_train) == 0:
        return {"w": baseline.w, "b": baseline.b, "threshold": 0.5}

    day = val_slices == 0
    baseline_day, _, _ = _threshold_metrics(
        y_val[day], baseline.predict_proba(X_val[day]), np.array([0.5])
    )
    night_reference = np.asarray(real_unlabeled_nr, dtype=float)
    if len(night_reference) == 0:
        night_reference = X_train[train_slices == 3]
    gen_X, gen_y, sim_X, sim_y = _curate_recipe_pools(
        gen_pack, sim_embs, np.asarray(sim_labels).ravel(), X_val, night_reference
    )
    X = np.concatenate([X_train, gen_X, sim_X])
    y = np.concatenate([y_train, gen_y, sim_y])
    gen_weights, sim_weights = _balanced_weights(gen_y), _balanced_weights(sim_y)
    n_real = len(y_train)

    # More strongly regularize unusually variable channels, such as static scene context.
    channel_std = X_train.std(axis=0)
    typical_std = max(float(np.median(channel_std)), 1e-6)
    shrink = np.minimum(1.0, 1.25 * typical_std / np.maximum(channel_std, 1e-6))
    signal = np.maximum.reduce([
        _channel_signal(X_train, y_train),
        _channel_signal(gen_X, gen_y),
        _channel_signal(sim_X, sim_y),
    ])
    signal_scale = np.clip(signal / 0.6, 0.15, 1.0)

    best_score, best_head, best_threshold = _recipe_validation(
        baseline, X_val, y_val, val_slices, float(baseline_day[0])
    )
    if len(gen_y) and len(sim_y):
        gen_shares = (0.0, 0.35, 0.7, 1.0)
    else:
        gen_shares = (float(len(gen_y) > 0),)
    alphas = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75) if len(gen_y) or len(sim_y) else (0.0,)

    for scale in (np.ones(X.shape[1]), shrink ** 2, shrink * signal_scale):
        for alpha in alphas:
            for gen_share in (gen_shares if alpha else (0.0,)):
                # Separate class and source balance while preserving the real-only budget.
                weights = np.concatenate([
                    np.full(n_real, 1.0 - alpha),
                    gen_weights * (alpha * n_real * gen_share / max(gen_weights.sum(), 1.0)),
                    sim_weights * (alpha * n_real * (1.0 - gen_share) / max(sim_weights.sum(), 1.0)),
                ])
                head = train_detector_head(X * scale, y, weights)
                head = DetectorHead(head.w * scale, head.b)
                score, candidate, threshold = _recipe_validation(
                    head, X_val, y_val, val_slices, float(baseline_day[0])
                )
                if score > best_score:
                    best_score, best_head, best_threshold = score, candidate, threshold

    return {"w": best_head.w, "b": best_head.b, "threshold": best_threshold}
