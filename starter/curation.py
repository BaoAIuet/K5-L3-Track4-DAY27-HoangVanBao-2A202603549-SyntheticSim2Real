"""CP3 · Khử mẫu gần trùng, chống rò rỉ tập kiểm định và tính cỡ mẫu hiệu dụng (ESS)."""
from __future__ import annotations

import math

import numpy as np


def _normalize_rows(embs: np.ndarray) -> np.ndarray:
    embs = np.asarray(embs, dtype=float)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    return embs / np.maximum(norms, 1e-12)


def cosine_sim_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Tính ma trận độ tương đồng cosine kích thước (N, M) giữa A (N, D) và B (M, D).

    An toàn với vector không (chia cho max(||v||_2, 1e-12)).
    Ví dụ: A = [[1, 0]], B = [[1, 1], [0, 2]] -> [[0.707107, 0.0]].
    """
    return _normalize_rows(A) @ _normalize_rows(B).T


def dedup_and_decontaminate(
    embs: np.ndarray,
    candidate_mask: np.ndarray,
    val_embs: np.ndarray,
    dup_thresh: float = 0.95,
    leak_thresh: float = 0.95,
) -> tuple[np.ndarray, dict]:
    """Khử rò rỉ sang tập kiểm định thật (decontamination) và khử trùng lặp nội bộ (near-dedup).

    Quy tắc theo thứ tự trên các mẫu có `candidate_mask[i] == True`:
        1. Chống rò rỉ: nếu độ tương đồng cosine lớn nhất giữa mẫu i và `val_embs` >= `leak_thresh`
           (khi `len(val_embs) > 0`), loại mẫu i và tăng `dropped_val_leak`.
        2. Khử trùng lặp tham lam theo thứ tự chỉ số tăng dần: duyệt các ứng viên còn lại,
           giữ mẫu i nếu chưa có mẫu nào đã giữ trước đó có cosine similarity với i >= `dup_thresh`;
           ngược lại loại mẫu i và tăng `dropped_duplicate`.

    Trả về `(final_keep_mask, stats)` với `stats` gồm:
        `candidates_in`, `dropped_val_leak`, `dropped_duplicate`, `kept_final`.
    """
    candidate_mask = np.asarray(candidate_mask, dtype=bool)
    candidates = np.flatnonzero(candidate_mask)
    candidates_in = len(candidates)
    normalized = _normalize_rows(np.asarray(embs)[candidates])
    if len(val_embs):
        similarity_to_val = normalized @ _normalize_rows(val_embs).T
        uncontaminated = ~np.any(similarity_to_val >= leak_thresh, axis=1)
        candidates = candidates[uncontaminated]
        normalized = normalized[uncontaminated]

    kept = []
    for i, sample in enumerate(normalized):
        if not np.any(normalized[kept] @ sample >= dup_thresh):
            kept.append(i)

    final_keep = np.zeros_like(candidate_mask)
    final_keep[candidates[kept]] = True
    return final_keep, {
        "candidates_in": candidates_in,
        "dropped_val_leak": candidates_in - len(candidates),
        "dropped_duplicate": len(candidates) - len(kept),
        "kept_final": len(kept),
    }


def effective_sample_size(weights: np.ndarray) -> float:
    """Tính cỡ mẫu hiệu dụng Kish: ESS = (sum w_i)^2 / sum(w_i^2) cho trọng số không âm.

    Ví dụ (Slide 95): 980 mẫu trọng số 1 và 20 mẫu hiếm lặp lại ×10 (trọng số 10):
    tổng số lượt mẫu = 1180, nhưng sum(w^2) = 980 + 2000 = 2980 -> ESS = 1180^2 / 2980 ≈ 467.25.
    Trả về 0.0 nếu mảng rỗng hoặc tổng trọng số <= 0.
    """
    weights = np.asarray(weights, dtype=float).ravel()
    scale = weights.max(initial=0.0)
    if scale <= 0:
        return 0.0
    # Kish ESS is invariant to a common scale. Normalize to keep the squares finite.
    scaled_weights = weights / scale
    total = scaled_weights.sum()
    return float(total ** 2 / np.dot(scaled_weights, scaled_weights)) if total > 0 else 0.0


def select_informative_budget(
    labels: np.ndarray,
    v1_probs: np.ndarray,
    keep_mask: np.ndarray,
    budget_k: int = 120,
    min_class_ratio: float = 0.40,
) -> np.ndarray:
    """Chọn tối đa `budget_k` mẫu hữu ích nhất (bất định cao nhất) từ các mẫu đã qua lọc `keep_mask`,
    đồng thời bảo đảm cân bằng lớp (Active / Hard-Example Curation dưới ngân sách cố định).

    Độ bất định của mẫu i dưới model hiện tại `v1`: `u_i = 1.0 - |2 * p_i - 1.0|` (cao nhất bằng 1.0 khi p = 0.5).
    Quy tắc chọn tất định:
        1. Chỉ xét các chỉ số `i` có `keep_mask[i] == True`. Nếu tổng số ứng viên <= `budget_k`, giữ toàn bộ.
        2. Tách ứng viên thành 2 nhóm `pos` (`label == 1`) và `neg` (`label == 0`), mỗi nhóm sắp xếp theo
           `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        3. Định mức tối thiểu mỗi lớp: `q = int(math.floor(budget_k * min_class_ratio))`.
           Lấy trước tối đa `q` mẫu đầu từ `pos` và tối đa `q` mẫu đầu từ `neg`.
        4. Phần ngân sách còn dư (`budget_k - len(chosen)`) lấy tiếp từ các ứng viên chưa chọn của cả hai lớp
           theo `u_i` GIẢM DẦN (hoà thì chỉ số `i` nhỏ hơn đứng trước).
        5. Trả về mảng bool `selected_mask` dài bằng `len(labels)`.
    """
    labels = np.asarray(labels)
    keep_mask = np.asarray(keep_mask, dtype=bool)
    candidates = np.flatnonzero(keep_mask)
    if len(candidates) <= budget_k:
        return keep_mask.copy()

    selected = np.zeros_like(keep_mask)
    if budget_k <= 0:
        return selected

    uncertainty = 1.0 - np.abs(2.0 * np.asarray(v1_probs)[candidates] - 1.0)
    ranked = candidates[np.argsort(-uncertainty, kind="stable")]
    quota = min(budget_k // 2, max(0, math.floor(budget_k * min_class_ratio)))
    for label in (1, 0):
        selected[ranked[labels[ranked] == label][:quota]] = True

    slots = budget_k - int(np.count_nonzero(selected))
    selected[ranked[~selected[ranked]][:slots]] = True
    return selected
