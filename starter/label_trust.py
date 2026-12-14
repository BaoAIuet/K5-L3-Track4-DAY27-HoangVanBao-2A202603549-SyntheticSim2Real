"""CP2 · Cổng kiểm chứng độ tin cậy nhãn của dữ liệu AI sinh (Label Trust Filter)."""
from __future__ import annotations

import numpy as np


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Tính diện tích của mảng N hộp giới hạn [x1, y1, x2, y2].

    Hộp suy biến hoặc không hợp lệ (x2 <= x1 hoặc y2 <= y1, ví dụ [-1, -1, -1, -1]) phải có diện tích bằng 0.0.
    """
    boxes = np.asarray(boxes, dtype=float)
    sizes = np.maximum(boxes[:, 2:] - boxes[:, :2], 0.0)
    return sizes[:, 0] * sizes[:, 1]


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU (Intersection over Union) từng cặp giữa hai mảng hộp cùng kích thước (N, 4).

    Mỗi hàng có dạng [x1, y1, x2, y2]. Nếu một trong hai hộp có diện tích <= 0 (ví dụ hộp rỗng [-1, -1, -1, -1]),
    IoU của cặp đó bằng 0.0.

    Ví dụ:
        box_a = [[0, 0, 10, 10]], box_b = [[5, 0, 15, 10]]
        -> diện tích giao = 50, diện tích hợp = 100 + 100 - 50 = 150 -> IoU = 1/3 ≈ 0.333333.
    """
    boxes_a = np.asarray(boxes_a, dtype=float)
    boxes_b = np.asarray(boxes_b, dtype=float)
    intersection_boxes = np.column_stack((
        np.maximum(boxes_a[:, :2], boxes_b[:, :2]),
        np.minimum(boxes_a[:, 2:], boxes_b[:, 2:]),
    ))
    area_a = box_area(boxes_a)
    area_b = box_area(boxes_b)
    intersection_area = box_area(intersection_boxes)
    union_area = area_a + area_b - intersection_area
    valid = (area_a > 0.0) & (area_b > 0.0) & (union_area > 0.0)
    return np.divide(
        intersection_area, union_area, out=np.zeros_like(union_area), where=valid,
    )


def filter_label_trust(
    gen_pack: dict,
    min_iou: float = 0.60,
    min_score: float = 0.55,
    max_ghosts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Lọc mẫu AI sinh bị lỗi nhãn bằng detector độc lập (verifier).

    Xét từng mẫu theo đúng thứ tự ưu tiên loại trừ (mỗi mẫu bị loại chỉ tính vào nguyên nhân đầu tiên khớp):
        1. Thiếu vật ("missing_object"): `verifier_scores < min_score` HOẶC `box_area(verifier_boxes) <= 0`.
        2. Lệch hộp ("low_iou")        : `box_iou(prompt_boxes, verifier_boxes) < min_iou`.
        3. Thừa vật ma ("unlabeled_ghost"): `ghost_count > max_ghosts`.
        4. Các mẫu qua cả 3 cổng trên được giữ (`keep_mask[i] = True`).

    Trả về `(keep_mask, report)` với `report` gồm:
        `total`, `kept`, `retention_rate`, `dropped_missing`, `dropped_low_iou`, `dropped_ghost`.
    """
    verifier_boxes = gen_pack["verifier_boxes"]
    verifier_scores = np.asarray(gen_pack["verifier_scores"])
    ghost_count = np.asarray(gen_pack["ghost_count"])
    missing = (verifier_scores < min_score) | (box_area(verifier_boxes) <= 0.0)
    low_iou = ~missing & (box_iou(gen_pack["prompt_boxes"], verifier_boxes) < min_iou)
    ghost = ~(missing | low_iou) & (ghost_count > max_ghosts)
    keep = ~(missing | low_iou | ghost)
    total = len(keep)
    kept = int(np.count_nonzero(keep))
    return keep, {
        "total": total,
        "kept": kept,
        "retention_rate": kept / total if total else 0.0,
        "dropped_missing": int(np.count_nonzero(missing)),
        "dropped_low_iou": int(np.count_nonzero(low_iou)),
        "dropped_ghost": int(np.count_nonzero(ghost)),
    }


def audit_filter_quality(
    keep_mask: np.ndarray,
    audit_mask: np.ndarray,
    audit_is_clean: np.ndarray,
) -> dict:
    """Đo chất lượng cổng lọc trên tập con đã kiểm tay (human audit subset — Slide 75).

    Tham số:
        keep_mask      : mảng bool (N,) toàn bộ gen_pool từ filter_label_trust.
        audit_mask     : mảng bool (N,) đánh dấu M mẫu đã được người kiểm tay.
        audit_is_clean : mảng {0, 1} dài M (1 = mẫu thật sự sạch, 0 = mẫu lỗi nhãn).

    Trả về dict:
        - "kept_in_audit"          : số mẫu được giữ trong tập kiểm tay.
        - "clean_precision_kept"   : tỷ lệ mẫu sạch trong nhóm được giữ (0.0 nếu kept_in_audit == 0).
        - "dirty_rejection_recall" : tỷ lệ mẫu bẩn (audit_is_clean == 0) đã bị loại thành công (1.0 nếu không có mẫu bẩn).
        - "residual_noise_rate"    : 1.0 - clean_precision_kept (0.0 nếu kept_in_audit == 0).
    """
    kept = np.asarray(keep_mask, dtype=bool)[np.asarray(audit_mask, dtype=bool)]
    clean = np.asarray(audit_is_clean, dtype=bool)
    kept_count = int(np.count_nonzero(kept))
    dirty_count = int(np.count_nonzero(~clean))
    kept_dirty = int(np.count_nonzero(kept & ~clean))
    return {
        "kept_in_audit": kept_count,
        "clean_precision_kept": (kept_count - kept_dirty) / kept_count if kept_count else 0.0,
        "dirty_rejection_recall": (dirty_count - kept_dirty) / dirty_count if dirty_count else 1.0,
        "residual_noise_rate": kept_dirty / kept_count if kept_count else 0.0,
    }
