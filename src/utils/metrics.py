import numpy as np
from ..data.dataset import CLASS_NAMES


def box_iou_2d(box_a: dict, box_b: dict) -> float:
    """Approximate IoU between two oriented BEV boxes using axis-aligned approximation."""
    def aabb(b):
        half_l, half_w = b["l"] / 2, b["w"] / 2
        # Axis-aligned bounding box of the rotated box
        cos_h, sin_h = abs(np.cos(b["heading"])), abs(np.sin(b["heading"]))
        half_x = half_l * cos_h + half_w * sin_h
        half_y = half_l * sin_h + half_w * cos_h
        return b["cx"] - half_x, b["cy"] - half_y, b["cx"] + half_x, b["cy"] + half_y

    ax1, ay1, ax2, ay2 = aabb(box_a)
    bx1, by1, bx2, by2 = aabb(box_b)

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter + 1e-6

    return float(inter / union)


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute AP using 11-point interpolation."""
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        p = precisions[recalls >= t]
        ap += (p.max() if len(p) > 0 else 0.0)
    return ap / 11.0


def evaluate_boxes(pred_boxes_list: list, gt_boxes_list: list,
                   iou_thresh: float = 0.3) -> dict:
    """
    Compute per-class AP and mAP over a list of scenes.

    Args:
        pred_boxes_list: list of list-of-dicts (one per scene) — model predictions
        gt_boxes_list:   list of list-of-dicts (one per scene) — ground truth
        iou_thresh: IoU threshold to count a detection as TP

    Returns:
        dict with per-class AP and overall mAP
    """
    # Collect all predictions and GT per class
    class_preds = {c: [] for c in CLASS_NAMES}   # (score, is_tp)
    class_n_gt  = {c: 0  for c in CLASS_NAMES}

    for preds, gts in zip(pred_boxes_list, gt_boxes_list):
        # Count GT per class
        for gt in gts:
            cn = gt.get("class_name")
            if cn in class_n_gt:
                class_n_gt[cn] += 1

        # Match predictions to GT (greedy by score, highest first)
        matched_gt = set()
        sorted_preds = sorted(preds, key=lambda x: -x.get("score", 1.0))

        for pred in sorted_preds:
            cn = pred.get("class_name")
            if cn not in class_preds:
                continue
            score = pred.get("score", 1.0)

            # Find best matching unmatched GT of same class
            best_iou, best_idx = 0.0, -1
            for gi, gt in enumerate(gts):
                if gt.get("class_name") != cn:
                    continue
                if gi in matched_gt:
                    continue
                iou = box_iou_2d(pred, gt)
                if iou > best_iou:
                    best_iou, best_idx = iou, gi

            is_tp = (best_iou >= iou_thresh)
            if is_tp:
                matched_gt.add(best_idx)
            class_preds[cn].append((score, int(is_tp)))

    # Compute AP per class
    results = {}
    valid_classes = []
    for cn in CLASS_NAMES:
        n_gt = class_n_gt[cn]
        if n_gt == 0:
            results[f"AP_{cn}"] = float("nan")
            continue

        preds = class_preds[cn]
        if not preds:
            results[f"AP_{cn}"] = 0.0
            valid_classes.append(cn)
            continue

        preds.sort(key=lambda x: -x[0])
        tps = np.array([p[1] for p in preds], dtype=float)
        cum_tp = np.cumsum(tps)
        cum_fp = np.cumsum(1 - tps)

        recalls    = cum_tp / (n_gt + 1e-6)
        precisions = cum_tp / (cum_tp + cum_fp + 1e-6)

        ap = compute_ap(recalls, precisions)
        results[f"AP_{cn}"] = ap
        valid_classes.append(cn)

    # mAP over classes that have GT
    ap_vals = [results[f"AP_{cn}"] for cn in valid_classes
               if not np.isnan(results[f"AP_{cn}"])]
    results["mAP"] = float(np.mean(ap_vals)) if ap_vals else 0.0
    results["iou_thresh"] = iou_thresh
    return results


def print_metrics(metrics: dict):
    print(f"\n{'─'*40}")
    print(f"  mAP @ IoU={metrics['iou_thresh']:.2f}:  {metrics['mAP']*100:.1f}%")
    for cn in CLASS_NAMES:
        key = f"AP_{cn}"
        val = metrics.get(key, float("nan"))
        bar = ("█" * int(val * 20)).ljust(20) if not np.isnan(val) else " (no GT)"
        print(f"  {cn:15s} {bar}  {val*100:.1f}%" if not np.isnan(val)
              else f"  {cn:15s}  —  (no GT in eval set)")
    print(f"{'─'*40}\n")
