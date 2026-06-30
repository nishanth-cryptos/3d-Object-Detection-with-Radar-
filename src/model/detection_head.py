import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.dataset import CLASS_NAMES


class CenterPointHead(nn.Module):
    """
    CenterPoint-style detection head.
    Predicts per-class heatmaps + regression outputs per BEV cell.
    """

    def __init__(self, in_channels: int = 256, num_classes: int = 4):
        super().__init__()
        self.num_classes = num_classes

        def _head(out_ch):
            return nn.Sequential(
                nn.Conv2d(in_channels, 64, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, out_ch, 1),
            )

        self.heatmap = _head(num_classes)    # Gaussian heatmap per class
        self.offset = _head(2)               # Sub-pixel center offset (dx, dy)
        self.size = _head(2)                 # Box size (log_w, log_l)
        self.heading = _head(2)              # Heading (sin, cos)
        self.velocity = _head(2)             # Velocity (vx, vy)

        # Initialize heatmap bias to avoid early saturation
        nn.init.constant_(self.heatmap[-1].bias, -2.19)

    def forward(self, x: torch.Tensor) -> dict:
        """
        Args:
            x: [B, in_channels, H, W] BEV feature map
        Returns:
            dict with keys: heatmap, offset, size, heading, velocity
        """
        return {
            "heatmap": self.heatmap(x).sigmoid(),
            "offset": self.offset(x),
            "size": self.size(x),
            "heading": self.heading(x),
            "velocity": self.velocity(x),
        }


def gaussian_radius(det_size, min_overlap=0.7):
    """Compute Gaussian heatmap radius from box size (in voxels)."""
    h, w = det_size
    a1 = 1
    b1 = h + w
    c1 = h * w * (1 - min_overlap) / (1 + min_overlap)
    sq1 = (b1 ** 2 - 4 * a1 * c1) ** 0.5
    r1 = (b1 - sq1) / 2
    return max(0, int(r1))


def generate_heatmap(boxes, bev_h, bev_w, voxel_size, x_min, y_min, num_classes=4):
    """
    Generate Gaussian heatmaps and regression targets from bounding boxes.

    Args:
        boxes: list of box dicts from label_gen.generate_boxes_from_points
        bev_h, bev_w: BEV grid dimensions
        voxel_size: meters per cell
        x_min, y_min: BEV origin offsets
        num_classes: number of object classes

    Returns:
        heatmap: [num_classes, bev_h, bev_w]
        reg_targets: dict of regression arrays
        reg_mask: [bev_h, bev_w] bool
    """
    import numpy as np

    heatmap = torch.zeros(num_classes, bev_h, bev_w)
    offset_map = torch.zeros(2, bev_h, bev_w)
    size_map = torch.zeros(2, bev_h, bev_w)
    heading_map = torch.zeros(2, bev_h, bev_w)
    velocity_map = torch.zeros(2, bev_h, bev_w)
    mask = torch.zeros(bev_h, bev_w, dtype=torch.bool)

    for box in boxes:
        col = int((box["cx"] - x_min) / voxel_size)
        row = int((box["cy"] - y_min) / voxel_size)

        if not (0 <= row < bev_h and 0 <= col < bev_w):
            continue

        cls = box["class_id"]
        w_cell = max(1, int(box["w"] / voxel_size))
        l_cell = max(1, int(box["l"] / voxel_size))
        r = gaussian_radius((l_cell, w_cell))

        # Draw Gaussian
        _draw_gaussian(heatmap[cls], row, col, max(1, r))

        # Regression targets at center cell
        cx_exact = (box["cx"] - x_min) / voxel_size
        cy_exact = (box["cy"] - y_min) / voxel_size
        offset_map[0, row, col] = cx_exact - col
        offset_map[1, row, col] = cy_exact - row
        size_map[0, row, col] = np.log(max(box["w"], 0.1))
        size_map[1, row, col] = np.log(max(box["l"], 0.1))
        heading_map[0, row, col] = np.sin(box["heading"])
        heading_map[1, row, col] = np.cos(box["heading"])
        velocity_map[0, row, col] = box["vx"]
        velocity_map[1, row, col] = box["vy"]
        mask[row, col] = True

    return heatmap, {"offset": offset_map, "size": size_map,
                     "heading": heading_map, "velocity": velocity_map}, mask


def _draw_gaussian(heatmap, cy, cx, radius):
    """Draw a 2D Gaussian on a heatmap tensor at (cy, cx)."""
    H, W = heatmap.shape
    x = torch.arange(W, dtype=torch.float32).unsqueeze(0) - cx
    y = torch.arange(H, dtype=torch.float32).unsqueeze(1) - cy
    dist_sq = x ** 2 + y ** 2
    sigma = radius / 3.0
    gaussian = torch.exp(-dist_sq / (2 * sigma ** 2))
    heatmap[:] = torch.maximum(heatmap, gaussian)


def focal_loss(pred: torch.Tensor, gt: torch.Tensor, alpha=2.0, beta=4.0) -> torch.Tensor:
    """Modified focal loss for heatmap regression (CornerNet style).
    Normalized by total cells (not just positives) to keep scale stable with sparse radar data.
    """
    pos_mask = gt.eq(1).float()
    neg_mask = gt.lt(1).float()
    neg_weights = (1 - gt) ** beta

    pos_loss = -(pred + 1e-6).log() * (1 - pred) ** alpha * pos_mask
    neg_loss = -(1 - pred + 1e-6).log() * pred ** alpha * neg_weights * neg_mask

    # Normalise by total elements — keeps loss in a predictable range regardless of n_pos
    n_total = float(pred.numel())
    return (pos_loss.sum() + neg_loss.sum()) / n_total


def detection_loss(preds: dict, targets: dict, reg_mask: torch.Tensor) -> dict:
    """
    Compute total detection loss.

    Args:
        preds: model output dict
        targets: dict with heatmap + regression targets
        reg_mask: [B, H, W] bool mask of positive cells

    Returns:
        dict of individual losses and total loss
    """
    hm_loss = focal_loss(preds["heatmap"], targets["heatmap"])
    losses = {"heatmap": hm_loss}
    # Use a plain float accumulator to avoid in-place tensor modification
    total = hm_loss

    for key in ["offset", "size", "heading", "velocity"]:
        if key in preds and key in targets:
            pred_k = preds[key]
            gt_k = targets[key].to(pred_k.device)
            mask = reg_mask.to(pred_k.device).unsqueeze(1).float()
            n_pos = mask.sum().clamp(min=1)
            loss_k = (F.l1_loss(pred_k, gt_k, reduction="none") * mask).sum() / n_pos
            losses[key] = loss_k
            total = total + loss_k   # new tensor each time — avoids in-place aliasing

    losses["total"] = total
    return losses


def decode_predictions(preds: dict, voxel_size: float, x_min: float, y_min: float,
                       score_thresh: float = 0.3, max_dets: int = 100):
    """
    Decode heatmap + regression outputs to bounding box list.

    Args:
        preds: model output dict (single item, no batch dim)
        voxel_size, x_min, y_min: BEV grid params
        score_thresh: minimum heatmap score
        max_dets: max detections to return

    Returns:
        list of box dicts compatible with viz.py
    """
    import numpy as np

    heatmap = preds["heatmap"][0].detach()
    offset = preds["offset"][0].detach()
    size_pred = preds["size"][0].detach()
    heading = preds["heading"][0].detach()
    velocity = preds["velocity"][0].detach()

    num_classes, H, W = heatmap.shape

    # Simple NMS: local max pooling
    hm_max = F.max_pool2d(heatmap.unsqueeze(0), kernel_size=3, stride=1, padding=1)[0]
    keep = (heatmap == hm_max) & (heatmap >= score_thresh)

    boxes = []
    from ..data.dataset import CLASS_NAMES as _CLASS_NAMES
    for cls_id in range(num_classes):
        positions = keep[cls_id].nonzero(as_tuple=False)  # [K, 2] (row, col)
        if len(positions) == 0:
            continue

        scores = heatmap[cls_id][positions[:, 0], positions[:, 1]].detach().cpu().numpy()
        # Sort by score and keep top detections
        order = np.argsort(-scores)[:max_dets]
        positions = positions[order]
        scores = scores[order]

        for i, (row, col) in enumerate(positions):
            row, col = int(row), int(col)
            dx = float(offset[0, row, col])
            dy = float(offset[1, row, col])
            cx = (col + dx) * voxel_size + x_min
            cy = (row + dy) * voxel_size + y_min

            w = float(size_pred[0, row, col].exp().clamp(0.1, 20))
            l = float(size_pred[1, row, col].exp().clamp(0.1, 50))
            sin_h = float(heading[0, row, col])
            cos_h = float(heading[1, row, col])
            angle = np.arctan2(sin_h, cos_h)

            vx = float(velocity[0, row, col])
            vy = float(velocity[1, row, col])

            boxes.append({
                "cx": cx, "cy": cy, "w": w, "l": l,
                "heading": angle, "vx": vx, "vy": vy,
                "class_id": cls_id,
                "class_name": _CLASS_NAMES[cls_id],
                "score": float(scores[i]),
            })

    return boxes
