"""
Training + evaluation script for RadarDetector on RadarScenes.

Quick CPU run (5 sequences, ~10 min/epoch):
    python train.py --max-seqs 5 --epochs 20

Full training:
    python train.py --epochs 30

Resume from checkpoint:
    python train.py --resume checkpoints/epoch_010.pth --max-seqs 5 --epochs 20
"""
import argparse
import os
import time
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset as TorchDataset

from src.config import TrainConfig
from src.data.dataset import RadarScenesDataset
from src.data.label_gen import generate_boxes_from_points
from src.model.pillar_encoder import voxelize
from src.model.radar_detector import RadarDetector
from src.model.detection_head import generate_heatmap, detection_loss, decode_predictions
from src.utils.metrics import evaluate_boxes, print_metrics


class DetectionDataset(TorchDataset):
    def __init__(self, radar_ds: RadarScenesDataset, cfg: TrainConfig):
        self.ds = radar_ds
        self.cfg = cfg

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        points, _ = self.ds[idx]
        if len(points) == 0:
            points = np.zeros((1, 8), dtype=np.float32)
        boxes = generate_boxes_from_points(points, min_pts=self.cfg.min_pts_per_box)
        return points, boxes


def collate_fn(batch):
    return list(zip(*batch))


def train_epoch(model, loader, optimizer, device, cfg, vcfg):
    model.train()
    bev_h = int((cfg.y_range[1] - cfg.y_range[0]) / cfg.voxel_size)
    bev_w = int((cfg.x_range[1] - cfg.x_range[0]) / cfg.voxel_size)
    total_loss = 0.0
    n_batches = 0

    for step, (points_list, boxes_list) in enumerate(loader):
        points_list = list(points_list)
        boxes_list  = list(boxes_list)
        B = len(points_list)

        pillars, mask, coords, n_pillars, _, _ = voxelize(points_list, vcfg)

        hm_b, off_b, sz_b, hd_b, vel_b, mk_b = [], [], [], [], [], []
        for boxes in boxes_list:
            hm, regs, reg_mask = generate_heatmap(
                boxes, bev_h, bev_w, cfg.voxel_size,
                cfg.x_range[0], cfg.y_range[0], cfg.num_classes
            )
            hm_b.append(hm); off_b.append(regs["offset"])
            sz_b.append(regs["size"]); hd_b.append(regs["heading"])
            vel_b.append(regs["velocity"]); mk_b.append(reg_mask)

        targets = {
            "heatmap":  torch.stack(hm_b).to(device),
            "offset":   torch.stack(off_b).to(device),
            "size":     torch.stack(sz_b).to(device),
            "heading":  torch.stack(hd_b).to(device),
            "velocity": torch.stack(vel_b).to(device),
        }
        reg_mask = torch.stack(mk_b).to(device)

        optimizer.zero_grad()
        preds = model(pillars.to(device), mask.to(device),
                      coords.to(device), n_pillars, B)
        losses = detection_loss(preds, targets, reg_mask)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        total_loss += losses["total"].item()
        n_batches  += 1

        if step % cfg.log_every == 0:
            print(f"  step {step:4d} | loss {losses['total'].item():.4f} "
                  f"| hm {losses['heatmap'].item():.4f} "
                  f"| size {losses.get('size', torch.tensor(0)).item():.4f}")

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def eval_epoch(model, loader, device, cfg):
    model.eval()
    pred_boxes_all, gt_boxes_all = [], []

    for points_list, boxes_list in loader:
        points_list = list(points_list)
        boxes_list  = list(boxes_list)
        B = len(points_list)

        vcfg = cfg.to_voxelizer_config()
        pillars, mask, coords, n_pillars, _, _ = voxelize(points_list, vcfg)
        preds = model(pillars.to(device), mask.to(device),
                      coords.to(device), n_pillars, B)

        for i in range(B):
            single = {k: v[i:i+1].cpu() for k, v in preds.items()}
            boxes = decode_predictions(
                single, cfg.voxel_size, cfg.x_range[0], cfg.y_range[0],
                score_thresh=cfg.score_thresh
            )
            pred_boxes_all.append(boxes)
            gt_boxes_all.append(list(boxes_list[i]))

    return evaluate_boxes(pred_boxes_all, gt_boxes_all, iou_thresh=cfg.iou_thresh)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",      default="data")
    parser.add_argument("--epochs",    type=int,   default=20)
    parser.add_argument("--batch-size",type=int,   default=2)
    parser.add_argument("--lr",        type=float, default=2e-3)
    parser.add_argument("--max-seqs",  type=int,   default=5,
                        help="Limit training to N sequences (0=all). "
                             "5 seqs ≈ 10 min/epoch on CPU.")
    parser.add_argument("--resume",    default=None)
    parser.add_argument("--device",    default="cpu")
    args = parser.parse_args()

    cfg = TrainConfig(
        data_root=args.data,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_sequences=args.max_seqs,
    )
    vcfg   = cfg.to_voxelizer_config()
    device = torch.device(args.device)
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)

    print(f"Device       : {device}")
    print(f"Voxel size   : {cfg.voxel_size}m  →  BEV "
          f"{int((cfg.y_range[1]-cfg.y_range[0])/cfg.voxel_size)}x"
          f"{int((cfg.x_range[1]-cfg.x_range[0])/cfg.voxel_size)}")
    print(f"Max sequences: {cfg.max_sequences or 'all'}")

    # ── Dataset ────────────────────────────────────────────────────────
    print("Loading dataset...")
    train_radar = RadarScenesDataset(cfg.data_root, split="train",  n_sweeps=cfg.n_sweeps)
    val_radar   = RadarScenesDataset(cfg.data_root, split="validation", n_sweeps=cfg.n_sweeps)

    if cfg.max_sequences > 0:
        train_radar.sequences = train_radar.sequences[:cfg.max_sequences]
        train_radar.scene_index = [(s, t) for s, t in train_radar.scene_index
                                   if s in train_radar.sequences]
        val_radar.sequences   = val_radar.sequences[:max(1, cfg.max_sequences // 4)]
        val_radar.scene_index = [(s, t) for s, t in val_radar.scene_index
                                 if s in val_radar.sequences]

    print(f"Train scenes : {len(train_radar.scene_index)}")
    print(f"Val   scenes : {len(val_radar.scene_index)}")

    train_ds = DetectionDataset(train_radar, cfg)
    val_ds   = DetectionDataset(val_radar,   cfg)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size, shuffle=False,
                              collate_fn=collate_fn, num_workers=0)

    # ── Model ──────────────────────────────────────────────────────────
    model = RadarDetector(
        vcfg, cfg.num_classes,
        dims=cfg.backbone_dims, depths=cfg.backbone_depths,
        heads=cfg.backbone_heads, neck_out=cfg.neck_out,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parameters   : {n_params:.1f}M")

    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.num_epochs)

    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}")

    # ── Training loop ──────────────────────────────────────────────────
    print("\nTraining started...\n")
    best_map = 0.0

    for epoch in range(start_epoch, cfg.num_epochs):
        t0 = time.time()
        avg_loss = train_epoch(model, train_loader, optimizer, device, cfg, vcfg)
        scheduler.step()
        elapsed = time.time() - t0

        print(f"Epoch {epoch+1:3d}/{cfg.num_epochs} | loss {avg_loss:.4f} | {elapsed:.0f}s")

        # Evaluation
        if (epoch + 1) % cfg.eval_every == 0 or epoch == cfg.num_epochs - 1:
            print("  Evaluating...")
            metrics = eval_epoch(model, val_loader, device, cfg)
            print_metrics(metrics)
            if metrics["mAP"] > best_map:
                best_map = metrics["mAP"]
                path = os.path.join(cfg.checkpoint_dir, "best.pth")
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "epoch": epoch, "metrics": metrics}, path)
                print(f"  New best mAP: {best_map*100:.1f}%  → saved {path}")

        # Periodic checkpoint
        if (epoch + 1) % cfg.save_every == 0:
            path = os.path.join(cfg.checkpoint_dir, f"epoch_{epoch+1:03d}.pth")
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "epoch": epoch}, path)
            print(f"  Checkpoint → {path}")

    print(f"\nDone. Best mAP: {best_map*100:.1f}%")


if __name__ == "__main__":
    main()
