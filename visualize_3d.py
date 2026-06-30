"""
Interactive 3D radar scene visualizer.

Usage:
    python visualize_3d.py                              # random scene
    python visualize_3d.py --seq sequence_1             # specific sequence
    python visualize_3d.py --seq sequence_1 --ts <ts>  # specific timestamp
    python visualize_3d.py --find-class cyclist         # auto-find best cyclist scene
    python visualize_3d.py --find-class pedestrian
    python visualize_3d.py --find-class large_vehicle
    python visualize_3d.py --find-class diverse         # scene with most class variety
    python visualize_3d.py --color velocity             # color points by Doppler velocity
    python visualize_3d.py --bev                        # 2D bird's-eye view
    python visualize_3d.py --model checkpoints/epoch_030.pth  # overlay model predictions
    python visualize_3d.py --output out.html            # save instead of opening browser
"""
import argparse
import os
import sys
import random

sys.path.insert(0, os.path.dirname(__file__))

from src.data.dataset import RadarScenesDataset, LABEL_MAP
from src.data.label_gen import generate_boxes_from_points
from src.utils.viz import visualize_scene_3d, visualize_bev
from src.utils.scene_finder import find_scenes_with_class, find_diverse_scene


def main():
    parser = argparse.ArgumentParser(description="Interactive 3D radar visualization")
    parser.add_argument("--data", default="data")
    parser.add_argument("--seq", default=None, help="Sequence name")
    parser.add_argument("--ts", default=None, help="Timestamp string")
    parser.add_argument("--split", default="train", choices=["train", "validation"])
    parser.add_argument(
        "--find-class", default=None, metavar="CLASS",
        help="Auto-scan dataset and pick best scene for this class. "
             "Options: car | pedestrian | cyclist | large_vehicle | diverse"
    )
    parser.add_argument("--color", default="class",
                        choices=["class", "velocity", "rcs", "sensor"])
    parser.add_argument("--sweeps", type=int, default=1)
    parser.add_argument("--model", default=None)
    parser.add_argument("--bev", action="store_true")
    parser.add_argument("--no-boxes", action="store_true")
    parser.add_argument("--no-arrows", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    # ── Auto-find scene if --find-class is given ──────────────────────
    if args.find_class:
        if args.find_class == "diverse":
            print(f"Scanning '{args.data}' for most diverse scene...")
            result = find_diverse_scene(args.data, split=args.split)
            if result is None:
                print("ERROR: No diverse scene found in this dataset.")
                sys.exit(1)
            args.seq, args.ts, class_counts = result
            print(f"Found: {args.seq} ts={args.ts} | classes: {class_counts}")
        else:
            valid = [k for k in LABEL_MAP.values() if k not in ("noise", "unknown")]
            if args.find_class not in valid:
                print(f"ERROR: Unknown class '{args.find_class}'. Choose from: {valid}")
                sys.exit(1)
            print(f"Scanning '{args.data}' for best '{args.find_class}' scene...")
            results = find_scenes_with_class(
                args.data, args.find_class, split=args.split, min_pts=3, top_k=1
            )
            if not results:
                print(f"ERROR: No scene with '{args.find_class}' found in split='{args.split}'.")
                sys.exit(1)
            args.seq, args.ts, count = results[0]
            print(f"Found: {args.seq} ts={args.ts} | {count} '{args.find_class}' points")

    # ── Load dataset ──────────────────────────────────────────────────
    print(f"Loading dataset from '{args.data}'...")
    ds = RadarScenesDataset(args.data, split=args.split, n_sweeps=args.sweeps)

    if not ds.sequences:
        print(f"ERROR: No sequences found for split='{args.split}'.")
        sys.exit(1)

    # Pick sequence
    if args.seq:
        if args.seq not in ds._seq_scenes:
            print(f"ERROR: '{args.seq}' not in dataset. Available: {ds.sequences[:5]} ...")
            sys.exit(1)
        seq_name = args.seq
    else:
        seq_name = random.choice(ds.sequences)
    print(f"Sequence: {seq_name}")

    # Pick timestamp
    scenes = ds._seq_scenes[seq_name]
    sensor1_ts = [ts for ts, m in scenes.items() if isinstance(m, dict) and m.get("sensor_id") == 1]
    if not sensor1_ts:
        sensor1_ts = [ts for ts, m in scenes.items() if isinstance(m, dict)][:1]

    if args.ts:
        ts = str(args.ts)
        if ts not in scenes:
            print(f"WARNING: ts '{ts}' not found in {seq_name}, picking random.")
            ts = random.choice(sensor1_ts)
    else:
        ts = random.choice(sensor1_ts)
    print(f"Timestamp: {ts}")

    # ── Load points ───────────────────────────────────────────────────
    points, _ = ds.get_scene(seq_name, ts)
    print(f"Loaded {len(points)} radar points")

    if len(points) == 0:
        print("WARNING: No points in this scene.")
        sys.exit(0)

    # Print label breakdown
    import numpy as np
    label_ids = points[:, 6].astype(int)
    for lid, name in LABEL_MAP.items():
        cnt = int((label_ids == lid).sum())
        if cnt > 0:
            print(f"  {name}: {cnt} pts")

    # ── Ground-truth boxes ────────────────────────────────────────────
    boxes = None if args.no_boxes else generate_boxes_from_points(points)
    if boxes:
        from collections import Counter
        cls_counts = Counter(b["class_name"] for b in boxes)
        print(f"GT boxes: {len(boxes)} — {dict(cls_counts)}")

    # ── Model predictions (optional) ──────────────────────────────────
    pred_boxes = None
    if args.model and os.path.exists(args.model):
        import torch
        from src.model.radar_detector import RadarDetector
        from src.model.pillar_encoder import VoxelizerConfig
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading model from {args.model}...")
        ckpt = torch.load(args.model, map_location=device)
        model = RadarDetector(VoxelizerConfig()).to(device)
        model.load_state_dict(ckpt["model"])
        pred_boxes = model.predict(points, device=device)
        print(f"Predicted {len(pred_boxes)} boxes")

    # ── Build and show figure ─────────────────────────────────────────
    title = f"{seq_name} | ts={ts} | {len(points)} points"
    if args.bev:
        fig = visualize_bev(points, boxes=boxes, pred_boxes=pred_boxes, title=title)
    else:
        fig = visualize_scene_3d(
            points, boxes=boxes, pred_boxes=pred_boxes,
            color_by=args.color, title=title,
            show_velocity_arrows=not args.no_arrows,
        )

    if args.output:
        fig.write_html(args.output)
        print(f"Saved to {args.output}")
    else:
        print("Opening browser...")
        fig.show()


if __name__ == "__main__":
    main()
