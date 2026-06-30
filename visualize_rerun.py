"""
Radar visualization using Rerun — the best interactive sensor data viewer.

Features:
  - Timeline scrubber to play through all frames
  - 3D point cloud + camera image side by side
  - Bounding boxes per frame
  - Color by class / RCS / velocity
  - Ego vehicle path trail

Usage:
    python visualize_rerun.py                          # sequence_1
    python visualize_rerun.py --seq sequence_125       # different sequence
    python visualize_rerun.py --max-frames 300         # quick preview
    python visualize_rerun.py --find-class cyclist
    python visualize_rerun.py --color rcs
    
"""
import argparse, os, sys, json
import numpy as np
import h5py
import rerun as rr
import rerun.blueprint as rrb  # noqa

sys.path.insert(0, os.path.dirname(__file__))

from src.data.dataset import RadarScenesDataset, LABEL_MAP
from src.data.label_gen import generate_boxes_from_points, box_corners_2d
from src.utils.scene_finder import find_scenes_with_class

# Class colors (R,G,B 0-255)
CLASS_RGBA = {
    "car":           [60,  160, 255, 220],
    "pedestrian":    [255, 140,  30, 220],
    "cyclist":       [30,  255, 150, 220],
    "large_vehicle": [255,  60, 200, 220],
    "noise":         [80,   80,  80, 120],
    "unknown":       [180, 180,  50, 150],
}
LABEL_TO_CLASS = {0:"noise",1:"pedestrian",2:"cyclist",7:"large_vehicle",10:"unknown",11:"car"}


def rcs_to_color(rcs_vals):
    """Map RCS (dB) to RGBA — bright white = strong, deep blue = weak."""
    lo = np.percentile(rcs_vals, 5)
    hi = np.percentile(rcs_vals, 95)
    t  = np.clip((rcs_vals - lo) / (hi - lo + 1e-6), 0, 1)
    r  = (t ** 0.5 * 200).astype(np.uint8)
    g  = (t ** 0.6 * 220).astype(np.uint8)
    b  = (80 + t * 175).astype(np.uint8)
    a  = np.full(len(rcs_vals), 220, dtype=np.uint8)
    return np.stack([r, g, b, a], axis=1)


def velocity_to_color(vr_vals):
    """Red = approaching, blue = receding, white = stationary."""
    vmax = np.percentile(np.abs(vr_vals), 95) + 0.1
    t = np.clip(vr_vals / vmax, -1.0, 1.0)
    r = np.clip(-t * 255, 0, 255).astype(np.uint8)
    g = np.clip((1 - np.abs(t)) * 200, 0, 255).astype(np.uint8)
    b = np.clip( t * 255, 0, 255).astype(np.uint8)
    a = np.full(len(vr_vals), 220, dtype=np.uint8)
    return np.stack([r, g, b, a], axis=1)


def class_to_color(label_ids):
    colors = np.zeros((len(label_ids), 4), dtype=np.uint8)
    for lid, cname in LABEL_TO_CLASS.items():
        mask = label_ids == lid
        colors[mask] = CLASS_RGBA[cname]
    return colors


def log_frame(points, frame_idx, color_by, show_boxes):
    """Log one radar frame to Rerun."""
    if len(points) == 0:
        return

    # Use only current sweep (age=0) for clarity
    cur = points[:, 5] == 0
    pts = points[cur] if cur.sum() > 0 else points

    x   = pts[:, 0].astype(np.float32)
    y   = pts[:, 1].astype(np.float32)
    vr  = pts[:, 2].astype(np.float32)
    rcs = pts[:, 3].astype(np.float32)
    lbl = pts[:, 6].astype(int)

    xyz = np.stack([x, y, np.zeros(len(x))], axis=1)

    if color_by == "class":
        colors = class_to_color(lbl)
    elif color_by == "rcs":
        colors = rcs_to_color(rcs)
    else:
        colors = velocity_to_color(vr)

    # Radii: scale by RCS so stronger reflections appear bigger
    rcs_norm = np.clip((rcs - rcs.min()) / (rcs.max() - rcs.min() + 1e-6), 0, 1)
    radii = (0.3 + rcs_norm * 0.7).astype(np.float32)

    rr.log("radar/points", rr.Points3D(
        positions=xyz,
        colors=colors,
        radii=radii,
        labels=[LABEL_TO_CLASS.get(int(l), "?") for l in lbl],
    ))

    # Bounding boxes
    if show_boxes:
        boxes = generate_boxes_from_points(points)
        for box in boxes:
            cx, cy = box["cx"], box["cy"]
            w, l   = box["w"],  box["l"]
            h = {"car":1.5,"pedestrian":1.8,"cyclist":1.6,"large_vehicle":2.8}.get(box["class_name"],1.5)
            col = CLASS_RGBA.get(box["class_name"], [200,200,200,200])
            dist = np.sqrt(cx**2 + cy**2)
            rr.log(
                f"radar/boxes/{box['class_name']}_{int(dist)}m",
                rr.Boxes3D(
                    centers=[[cx, cy, h/2]],
                    half_sizes=[[l/2, w/2, h/2]],
                    rotations=rr.RotationAxisAngle(axis=[0, 0, 1], angle=box["heading"]),
                    colors=[col[:3]],
                    labels=[f"{box['class_name']} {dist:.1f}m"],
                )
            )

    # Ego vehicle
    rr.log("radar/ego", rr.Points3D(
        positions=[[0, 0, 0.5]],
        colors=[[255, 255, 255, 255]],
        radii=[1.2],
    ))

    # Camera FOV lines
    fov_half = np.radians(30)
    fov_pts = np.array([
        [0, 0, 0],
        [50 * np.cos(fov_half),  50 * np.sin(fov_half),  0],
        [0, 0, 0],
        [50 * np.cos(-fov_half), 50 * np.sin(-fov_half), 0],
    ], dtype=np.float32)
    rr.log("radar/fov", rr.LineStrips3D(
        strips=[fov_pts[:2], fov_pts[2:]],
        colors=[[255, 220, 0, 180]],
    ))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",        default="data")
    parser.add_argument("--seq",         default="sequence_1")
    parser.add_argument("--ts",          default=None,
                        help="Show single timestamp. Omit for full timeline.")
    parser.add_argument("--img",         default=None,
                        help="Image filename (e.g. 156948506385.jpg). "
                             "Auto-finds the matching radar timestamp.")
    parser.add_argument("--max-frames",  type=int, default=100,
                        help="Frames to log. 100=~10s. 0=full sequence (slow).")
    parser.add_argument("--color",       default="class",
                        choices=["class", "rcs", "velocity"])
    parser.add_argument("--find-class",  default=None)
    parser.add_argument("--no-boxes",    action="store_true")
    parser.add_argument("--model",       default=None, help="Path to trained checkpoint")
    parser.add_argument("--sweeps",      type=int, default=2)
    args = parser.parse_args()

    if args.find_class:
        res = find_scenes_with_class(args.data, args.find_class, top_k=1)
        if res:
            args.seq, args.ts = res[0][0], res[0][1]
            print(f"Found: {args.seq} ts={args.ts}")

    # Resolve image filename → timestamp
    if args.img and not args.ts:
        import json as _json
        scenes_path = os.path.join(args.data, args.seq, "scenes.json")
        with open(scenes_path) as f:
            raw = _json.load(f)
        _scenes = raw.get("scenes", raw)
        # Find sensor_1 scenes whose image_name matches — pick the one with most radar points
        matched = [
            (ts, m) for ts, m in _scenes.items()
            if isinstance(m, dict)
            and m.get("image_name") == args.img
            and m.get("sensor_id") == 1
        ]
        if matched:
            # Pick timestamp with largest radar_indices span (most points)
            best = max(matched, key=lambda x: x[1].get("radar_indices", [0,0])[1]
                                              - x[1].get("radar_indices", [0,0])[0])
            args.ts = best[0]
            n_pts = best[1]["radar_indices"][1] - best[1]["radar_indices"][0]
            print(f"Image '{args.img}' → ts={args.ts}  ({n_pts} raw pts in this sweep)")
        else:
            print(f"WARNING: '{args.img}' not found in {args.seq}/scenes.json")
            print("Available images (first 5):")
            imgs = list(set(m.get("image_name","") for m in _scenes.values()
                           if isinstance(m, dict)))[:5]
            for i in imgs: print(f"  {i}")

    # Load dataset
    try:
        ds = RadarScenesDataset(args.data, split="train", n_sweeps=args.sweeps)
    except Exception:
        ds = RadarScenesDataset(args.data, split="validation", n_sweeps=args.sweeps)

    scenes = ds._seq_scenes.get(args.seq)
    if scenes is None:
        print(f"Sequence '{args.seq}' not found. Available: {ds.sequences[:5]}")
        sys.exit(1)

    # Init Rerun
    rr.init("RadarScenes", spawn=True)

    # Blueprint: camera image left, 3D radar right
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial2DView(name="Camera", origin="camera"),
            rrb.Spatial3DView(name="Radar 3D", origin="radar"),
            column_shares=[1, 2],
        ),
        collapse_panels=False,
    )
    rr.send_blueprint(blueprint)

    # Set world axes
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    # Get timestamps to log
    s1_ts = sorted(
        [ts for ts, m in scenes.items()
         if isinstance(m, dict) and m.get("sensor_id") == 1],
        key=int
    )

    if args.ts:
        # Single frame (--ts or --img resolved above)
        ts_list = [str(args.ts)]
    elif args.max_frames > 0:
        ts_list = s1_ts[:args.max_frames]
    else:
        ts_list = s1_ts

    print(f"Logging {len(ts_list)} frames from '{args.seq}'...")

    # Log camera image per frame (synced)
    cam_dir = os.path.join(args.data, args.seq, "camera")

    for i, ts in enumerate(ts_list):
        rr.set_time("frame", sequence=i)
        rr.set_time("timestamp", sequence=int(ts))

        points, _ = ds.get_scene(args.seq, ts)

        if i % 20 == 0:
            print(f"  frame {i+1}/{len(ts_list)}  ({len(points)} pts)")

        # Log synced camera image
        meta = scenes.get(ts, {})
        if isinstance(meta, dict) and meta.get("image_name"):
            img_path = os.path.join(cam_dir, meta["image_name"])
            if os.path.exists(img_path):
                from PIL import Image as PILImage
                rr.log("camera/image", rr.Image(np.array(PILImage.open(img_path))))

        log_frame(points, i, args.color, not args.no_boxes)

        # Model predictions (if checkpoint provided)
        if args.model and os.path.exists(args.model) and i == 0:
            import torch
            from src.model.radar_detector import RadarDetector
            from src.model.pillar_encoder import VoxelizerConfig
            from src.model.detection_head import decode_predictions
            device = "cpu"
            ckpt = torch.load(args.model, map_location=device)
            vcfg = VoxelizerConfig()
            from src.config import TrainConfig
            cfg = TrainConfig()
            vcfg = cfg.to_voxelizer_config()
            model = RadarDetector(vcfg, 4, dims=cfg.backbone_dims,
                                  depths=cfg.backbone_depths, heads=cfg.backbone_heads,
                                  neck_out=cfg.neck_out)
            model.load_state_dict(ckpt["model"])
            model.eval()
            pred_boxes = model.predict(points, device=device, score_thresh=0.2)
            for b in pred_boxes:
                rr.log(f"radar/predictions/{b['class_name']}_{int(np.sqrt(b['cx']**2+b['cy']**2))}m",
                    rr.Boxes3D(
                        centers=[[b["cx"], b["cy"], 0.75]],
                        half_sizes=[[b["l"]/2, b["w"]/2, 0.75]],
                        colors=[[255, 255, 0, 200]],
                        labels=[f"PRED {b['class_name']} {np.sqrt(b['cx']**2+b['cy']**2):.1f}m ({b['score']:.2f})"],
                    )
                )

    print(f"\nDone. Rerun viewer should be open.")
    print("Use the timeline at the bottom to scrub through frames.")


if __name__ == "__main__":
    main()
