"""
Single-frame radar visualization in Open3D — top-down BEV view.
Designed for comparing with LiDAR on the same image.

Usage:
    python visualize_single_frame.py                          # 000008.jpg scene
    python visualize_single_frame.py --ts 156862647501        # specific timestamp
    python visualize_single_frame.py --seq sequence_100 --find-class cyclist
    python visualize_single_frame.py --sweeps 5               # stack 5 frames for density
"""
import argparse, os, sys, json
import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.dirname(__file__))

from src.data.dataset import RadarScenesDataset, LABEL_MAP
from src.data.label_gen import generate_boxes_from_points, box_corners_2d
from src.utils.scene_finder import find_scenes_with_class

CLASS_COLORS = {
    "car":           [0.3, 0.7, 1.0],   # light blue
    "pedestrian":    [1.0, 0.55, 0.1],  # orange
    "cyclist":       [0.1, 1.0, 0.6],   # green
    "large_vehicle": [1.0, 0.2, 0.8],   # pink/magenta
    "noise":         [0.2, 0.2, 0.2],   # dark gray
    "unknown":       [0.5, 0.5, 0.0],   # olive
}
LABEL_ID_TO_CLASS = {0:"noise", 1:"pedestrian", 2:"cyclist", 7:"large_vehicle", 10:"unknown", 11:"car"}


def make_distance_rings(max_range=80, steps=[10,20,30,40,50,60,70,80], n_seg=64):
    """Concentric distance rings centred on ego."""
    geometries = []
    for r in steps:
        angles = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
        pts    = np.stack([r * np.cos(angles), r * np.sin(angles),
                           np.zeros(n_seg)], axis=1)
        lines  = [[i, (i + 1) % n_seg] for i in range(n_seg)]
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(pts)
        ls.lines  = o3d.utility.Vector2iVector(lines)
        alpha = 0.08 + 0.04 * (r / max_range)
        ls.paint_uniform_color([alpha, alpha * 1.5, alpha * 2.5])
        geometries.append(ls)
    return geometries


def make_forward_arrow():
    """Arrow showing forward direction (positive X in ego frame)."""
    pts = np.array([[0,0,0],[15,0,0],[13,2,0],[15,0,0],[13,-2,0]], dtype=np.float64)
    lines = [[0,1],[1,2],[1,3],[1,4]]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(pts)
    ls.lines  = o3d.utility.Vector2iVector(lines)
    ls.paint_uniform_color([0.0, 1.0, 0.4])   # green = forward
    return ls


def make_fov_cone(fov_deg=60, length=50, n=40):
    """Yellow camera FOV cone."""
    half = np.radians(fov_deg / 2)
    angles = np.linspace(-half, half, n)
    pts = [[0, 0, 0]] + [[length * np.cos(a), length * np.sin(a), 0] for a in angles]
    lines = [[0, i+1] for i in range(n)] + [[i+1, i+2] for i in range(n-1)]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(pts, dtype=np.float64))
    ls.lines  = o3d.utility.Vector2iVector(lines)
    ls.paint_uniform_color([0.9, 0.8, 0.1])   # yellow
    return ls


def make_boxes(boxes):
    """Oriented bounding boxes as LineSet."""
    all_pts, all_lines, all_cols = [], [], []
    idx = 0
    for box in boxes:
        corners = box_corners_2d(box["cx"], box["cy"], box["w"], box["l"], box["heading"])
        h = {"car":1.5,"pedestrian":1.8,"cyclist":1.6,"large_vehicle":2.8}.get(box["class_name"],1.5)
        col = CLASS_COLORS.get(box["class_name"], [0.5,0.5,0.5])

        bot = [[c[0], c[1], 0.0] for c in corners]
        top = [[c[0], c[1], h]   for c in corners]
        all_pts.extend(bot + top)

        # bottom rectangle
        for i in range(4):
            all_lines.append([idx+i, idx+(i+1)%4])
            all_cols.append(col)
        # top rectangle
        for i in range(4):
            all_lines.append([idx+4+i, idx+4+(i+1)%4])
            all_cols.append(col)
        # pillars
        for i in range(4):
            all_lines.append([idx+i, idx+4+i])
            all_cols.append(col)
        idx += 8

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(all_pts, dtype=np.float64))
    ls.lines  = o3d.utility.Vector2iVector(all_lines)
    ls.colors = o3d.utility.Vector3dVector(all_cols)
    return ls


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",        default="data")
    parser.add_argument("--seq",         default="sequence_1")
    parser.add_argument("--ts",          default="156862647501",
                        help="Timestamp closest to 000008.jpg")
    parser.add_argument("--sweeps",      type=int, default=3,
                        help="Stack N sweeps for more density")
    parser.add_argument("--find-class",  default=None,
                        help="Auto-find best scene for this class")
    parser.add_argument("--no-boxes",    action="store_true")
    args = parser.parse_args()

    if args.find_class:
        print(f"Scanning for '{args.find_class}'...")
        res = find_scenes_with_class(args.data, args.find_class, top_k=1)
        if res:
            args.seq, args.ts = res[0][0], res[0][1]
            print(f"Found: {args.seq} ts={args.ts}")

    print(f"Loading scene {args.seq} / ts={args.ts} ...")
    ds = RadarScenesDataset(args.data, split="train", n_sweeps=args.sweeps)

    # Sequence might be in validation split too
    if args.seq not in ds._seq_scenes:
        ds2 = RadarScenesDataset(args.data, split="validation", n_sweeps=args.sweeps)
        if args.seq in ds2._seq_scenes:
            ds = ds2

    points, _ = ds.get_scene(args.seq, str(args.ts))
    print(f"Loaded {len(points)} radar points ({args.sweeps} sweeps)")

    # ── Point cloud ────────────────────────────────────────────────────
    x   = points[:, 0].astype(np.float64)
    y   = points[:, 1].astype(np.float64)
    rcs = points[:, 3].astype(np.float64)
    lbl = points[:, 6].astype(int)
    age = points[:, 5].astype(np.float64)   # 0=current, 1=prev sweep ...

    # Z = 0 (flat radar), fade older sweeps slightly
    z = np.zeros(len(x))
    xyz = np.stack([x, y, z], axis=1)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)

    # Color by class; fade older sweeps
    colors = np.zeros((len(x), 3))
    for lid, cname in LABEL_ID_TO_CLASS.items():
        mask = lbl == lid
        if mask.any():
            col = np.array(CLASS_COLORS[cname])
            fade = np.clip(1.0 - age[mask] * 0.3, 0.3, 1.0)[:, None]
            colors[mask] = col * fade
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # ── GT boxes ──────────────────────────────────────────────────────
    boxes = generate_boxes_from_points(points) if not args.no_boxes else []
    from collections import Counter
    print(f"GT boxes: {len(boxes)}  {dict(Counter(b['class_name'] for b in boxes))}")

    # ── Build scene ───────────────────────────────────────────────────
    geometries = [pcd]
    geometries += make_distance_rings()
    geometries.append(make_forward_arrow())
    geometries.append(make_fov_cone())

    if boxes:
        box_ls = make_boxes(boxes)
        geometries.append(box_ls)

    # Ego vehicle marker
    ego = o3d.geometry.TriangleMesh.create_sphere(radius=0.8)
    ego.paint_uniform_color([1.0, 1.0, 1.0])
    ego.compute_vertex_normals()
    geometries.append(ego)

    # ── Legend (printed to console since Open3D has no text overlay) ──
    print()
    print("  LEGEND")
    print("  ●  Light blue  = car")
    print("  ●  Orange      = pedestrian")
    print("  ●  Green       = cyclist")
    print("  ●  Pink        = large vehicle")
    print("  ── Yellow cone = camera FOV (~60°)")
    print("  ── Green arrow = forward direction")
    print("  ○  Rings       = 10m, 20m, 30m ... distance from ego")
    print()
    print("  Left-drag=rotate  Right-drag=pan  Scroll=zoom  R=reset  Q=quit")
    print()

    # ── Viewer ────────────────────────────────────────────────────────
    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name=f"Radar — {args.seq} | ts={args.ts} | {len(points)} pts",
        width=1400, height=800
    )
    for g in geometries:
        vis.add_geometry(g)

    opt = vis.get_render_option()
    opt.background_color = np.array([0.02, 0.02, 0.05])
    opt.point_size       = 5.0   # larger points for sparse radar

    # Top-down view
    ctr = vis.get_view_control()
    ctr.set_zoom(0.15)
    ctr.set_front([0.0, 0.0, -1.0])
    ctr.set_up([1.0, 0.0, 0.0])
    ctr.set_lookat([0.0, 0.0, 0.0])

    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()
