"""
Radar point cloud map using Open3D — native desktop viewer with proper 3D controls.

Usage:
    python visualize_map.py                        # sequence_1, top-down BEV
    python visualize_map.py --seq sequence_29
    python visualize_map.py --color rcs            # color by signal strength (default)
    python visualize_map.py --color velocity       # color by Doppler
    python visualize_map.py --color time           # color by frame time
    python visualize_map.py --color class          # color by object class label
    python visualize_map.py --max-frames 200       # use only first 200 frames (faster)

Controls in the viewer:
    Left-drag   : rotate
    Right-drag  : pan
    Scroll      : zoom
    R           : reset view
    [/]         : change point size
    Q / Escape  : quit
"""
import argparse, os, sys, json
import numpy as np
import h5py
import open3d as o3d

sys.path.insert(0, os.path.dirname(__file__))


LABEL_COLORS = {
    0:  [0.3, 0.3, 0.3],   # noise        – gray
    1:  [1.0, 0.5, 0.1],   # pedestrian   – orange
    2:  [0.1, 0.9, 0.9],   # cyclist      – cyan
    7:  [1.0, 0.2, 1.0],   # large_vehicle– magenta
    10: [0.7, 0.7, 0.1],   # unknown      – yellow
    11: [0.2, 0.6, 1.0],   # car          – blue
}


def load_global_pointcloud(data_root, seq_name, max_frames=0):
    scenes_path = os.path.join(data_root, seq_name, "scenes.json")
    h5_path     = os.path.join(data_root, seq_name, "radar_data.h5")

    with open(scenes_path) as f:
        raw = json.load(f)
    scenes = raw.get("scenes", raw)

    s1 = sorted(
        [(ts, m) for ts, m in scenes.items()
         if isinstance(m, dict) and m.get("sensor_id") == 1],
        key=lambda x: int(x[0])
    )
    if max_frames > 0:
        s1 = s1[:max_frames]

    all_pts = []
    with h5py.File(h5_path, "r") as f:
        rd = f["radar_data"]
        n  = len(s1)
        for fi, (_, meta) in enumerate(s1):
            s, e = meta.get("radar_indices", [0, 0])
            if e <= s:
                continue
            pts = rd[s:e]
            x   = pts["x_seq"].astype(np.float32)
            y   = pts["y_seq"].astype(np.float32)
            vr  = pts["vr_compensated"].astype(np.float32)
            rcs = pts["rcs"].astype(np.float32)
            lbl = pts["label_id"].astype(np.float32)
            t   = np.full(len(x), fi / max(n - 1, 1), dtype=np.float32)
            all_pts.append(np.stack([x, y, vr, rcs, lbl, t], axis=1))

    return np.concatenate(all_pts) if all_pts else np.zeros((0, 6), dtype=np.float32)


def colormap_rcs(rcs):
    """White = strong reflection, dark blue = weak."""
    v = np.clip((rcs - np.percentile(rcs, 5)) /
                (np.percentile(rcs, 95) - np.percentile(rcs, 5) + 1e-6), 0, 1)
    r = v ** 0.6
    g = v ** 0.7
    b = 0.3 + v * 0.7
    return np.stack([r, g, b], axis=1)


def colormap_velocity(vr):
    """Red = approaching (vr < 0), blue = receding (vr > 0), white = stationary."""
    vmax = np.percentile(np.abs(vr), 95) + 0.1
    t = np.clip(vr / vmax, -1, 1)           # -1 → +1
    r = np.clip(-t, 0, 1)                   # red for approaching
    g = np.clip(1 - np.abs(t) * 0.8, 0, 1) # green in middle
    b = np.clip(t, 0, 1)                    # blue for receding
    return np.stack([r, g, b], axis=1)


def colormap_time(t):
    """Old frames = dark blue, new frames = bright cyan/white."""
    r = t ** 1.5 * 0.6
    g = t ** 1.2 * 0.8
    b = 0.2 + t * 0.8
    return np.stack([r, g, b], axis=1)


def colormap_class(labels):
    colors = np.zeros((len(labels), 3))
    for lid, col in LABEL_COLORS.items():
        mask = (labels == lid)
        colors[mask] = col
    return colors


def make_grid(x_range, y_range, step=20.0, z=0.0):
    """Create a flat grid of lines on the ground plane."""
    lines, pts = [], []
    idx = 0
    xs = np.arange(x_range[0], x_range[1] + step, step)
    ys = np.arange(y_range[0], y_range[1] + step, step)

    for xi in xs:
        pts += [[xi, y_range[0], z], [xi, y_range[1], z]]
        lines.append([idx, idx + 1]); idx += 2
    for yi in ys:
        pts += [[x_range[0], yi, z], [x_range[1], yi, z]]
        lines.append([idx, idx + 1]); idx += 2

    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(np.array(pts))
    ls.lines  = o3d.utility.Vector2iVector(np.array(lines))
    ls.paint_uniform_color([0.12, 0.12, 0.2])
    return ls


def make_ego_marker(cx, cy):
    """Ego vehicle = white sphere + coordinate frame at the path centre."""
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=2.0)
    sphere.translate([cx, cy, 0])
    sphere.paint_uniform_color([1.0, 1.0, 1.0])
    sphere.compute_vertex_normals()

    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10.0)
    frame.translate([cx, cy, 0])
    return sphere, frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",       default="data")
    parser.add_argument("--seq",        default="sequence_1")
    parser.add_argument("--color",      default="rcs",
                        choices=["rcs", "velocity", "time", "class"])
    parser.add_argument("--max-frames", type=int, default=0,
                        help="0 = full sequence. Use 300 for quick preview.")
    args = parser.parse_args()

    print(f"Loading '{args.seq}'...")
    pts = load_global_pointcloud(args.data, args.seq, args.max_frames)
    if len(pts) == 0:
        print("No points found."); return

    x, y   = pts[:, 0], pts[:, 1]
    vr     = pts[:, 2]
    rcs    = pts[:, 3]
    labels = pts[:, 4].astype(int)
    t      = pts[:, 5]
    print(f"Points: {len(pts):,}")

    # ── Point cloud ────────────────────────────────────────────────────
    pcd = o3d.geometry.PointCloud()
    xyz = np.stack([x, y, np.zeros(len(x))], axis=1)
    pcd.points = o3d.utility.Vector3dVector(xyz)

    if args.color == "rcs":
        colors = colormap_rcs(rcs)
        print("Color: RCS  (bright = strong reflection)")
    elif args.color == "velocity":
        colors = colormap_velocity(vr)
        print("Color: Doppler  (red=approaching  blue=receding)")
    elif args.color == "time":
        colors = colormap_time(t)
        print("Color: Time  (dim=old  bright=new)")
    else:
        colors = colormap_class(labels)
        print("Color: Class  (blue=car  orange=pedestrian  cyan=cyclist  magenta=truck)")

    pcd.colors = o3d.utility.Vector3dVector(colors)

    # ── Grid + ego marker ──────────────────────────────────────────────
    cx, cy = float(x.mean()), float(y.mean())
    margin = 20
    grid  = make_grid(
        [x.min() - margin, x.max() + margin],
        [y.min() - margin, y.max() + margin],
        step=20.0
    )
    sphere, frame = make_ego_marker(cx, cy)

    # ── Launch viewer ──────────────────────────────────────────────────
    print()
    print("Controls:")
    print("  Left-drag   → rotate    Right-drag → pan")
    print("  Scroll      → zoom      R          → reset view")
    print("  [ / ]       → point size            Q → quit")

    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=f"Radar Map — {args.seq}  ({len(pts):,} pts)",
                      width=1400, height=800)
    vis.add_geometry(pcd)
    vis.add_geometry(grid)
    vis.add_geometry(sphere)
    vis.add_geometry(frame)

    # Set render options
    opt = vis.get_render_option()
    opt.background_color  = np.array([0.02, 0.02, 0.06])
    opt.point_size        = 2.5
    opt.show_coordinate_frame = False

    # Set top-down camera looking straight down
    ctr = vis.get_view_control()
    ctr.set_zoom(0.35)
    ctr.set_front([0, 0, -1])   # look down
    ctr.set_up([0, 1, 0])
    ctr.set_lookat([cx, cy, 0])

    vis.run()
    vis.destroy_window()


if __name__ == "__main__":
    main()
