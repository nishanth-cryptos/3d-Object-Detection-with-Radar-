"""
Camera + Radar fusion visualizer.
Shows the camera image alongside the interactive 3D radar detection view.

Usage:
    python visualize_camera_radar.py                         # uses first scene in sequence_1
    python visualize_camera_radar.py --seq sequence_1 --img 000008.jpg
    python visualize_camera_radar.py --seq sequence_1 --ts 156862647501
    python visualize_camera_radar.py --find-class cyclist
    python visualize_camera_radar.py --output out.html
"""
import argparse, os, sys, base64, json
import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(__file__))

from src.data.dataset import RadarScenesDataset, LABEL_MAP
from src.data.label_gen import generate_boxes_from_points, box_corners_2d
from src.utils.viz import visualize_scene_3d
from src.utils.scene_finder import find_scenes_with_class


def img_to_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def find_ts_for_image(scenes: dict, img_name: str, sensor_id: int = 1):
    """Find the scene timestamp whose image_name matches img_name."""
    for ts, m in scenes.items():
        if isinstance(m, dict) and m.get("image_name") == img_name and m.get("sensor_id") == sensor_id:
            return ts
    return None


def find_closest_image(scenes: dict, ts: str, cam_dir: str):
    """Return the camera image file for a given timestamp."""
    meta = scenes.get(ts, {})
    if not isinstance(meta, dict):
        return None
    img_name = meta.get("image_name")
    if img_name:
        path = os.path.join(cam_dir, img_name)
        if os.path.exists(path):
            return path, img_name
    # Fallback: pick closest timestamp filename
    try:
        target_ts = int(ts)
        candidates = [f for f in os.listdir(cam_dir) if f.endswith(".jpg") and f != "000008.jpg"]
        candidates.sort(key=lambda f: abs(int(f.replace(".jpg", "")) - target_ts))
        if candidates:
            return os.path.join(cam_dir, candidates[0]), candidates[0]
    except Exception:
        pass
    return None, None


def project_radar_to_image(points: np.ndarray, img_w: int, img_h: int,
                            h_fov_deg: float = 60.0):
    """
    Project ego-frame radar points onto image plane using pinhole approximation.
    Only returns points in front of the vehicle (x > 0.5m).

    Returns: list of (px, py, class_name, distance, vr) tuples
    """
    x, y = points[:, 0], points[:, 1]
    vr = points[:, 2]
    label_ids = points[:, 6].astype(int)
    time_offsets = points[:, 5]

    # Only current sweep, in front of vehicle
    front_mask = (x > 0.5) & (time_offsets == 0)
    x, y, vr, label_ids = x[front_mask], y[front_mask], vr[front_mask], label_ids[front_mask]

    if len(x) == 0:
        return []

    # Azimuth angle in ego frame (0 = straight ahead, positive = left)
    azimuth = np.arctan2(y, x)   # radians
    distance = np.sqrt(x**2 + y**2)

    h_fov_rad = np.radians(h_fov_deg)
    cx = img_w / 2

    # Map azimuth → pixel x (linear mapping over FOV)
    px = cx - (azimuth / (h_fov_rad / 2)) * cx

    # Map distance → pixel y (closer objects appear lower in image)
    # Assume camera height ~1.5m, tilt ~0°, simple depth-based projection
    max_range = 80.0
    py = img_h * 0.55 + (1 - np.clip(distance / max_range, 0, 1)) * img_h * 0.25

    # Filter to image bounds
    in_frame = (px >= 0) & (px < img_w) & (py >= 0) & (py < img_h)
    px, py = px[in_frame], py[in_frame]
    label_ids_f = label_ids[in_frame]
    distance_f  = distance[in_frame]
    vr_f        = vr[in_frame]

    result = []
    for i in range(len(px)):
        result.append((float(px[i]), float(py[i]),
                       LABEL_MAP.get(int(label_ids_f[i]), "?"),
                       float(distance_f[i]), float(vr_f[i])))
    return result


def _add_camera_fov_cone(fig, fov_deg: float = 60.0, max_range: float = 60.0):
    """Draw a transparent wedge on the 3D plot showing the camera's field of view."""
    half = np.radians(fov_deg / 2)
    # Build wedge boundary lines
    angles = np.linspace(-half, half, 30)
    xs = max_range * np.cos(angles)
    ys = max_range * np.sin(angles)
    # Cone outline at z=0
    fig.add_trace(go.Scatter3d(
        x=np.concatenate([[0], xs, [0]]),
        y=np.concatenate([[0], ys, [0]]),
        z=np.zeros(len(xs) + 2),
        mode="lines",
        line=dict(color="rgba(255,255,100,0.5)", width=2),
        name="camera FOV",
        showlegend=True,
        hoverinfo="skip",
    ))
    # Filled surface (semi-transparent)
    n = len(angles)
    fig.add_trace(go.Mesh3d(
        x=np.concatenate([[0], xs]),
        y=np.concatenate([[0], ys]),
        z=np.zeros(n + 1),
        i=[0] * (n - 1),
        j=list(range(1, n)),
        k=list(range(2, n + 1)),
        color="yellow",
        opacity=0.05,
        showlegend=False,
        hoverinfo="skip",
    ))


def build_html(img_path: str, points: np.ndarray, boxes: list,
               radar_fig, seq_name: str, ts: str, img_name: str) -> str:
    """Build a combined HTML page: camera image + 3D radar figure."""
    import plotly.io as pio

    radar_html = pio.to_html(radar_fig, full_html=False, include_plotlyjs="cdn",
                             config={"scrollZoom": True, "displayModeBar": True})

    # Camera image as base64
    img_b64 = img_to_base64(img_path)
    ext = img_path.rsplit(".", 1)[-1].lower()
    mime = "image/jpeg" if ext in ("jpg","jpeg") else "image/png"

    # Project radar points onto image
    from PIL import Image as PILImage
    pil_img = PILImage.open(img_path)
    img_w, img_h = pil_img.size
    projections = project_radar_to_image(points, img_w, img_h)

    # Color map for classes
    CLASS_COLORS_CSS = {
        "car": "#1f77b4", "pedestrian": "#ff7f0e",
        "cyclist": "#00eeff", "large_vehicle": "#ff44ff",
        "noise": "#555", "unknown": "#aaa"
    }

    # SVG overlay circles on the image
    svg_circles = ""
    for px, py, cls_name, dist, vr in projections:
        color = CLASS_COLORS_CSS.get(cls_name, "#fff")
        title = f"{cls_name} {dist:.1f}m vr={vr:.1f}m/s"
        svg_circles += (
            f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5" '
            f'fill="{color}" fill-opacity="0.8" stroke="white" stroke-width="1">'
            f'<title>{title}</title></circle>'
        )

    # Box projections: draw the front face of each GT box
    svg_boxes = ""
    for box in boxes:
        corners = box_corners_2d(box["cx"], box["cy"], box["w"], box["l"], box["heading"])
        # Only draw if box is in front
        if box["cx"] < 0.5:
            continue
        projs = [project_radar_to_image(
            np.array([[c[0], c[1], 0, 0, 0, 0, 11, -1]], dtype=np.float32),
            img_w, img_h) for c in corners]
        pts = [p[0] for p in projs if p]
        if len(pts) < 2:
            continue
        color = CLASS_COLORS_CSS.get(box["class_name"], "#0f0")
        pts_closed = pts + [pts[0]]
        poly_pts = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in pts_closed)
        svg_boxes += (
            f'<polyline points="{poly_pts}" fill="none" '
            f'stroke="{color}" stroke-width="2" opacity="0.9"/>'
        )
        # Distance label
        cx_px = np.mean([p[0] for p in pts])
        cy_px = np.mean([p[1] for p in pts]) - 10
        dist = np.sqrt(box["cx"]**2 + box["cy"]**2)
        svg_boxes += (
            f'<text x="{cx_px:.1f}" y="{cy_px:.1f}" fill="{color}" '
            f'font-size="11" font-family="monospace">'
            f'{box["class_name"]} {dist:.1f}m</text>'
        )

    label_summary = {}
    for _, _, cls, _, _ in projections:
        label_summary[cls] = label_summary.get(cls, 0) + 1
    def span(c, n):
        col = CLASS_COLORS_CSS.get(c, "#fff")
        return f'<span style="color:{col}">&#9632; {c}: {n}</span>'
    label_text = "  ".join(
        span(c, n) for c, n in sorted(label_summary.items())
        if c not in ("noise", "unknown")
    )

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Camera + Radar | {seq_name}</title>
<style>
  body {{ background: #0d0d1a; color: white; font-family: monospace;
          margin: 0; padding: 10px; }}
  h2   {{ color: #aad; margin: 4px 0; font-size: 14px; }}
  .info {{ font-size: 11px; color: #888; margin-bottom: 6px; }}
  .row {{ display: flex; gap: 12px; align-items: flex-start; flex-wrap: wrap; }}
  .panel {{ flex: 1; min-width: 400px; background: #111; border-radius: 6px;
            padding: 8px; }}
  .cam-wrap {{ position: relative; display: inline-block; width: 100%; }}
  .cam-wrap img {{ width: 100%; border-radius: 4px; display: block; }}
  .cam-wrap svg {{ position: absolute; top: 0; left: 0; width: 100%; height: 100%; }}
  .legend {{ font-size: 11px; margin-top: 4px; }}
</style>
</head>
<body>
<h2>📷 Camera + 📡 Radar — {seq_name} | {img_name}</h2>
<div class="info">timestamp: {ts} | {len(points)} radar points | {len(boxes)} GT boxes</div>

<div class="row">

  <!-- Camera panel -->
  <div class="panel">
    <div style="font-size:12px; color:#6af; margin-bottom:4px;">
      Camera image (radar projected, ~60° FOV approx)
    </div>
    <div class="cam-wrap">
      <img src="data:{mime};base64,{img_b64}" alt="camera">
      <svg viewBox="0 0 {img_w} {img_h}" preserveAspectRatio="none">
        {svg_circles}
        {svg_boxes}
      </svg>
    </div>
    <div class="legend">{label_text}</div>
    <div style="font-size:10px; color:#666; margin-top:4px;">
      Projection uses approx 60° FOV (no camera intrinsics in dataset).<br>
      Dots = radar detections by class &nbsp;|&nbsp; Boxes = GT bounding boxes with distance.<br>
      Radar is 360° — yellow cone in 3D view shows what camera sees.
    </div>
  </div>

  <!-- 3D Radar panel -->
  <div class="panel">
    <div style="font-size:12px; color:#6af; margin-bottom:4px;">
      Interactive 3D radar view — drag to rotate, scroll to zoom
    </div>
    {radar_html}
  </div>

</div>
</body>
</html>"""
    return html


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",    default="data")
    parser.add_argument("--seq",     default="sequence_1")
    parser.add_argument("--img",     default="000008.jpg",
                        help="Camera image filename to display (any jpg in camera/ folder)")
    parser.add_argument("--ts",      default=None, help="Override timestamp")
    parser.add_argument("--find-class", default=None,
                        help="Auto-find best scene for this class")
    parser.add_argument("--split",   default="train")
    parser.add_argument("--output",  default="camera_radar.html")
    parser.add_argument("--sweeps",  type=int, default=1)
    args = parser.parse_args()

    # Auto-find if requested
    if args.find_class:
        print(f"Scanning for '{args.find_class}' scenes...")
        results = find_scenes_with_class(args.data, args.find_class, split=args.split, top_k=1)
        if not results:
            print(f"No scene with '{args.find_class}' found.")
            sys.exit(1)
        args.seq, args.ts, count = results[0]
        print(f"Found: {args.seq} ts={args.ts} ({count} pts)")

    print(f"Loading dataset...")
    ds = RadarScenesDataset(args.data, split=args.split, n_sweeps=args.sweeps)

    scenes = ds._seq_scenes.get(args.seq)
    if scenes is None:
        # Try loading even if not in split
        import json
        with open(os.path.join(args.data, args.seq, "scenes.json")) as f:
            raw = json.load(f)
        scenes = raw.get("scenes", raw)
        ds._seq_scenes[args.seq] = scenes

    # ── Resolve timestamp & camera image ──────────────────────────────
    cam_dir = os.path.join(args.data, args.seq, "camera")
    requested_img_path = os.path.join(cam_dir, args.img)
    img_exists = os.path.exists(requested_img_path)

    if args.ts:
        ts = str(args.ts)
        img_path = requested_img_path if img_exists else find_closest_image(scenes, ts, cam_dir)[0]
        img_name = args.img if img_exists else find_closest_image(scenes, ts, cam_dir)[1]
    else:
        # Check if this image has a matching scene
        ts = find_ts_for_image(scenes, args.img)
        if ts is not None and img_exists:
            # Perfect sync
            img_path, img_name = requested_img_path, args.img
            print(f"Synced: image={img_name}  ts={ts}")
        else:
            # No exact match — find nearest radar scene by estimating image timestamp
            # Estimate from camera filenames: sort ts images and infer frame position
            ts_imgs = sorted(
                f for f in os.listdir(cam_dir)
                if f.endswith(".jpg") and f != args.img
                and f.replace(".jpg","").isdigit()
            )
            if len(ts_imgs) >= 2:
                first_ts_cam = int(ts_imgs[0].replace(".jpg",""))
                gap_us = int(ts_imgs[1].replace(".jpg","")) - first_ts_cam
                # 000008 → frame index 8
                try:
                    frame_idx = int(args.img.replace(".jpg","").lstrip("0") or "0")
                except ValueError:
                    frame_idx = 0
                estimated_ts = first_ts_cam + frame_idx * gap_us
                # Find nearest sensor_1 scene
                sensor1 = [(t, m) for t, m in scenes.items()
                           if isinstance(m, dict) and m.get("sensor_id") == 1]
                ts = min(sensor1, key=lambda x: abs(int(x[0]) - estimated_ts))[0]
                offset_ms = abs(int(ts) - estimated_ts) / 1000
                print(f"'{args.img}' has no radar scene.")
                print(f"Nearest radar scene: ts={ts}  (offset ≈ {offset_ms:.0f} ms)")
            else:
                ts = next((t for t, m in scenes.items()
                           if isinstance(m, dict) and m.get("sensor_id") == 1), None)

            # Always display the user's requested image for LiDAR comparison
            img_path = requested_img_path if img_exists else find_closest_image(scenes, ts, cam_dir)[0]
            img_name = args.img if img_exists else find_closest_image(scenes, ts, cam_dir)[1]

    if img_path is None:
        print("No camera image found."); sys.exit(1)

    # Load radar points
    points, _ = ds.get_scene(args.seq, ts)
    print(f"Loaded {len(points)} radar points")

    # Label breakdown
    label_ids = points[:, 6].astype(int)
    for lid, name in LABEL_MAP.items():
        cnt = int((label_ids == lid).sum())
        if cnt > 0:
            print(f"  {name}: {cnt} pts")

    # Generate GT boxes
    boxes = generate_boxes_from_points(points)
    from collections import Counter
    print(f"GT boxes: {len(boxes)} — {dict(Counter(b['class_name'] for b in boxes))}")

    # Build 3D radar figure with camera FOV cone
    title = f"{args.seq} | {ts} | {len(points)} pts"
    radar_fig = visualize_scene_3d(points, boxes=boxes, color_by="class", title=title)
    _add_camera_fov_cone(radar_fig)   # show which direction camera points

    # Build combined HTML
    html = build_html(img_path, points, boxes, radar_fig, args.seq, ts, img_name)
    with open(args.output, "w") as f:
        f.write(html)
    print(f"\nSaved to {args.output}")
    import subprocess
    subprocess.Popen(["open", args.output])


if __name__ == "__main__":
    main()
