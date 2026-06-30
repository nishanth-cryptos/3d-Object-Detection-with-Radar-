import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..data.dataset import CLASS_COLORS, CLASS_NAMES, LABEL_MAP
from ..data.label_gen import box_corners_2d


_LABEL_COLOR_MAP = {
    0: "#7f7f7f",   # noise - gray
    1: "#ff7f0e",   # pedestrian - orange
    2: "#2ca02c",   # cyclist - green
    7: "#d62728",   # large_vehicle - red
    10: "#bcbd22",  # unknown - yellow-green
    11: "#1f77b4",  # car - blue
}


def _point_colors(points: np.ndarray, color_by: str = "class"):
    """Return hex color list for each point."""
    if color_by == "class":
        label_ids = points[:, 6].astype(int)
        return [_LABEL_COLOR_MAP.get(int(l), "#aaaaaa") for l in label_ids]
    elif color_by == "velocity":
        vr = points[:, 2]
        return vr.tolist()
    elif color_by == "rcs":
        return points[:, 3].tolist()
    elif color_by == "sensor":
        sensor_vals = (points[:, 4] * 3).astype(int)  # 0-3
        sensor_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
        return [sensor_colors[min(int(s), 3)] for s in sensor_vals]
    return ["#aaaaaa"] * len(points)


def visualize_scene_3d(
    points: np.ndarray,
    boxes: list = None,
    pred_boxes: list = None,
    color_by: str = "class",
    title: str = "RadarScenes 3D View",
    z_scale: float = 3.0,
    show_velocity_arrows: bool = True,
):
    """
    Interactive 3D visualization of a radar scene.

    Args:
        points: [N, 8] array (x, y, vr, rcs, sensor_id, time, label_id, track_hash)
        boxes: ground-truth bounding boxes (list of dicts from label_gen)
        pred_boxes: predicted bounding boxes (same format)
        color_by: "class" | "velocity" | "rcs" | "sensor"
        title: plot title
        z_scale: vertical exaggeration for z (set by vr to create 3D effect)
        show_velocity_arrows: draw Doppler velocity arrows

    Returns:
        plotly Figure object (call .show() to display)
    """
    fig = go.Figure()

    if len(points) == 0:
        fig.update_layout(title="No points in this scene")
        return fig

    x = points[:, 0]
    y = points[:, 1]
    vr = points[:, 2]
    rcs = points[:, 3]
    label_ids = points[:, 6].astype(int)
    time_offsets = points[:, 5]

    # Use velocity as z-axis for 3D effect (radar is mostly 2D in XY)
    z = vr * z_scale

    # ── Point cloud ──────────────────────────────────────────────────
    if color_by == "class":
        colors = _point_colors(points, "class")
        # Plot each class separately for legend entries
        for label_id, label_name in LABEL_MAP.items():
            mask = label_ids == label_id
            if mask.sum() == 0:
                continue
            # Vary opacity by sweep age
            opacity = np.clip(1.0 - time_offsets[mask] * 0.25, 0.3, 1.0)
            fig.add_trace(go.Scatter3d(
                x=x[mask], y=y[mask], z=z[mask],
                mode="markers",
                marker=dict(
                    size=np.clip(rcs[mask] * 0.15 + 3, 2, 8),
                    color=_LABEL_COLOR_MAP.get(label_id, "#aaaaaa"),
                    opacity=float(opacity.mean()),
                    line=dict(width=0),
                ),
                name=label_name,
                text=[
                    f"Class: {label_name}<br>vr: {v:.2f} m/s<br>RCS: {r:.1f} dB"
                    for v, r in zip(vr[mask], rcs[mask])
                ],
                hoverinfo="text+name",
            ))
    else:
        colorscale = "RdBu_r" if color_by == "velocity" else "Viridis"
        color_values = _point_colors(points, color_by)
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z,
            mode="markers",
            marker=dict(
                size=3,
                color=color_values,
                colorscale=colorscale,
                showscale=True,
                colorbar=dict(title=color_by, thickness=15),
                opacity=0.8,
            ),
            name="radar points",
            hovertext=[
                f"vr: {vr[i]:.2f} m/s<br>RCS: {rcs[i]:.1f} dB<br>label: {LABEL_MAP.get(label_ids[i], '?')}"
                for i in range(len(x))
            ],
            hoverinfo="text",
        ))

    # ── Ground-truth bounding boxes ───────────────────────────────────
    if boxes:
        _add_boxes_3d(fig, boxes, label="GT", line_color="lime", dash="solid")

    # ── Predicted bounding boxes ──────────────────────────────────────
    if pred_boxes:
        _add_boxes_3d(fig, pred_boxes, label="Pred", line_color="yellow", dash="dash")

    # ── Velocity arrows ───────────────────────────────────────────────
    if show_velocity_arrows:
        _add_velocity_arrows(fig, points)

    # ── Ego vehicle marker ────────────────────────────────────────────
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0],
        mode="markers+text",
        marker=dict(size=10, color="white", symbol="diamond"),
        text=["EGO"],
        textposition="top center",
        name="ego vehicle",
        showlegend=True,
    ))

    # ── Axis bounds from actual data (clamp to ±150m, velocity ±25 m/s) ─
    x_min_d = float(np.clip(x.min() - 5, -150, 0))
    x_max_d = float(np.clip(x.max() + 5, 0, 150))
    y_min_d = float(np.clip(y.min() - 5, -150, 0))
    y_max_d = float(np.clip(y.max() + 5, 0, 150))
    vr_abs = float(np.abs(vr).max() + 2)
    vr_abs = min(vr_abs, 30.0)

    # ── Layout ────────────────────────────────────────────────────────
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        scene=dict(
            xaxis=dict(
                title="X (m)", range=[x_min_d, x_max_d],
                backgroundcolor="#1a1a2e", gridcolor="#333355",
                showgrid=True, dtick=20,
            ),
            yaxis=dict(
                title="Y (m)", range=[y_min_d, y_max_d],
                backgroundcolor="#1a1a2e", gridcolor="#333355",
                showgrid=True, dtick=20,
            ),
            zaxis=dict(
                title="Doppler vr (m/s)", range=[-vr_abs, vr_abs],
                backgroundcolor="#1a1a2e", gridcolor="#333355",
                showgrid=True, dtick=5,
            ),
            bgcolor="#0d0d1a",
            camera=dict(eye=dict(x=0.8, y=-1.8, z=1.2)),
            aspectmode="cube",
        ),
        paper_bgcolor="#0d0d1a",
        plot_bgcolor="#0d0d1a",
        font=dict(color="white"),
        legend=dict(
            bgcolor="rgba(20,20,40,0.8)",
            bordercolor="#555",
            borderwidth=1,
            font=dict(size=11),
        ),
        margin=dict(l=0, r=0, t=40, b=0),
    )

    return fig


_CLASS_BOX_COLORS = {
    "car": "lime",
    "pedestrian": "#ff9900",
    "cyclist": "#00eeff",
    "large_vehicle": "#ff44ff",
}

_CLASS_HEIGHT = {"car": 1.5, "pedestrian": 1.8, "cyclist": 1.6, "large_vehicle": 2.8}


def _add_boxes_3d(fig, boxes, label="GT", line_color=None, dash="solid", show_distance=True):
    """Add oriented bounding box edges + distance labels to a 3D figure."""
    # Track which class names we've already added a legend entry for
    legend_added = set()

    for box in boxes:
        cls_name = box.get("class_name", "car")
        color = line_color or _CLASS_BOX_COLORS.get(cls_name, "lime")
        h = _CLASS_HEIGHT.get(cls_name, 1.5)

        corners = box_corners_2d(box["cx"], box["cy"], box["w"], box["l"], box["heading"])
        corners_closed = np.vstack([corners, corners[0]])

        # Bottom and top rectangles
        for z_val in [0, h]:
            legend_key = f"{label}: {cls_name}"
            show_leg = (legend_key not in legend_added) and (z_val == 0)
            if show_leg:
                legend_added.add(legend_key)
            fig.add_trace(go.Scatter3d(
                x=corners_closed[:, 0].tolist(),
                y=corners_closed[:, 1].tolist(),
                z=[z_val] * 5,
                mode="lines",
                line=dict(color=color, width=3, dash=dash),
                name=legend_key if show_leg else None,
                showlegend=show_leg,
                hoverinfo="skip",
            ))

        # Vertical pillars
        for corner in corners:
            fig.add_trace(go.Scatter3d(
                x=[corner[0], corner[0]], y=[corner[1], corner[1]], z=[0, h],
                mode="lines",
                line=dict(color=color, width=2, dash=dash),
                showlegend=False, hoverinfo="skip",
            ))

        # Distance + speed label above box
        dist = float(np.sqrt(box["cx"]**2 + box["cy"]**2))
        speed = float(np.sqrt(box.get("vx", 0)**2 + box.get("vy", 0)**2))
        label_text = f"{cls_name}<br>{dist:.1f}m"
        if speed > 0.5:
            label_text += f"<br>{speed:.1f}m/s"

        fig.add_trace(go.Scatter3d(
            x=[box["cx"]], y=[box["cy"]], z=[h + 0.3],
            mode="text",
            text=[label_text],
            textfont=dict(color=color, size=10),
            showlegend=False,
            hovertext=f"{cls_name} | dist: {dist:.1f}m | {box['n_pts']} pts | {speed:.1f}m/s",
            hoverinfo="text",
        ))

        # Velocity arrow from center (scaled to 2s of travel)
        if "vx" in box and "vy" in box and speed > 0.5:
            fig.add_trace(go.Scatter3d(
                x=[box["cx"], box["cx"] + box["vx"] * 2],
                y=[box["cy"], box["cy"] + box["vy"] * 2],
                z=[h * 0.6, h * 0.6],
                mode="lines",
                line=dict(color="yellow", width=3),
                showlegend=False, hoverinfo="skip",
            ))


def _add_velocity_arrows(fig, points, subsample=40):
    """Draw radial velocity arrows for radar points (fixed 3m length, color-coded by speed)."""
    mask = (np.abs(points[:, 2]) > 1.0) & (points[:, 5] == 0)  # current sweep, moving
    pts = points[mask]
    if len(pts) == 0:
        return
    idx = np.random.choice(len(pts), min(subsample, len(pts)), replace=False)
    pts = pts[idx]

    x, y, vr = pts[:, 0], pts[:, 1], pts[:, 2]
    z_base = np.zeros_like(x)  # draw at ground level (z=0)

    # Arrow direction: radial, fixed length 3m regardless of speed magnitude
    norms = np.sqrt(x**2 + y**2) + 1e-6
    sign = np.sign(vr)  # approaching = negative vr, receding = positive
    arrow_len = 3.0  # meters
    dx = (x / norms) * sign * arrow_len
    dy = (y / norms) * sign * arrow_len

    for i in range(len(pts)):
        # Red = approaching (vr < 0), blue = receding (vr > 0)
        color = "rgba(255,80,80,0.7)" if vr[i] < 0 else "rgba(80,160,255,0.7)"
        fig.add_trace(go.Scatter3d(
            x=[x[i], x[i] + dx[i]],
            y=[y[i], y[i] + dy[i]],
            z=[z_base[i], z_base[i]],
            mode="lines",
            line=dict(color=color, width=2),
            showlegend=False,
            hoverinfo="skip",
        ))


def visualize_bev(
    points: np.ndarray,
    boxes: list = None,
    pred_boxes: list = None,
    title: str = "BEV Map",
):
    """2D Bird's Eye View plot (faster for overview)."""
    fig = go.Figure()

    label_ids = points[:, 6].astype(int)
    for label_id, label_name in LABEL_MAP.items():
        mask = label_ids == label_id
        if mask.sum() == 0:
            continue
        fig.add_trace(go.Scatter(
            x=points[mask, 0], y=points[mask, 1],
            mode="markers",
            marker=dict(size=4, color=_LABEL_COLOR_MAP.get(label_id, "#aaa"), opacity=0.7),
            name=label_name,
        ))

    if boxes:
        for box in boxes:
            corners = box_corners_2d(box["cx"], box["cy"], box["w"], box["l"], box["heading"])
            corners_closed = np.vstack([corners, corners[0]])
            fig.add_trace(go.Scatter(
                x=corners_closed[:, 0], y=corners_closed[:, 1],
                mode="lines",
                line=dict(color="lime", width=2),
                name=f"GT {box.get('class_name', '?')}",
                showlegend=False,
            ))

    if pred_boxes:
        for box in pred_boxes:
            corners = box_corners_2d(box["cx"], box["cy"], box["w"], box["l"], box["heading"])
            corners_closed = np.vstack([corners, corners[0]])
            fig.add_trace(go.Scatter(
                x=corners_closed[:, 0], y=corners_closed[:, 1],
                mode="lines",
                line=dict(color="yellow", width=2, dash="dash"),
                name=f"Pred {box.get('class_name', '?')}",
                showlegend=False,
            ))

    fig.add_trace(go.Scatter(
        x=[0], y=[0],
        mode="markers+text",
        marker=dict(size=12, color="white", symbol="diamond"),
        text=["EGO"],
        textposition="top center",
        name="ego",
    ))

    fig.update_layout(
        title=title,
        xaxis=dict(title="X (m)", scaleanchor="y", scaleratio=1),
        yaxis=dict(title="Y (m)"),
        paper_bgcolor="#0d0d1a",
        plot_bgcolor="#111122",
        font=dict(color="white"),
        legend=dict(bgcolor="rgba(20,20,40,0.8)"),
    )
    return fig
