import os
import json
import numpy as np
import h5py

from ..data.dataset import LABEL_MAP


def find_scenes_with_class(data_root: str, target_class: str, split: str = "train",
                           min_pts: int = 3, top_k: int = 1) -> list:
    """
    Dynamically scan the dataset to find scenes containing a specific object class.

    Works on any dataset that follows the RadarScenes structure:
        data/<sequence>/scenes.json  (with radar_indices + sensor_id fields)
        data/<sequence>/radar_data.h5 (with label_id field)

    Args:
        data_root: path to dataset root
        target_class: "car" | "pedestrian" | "cyclist" | "large_vehicle" | "noise" | "unknown"
        split: "train" | "validation" | "test" (filters by scenes.json category field)
        min_pts: minimum labeled points required to qualify a scene
        top_k: return this many best (highest count) results

    Returns:
        list of (sequence_name, timestamp_str, point_count) sorted by count descending
    """
    # Reverse-map class name → label_id(s)
    name_to_ids = {}
    for lid, name in LABEL_MAP.items():
        name_to_ids.setdefault(name, []).append(lid)

    if target_class not in name_to_ids:
        available = list(name_to_ids.keys())
        raise ValueError(f"Unknown class '{target_class}'. Available: {available}")

    target_ids = set(name_to_ids[target_class])
    results = []

    sequences = sorted(
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d))
        and os.path.exists(os.path.join(data_root, d, "scenes.json"))
        and os.path.exists(os.path.join(data_root, d, "radar_data.h5"))
    )

    for seq in sequences:
        scenes_path = os.path.join(data_root, seq, "scenes.json")
        h5_path = os.path.join(data_root, seq, "radar_data.h5")

        with open(scenes_path) as f:
            raw = json.load(f)

        # Support both flat and nested scenes.json layouts
        if "scenes" in raw and isinstance(raw["scenes"], dict):
            scenes = raw["scenes"]
            seq_split = raw.get("category", "train")
        elif isinstance(list(raw.values())[0], dict) and "sensor_id" in list(raw.values())[0]:
            scenes = raw
            seq_split = "train"
        else:
            continue

        if seq_split != split:
            continue

        with h5py.File(h5_path, "r") as f:
            rd = f["radar_data"]

            for ts, meta in scenes.items():
                if not isinstance(meta, dict):
                    continue
                # Only use sensor_id=1 as the primary to avoid 4x duplication
                if meta.get("sensor_id") != 1:
                    continue
                start, end = meta.get("radar_indices", [0, 0])
                if end <= start:
                    continue

                labels = rd["label_id"][start:end]
                count = int(sum((labels == lid).sum() for lid in target_ids))

                if count >= min_pts:
                    results.append((seq, ts, count))

    results.sort(key=lambda x: -x[2])
    return results[:top_k]


def find_diverse_scene(data_root: str, split: str = "train", min_classes: int = 2) -> tuple:
    """
    Find a scene that contains the most diverse set of object classes.

    Returns (sequence_name, timestamp_str, class_counts_dict).
    """
    detection_ids = {1, 2, 7, 11}  # pedestrian, cyclist, large_vehicle, car

    sequences = sorted(
        d for d in os.listdir(data_root)
        if os.path.isdir(os.path.join(data_root, d))
        and os.path.exists(os.path.join(data_root, d, "scenes.json"))
        and os.path.exists(os.path.join(data_root, d, "radar_data.h5"))
    )

    best = None
    best_score = 0

    for seq in sequences:
        scenes_path = os.path.join(data_root, seq, "scenes.json")
        h5_path = os.path.join(data_root, seq, "radar_data.h5")

        with open(scenes_path) as f:
            raw = json.load(f)

        if "scenes" in raw and isinstance(raw["scenes"], dict):
            scenes = raw["scenes"]
            if raw.get("category", "train") != split:
                continue
        elif isinstance(list(raw.values())[0], dict) and "sensor_id" in list(raw.values())[0]:
            scenes = raw
        else:
            continue

        with h5py.File(h5_path, "r") as f:
            rd = f["radar_data"]
            for ts, meta in scenes.items():
                if not isinstance(meta, dict) or meta.get("sensor_id") != 1:
                    continue
                start, end = meta.get("radar_indices", [0, 0])
                if end <= start:
                    continue

                labels = rd["label_id"][start:end]
                class_counts = {}
                for lid in detection_ids:
                    cnt = int((labels == lid).sum())
                    if cnt > 0:
                        class_counts[LABEL_MAP[lid]] = cnt

                n_classes = len(class_counts)
                total = sum(class_counts.values())
                score = n_classes * 1000 + total  # diversity first, then density

                if n_classes >= min_classes and score > best_score:
                    best_score = score
                    best = (seq, ts, class_counts)

    return best
