"""Read a recorded Kinect scene and export matched robot-frame clouds."""

import json
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np
from kinect_pipeline.acquisition import Progress
from kinect_pipeline.lab import Lab
from kinect_pipeline.lab_store import LabStore
from kinect_pipeline.overlay_masks import OverlayMasks
from kinect_pipeline.overlays import Overlays
from kinect_pipeline.processing import outlier_keep_mask
from kinect_pipeline.raw_scene import digest, load_raw
from kinect_pipeline.robot_coordinates import (
    RobotCoordinateTransform,
    cloud_robot_transform,
)
from kinect_pipeline.segmentation.selection import rows_in_mask
from replay import WORKSPACE, write_json


class RecordedStore(LabStore):
    def __init__(self, root):
        self.root = root.resolve()
        self.database = self.root / "lab.sqlite3"

    def connect(self):
        return sqlite3.connect(self.database.as_uri() + "?mode=ro", uri=True)


class RecordedLab(Lab):
    def __init__(self, root):
        self.store = RecordedStore(root)


def select_target(lab, scene, raw, target, progress):
    if "polygon" not in target:
        masks = OverlayMasks(Overlays(lab), None)
        revisions = [value["id"] for value in masks.current(scene).values()]
        return masks.select(raw, target["object_id"], revisions, raw.has_color, progress)

    annotation = target["polygon"]
    view = next(
        (item for item in raw.views if item["entry"]["camera_id"] == annotation["camera_id"]),
        None,
    )
    if view is None or view["entry"]["reference_sha256"] != annotation["reference_sha256"]:
        raise ValueError("The manual polygon belongs to a different camera or RGB reference")
    shape = view["reference"].rgb.shape[:2]
    vertices = np.asarray(annotation["vertices"])
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 2
        or len(vertices) < 3
        or not np.issubdtype(vertices.dtype, np.integer)
        or (vertices < 0).any()
        or (vertices >= [shape[1], shape[0]]).any()
    ):
        raise ValueError("The manual polygon must lie within the native RGB image")
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [vertices.astype(np.int32)], 1)
    start, count = view["entry"]["raw_offset"], view["entry"]["raw_count"]
    rows = slice(start, start + count)
    keep = np.zeros(len(raw.points), dtype=bool)
    keep[rows] = rows_in_mask(view, mask.astype(bool), raw.has_color[rows])
    return keep, dict(method="manual_native_rgb_polygon", **annotation)


def export_pair(config, output):
    capture, target = config["capture"], config["target"]
    lab = RecordedLab(WORKSPACE / capture["data_root"])
    store = lab.store
    scene = store.get("scene", capture["scene_id"])
    if scene.get("scene_kind") != "raw" or scene["status"] != "complete":
        raise ValueError("The replay requires a completed raw scene")
    if ("registration_id" in capture) == ("simulation_frame" in capture):
        raise ValueError("Choose a saved registration or an explicit simulation frame")
    progress = Progress(log=print)
    raw = load_raw(store.artifact(scene["raw_manifest"]), scene["raw_manifest_sha256"], progress)
    if raw.manifest["scene_id"] != scene["id"]:
        raise ValueError("The archive belongs to another scene")
    with np.load(store.artifact(scene["cloud"]), allow_pickle=False) as bundle:
        source_metadata = json.loads(str(bundle["metadata"]))
    # Native per-view points use the archived, canonical shared basis.
    if source_metadata.get("shared_frame_handedness", "right") != "right":
        raise ValueError("Expected canonical raw per-view coordinates")
    if "simulation_frame" in capture:
        fixture = capture["simulation_frame"]
        if fixture["shared_frame_id"] != scene["shared_frame_id"]:
            raise ValueError("The simulation fixture belongs to a different shared frame")
        mapping = RobotCoordinateTransform(fixture["basis"], fixture["translation_m"])
        coordinate_source = "simulation_fixture"
        registration_id, origin_id = None, fixture["origin_id"]
    else:
        registration = lab.saved_robot_registration(scene["workspace_id"], capture["registration_id"])
        if registration["shared_frame_id"] != scene["shared_frame_id"]:
            raise ValueError("The saved registration belongs to a different shared frame")
        mapping = cloud_robot_transform(registration, source_metadata)
        coordinate_source = "saved_kinect_registration"
        registration_id, origin_id = registration["id"], registration["robot_origin_id"]
    points = mapping.apply(raw.points).astype(np.float32)
    if not np.isfinite(points).all():
        raise ValueError("Robot-frame scene contains non-finite points")
    selected, annotation = select_target(lab, scene, raw, target, progress)
    target_rows = np.flatnonzero(selected)
    outliers = {"method": "statistical", "neighbors": 50, "std_ratio": 1.0}
    kept = target_rows[outlier_keep_mask(points[target_rows], outliers, progress)]
    if len(kept) < 51:
        raise ValueError(f"Too few filtered target points for replay: {len(kept)}")

    metadata = {
        "schema_version": 1,
        "frame": "robot_base",
        "units": "m",
        "scene_id": scene["id"],
        "robot_registration_id": registration_id,
        "robot_origin_id": origin_id,
        "coordinate_source": coordinate_source,
        "scope": "historical_simulation_replay",
        "raw_manifest_sha256": scene["raw_manifest_sha256"],
        "object_id": target["object_id"],
    }
    np.savez_compressed(
        output / "scene.npz",
        points=points,
        colors=raw.colors,
        target_mask=selected,
        metadata=json.dumps(metadata, allow_nan=False),
    )
    np.savez_compressed(
        output / "target.npz",
        points=points[kept],
        colors=raw.colors[kept],
        scene_rows=kept,
        metadata=json.dumps(metadata, allow_nan=False),
    )
    write_json(
        output / "capture.json",
        dict(
            **metadata,
            scene_name=scene["name"],
            shared_frame_id=scene["shared_frame_id"],
            source_to_robot=mapping.to_dict(),
            cameras=scene["camera_ids"],
            annotation=annotation,
            filter=outliers,
            scene_points=len(points),
            selected_points=len(target_rows),
            target_points=len(kept),
            scene_sha256=digest(output / "scene.npz"),
            target_sha256=digest(output / "target.npz"),
        ),
    )


if __name__ == "__main__":
    config_path, output_path = map(Path, sys.argv[1:])
    export_pair(json.loads(config_path.read_text(encoding="utf-8")), output_path)
