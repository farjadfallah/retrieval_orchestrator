"""Run the existing geometric grasp generator and local clutter screen headlessly."""

import hashlib
import json
import sys
from pathlib import Path

import main as generator
import numpy as np
import open3d as o3d
from check_clutter_collisions import evaluate_clutter_collision
from grasp3d import RULE_TITLES
from replay import write_json

CLUTTER_HEIGHT_ABOVE_TARGET_M = 0.03


def load_cloud(path, expected_hash, capture):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"Cloud differs from the capture manifest: {path.name}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as bundle:
            cloud = {key: bundle[key] for key in bundle.files}
    metadata = json.loads(str(cloud["metadata"]))
    for key in (
        "schema_version",
        "frame",
        "units",
        "scene_id",
        "robot_registration_id",
        "robot_origin_id",
        "coordinate_source",
        "object_id",
        "raw_manifest_sha256",
        "scope",
    ):
        if metadata[key] != capture[key]:
            raise ValueError(f"{path.name} differs from the capture manifest at {key}")
    points, colors = cloud["points"], cloud["colors"]
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError(f"Invalid XYZ or RGB array in {path.name}")
    if not np.isfinite(points).all() or colors.dtype != np.uint8:
        raise ValueError(f"Invalid coordinate or color values in {path.name}")
    return cloud


def kd_tree(points):
    return o3d.geometry.KDTreeFlann(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)))


def collision_scene(output, capture, points, target_mask):
    path = output / "robot-exclusion.json"
    if not path.exists():
        return points, target_mask, None
    with path.open("rb") as stream:
        content = stream.read()
    exclusion = json.loads(content)
    if (
        not isinstance(exclusion, dict)
        or exclusion.get("schema_version") != 1
        or exclusion.get("scene_id") != capture["scene_id"]
        or exclusion.get("scene_sha256") != capture["scene_sha256"]
    ):
        raise ValueError("Robot exclusion belongs to another capture or point cloud")
    rows = np.asarray(exclusion.get("scene_rows"))
    if (
        rows.ndim != 1
        or not rows.size
        or not np.issubdtype(rows.dtype, np.integer)
        or (rows < 0).any()
        or (rows >= len(points)).any()
        or target_mask[rows].any()
    ):
        raise ValueError("Robot exclusion must identify only valid, non-target scene rows")
    keep = np.ones(len(points), dtype=bool)
    keep[rows] = False
    if target_mask[keep].all():
        raise ValueError("Robot exclusion would remove all surrounding points")
    return points[keep], target_mask[keep], {
        "file": path.name,
        "sha256": hashlib.sha256(content).hexdigest(),
        "point_count": int(np.count_nonzero(~keep)),
    }


def local_clearance(segments, center, closing, outward, hand, clouds):
    scene_tree, scene_points, other_tree, other_points = clouds
    separation = float(np.linalg.norm(segments[0][0] - segments[1][0]))
    clearance = evaluate_clutter_collision(
        segments,
        center,
        closing,
        outward,
        scene_tree,
        scene_points,
        other_kdtree=other_tree,
        other_pts=other_points,
        finger_clearance_m=hand["finger_clearance_m"],
        palm_clearance_m=hand["palm_clearance_m"],
        pregrasp_open_m=max(0.0, (hand["max_opening_m"] - separation) / 2),
    )
    return {
        key: None if key.endswith("_mm") and not np.isfinite(value) else value
        for key, value in clearance.items()
    }


def clearance_clouds(points, target_mask):
    other_points = points[~target_mask]
    return (
        kd_tree(points), points,
        kd_tree(other_points) if other_points.size else None, other_points,
    )


def generate_candidates(target_points, colors, cfg, hand, full_points, target_mask, grasp_z_offset_mm=0):
    obj_tree = kd_tree(target_points)
    clouds = clearance_clouds(full_points, target_mask)
    offset = np.array([0, 0, grasp_z_offset_mm / 1000])
    view_looks = {name: generator.get_view_axes(name)[2] for name in generator.ALL_VIEWS}
    candidates, diagnostics = [], {}
    for view_name in generator.ALL_VIEWS:
        view = generator.build_view(target_points, colors, view=view_name, cfg=cfg)
        _, proposals = generator.generate_dual_mask_grasps_for_view(
            None,
            view_name=view_name,
            view_data=view,
            cfg=cfg,
            points=target_points,
            colors=colors,
            candidate_k=cfg.candidate_pool_size,
        )
        clean_depth = generator.preprocess_depth(view["depth"])
        rejected = {}
        diagnostics[view_name] = {
            "proposals": len(proposals),
            "accepted": 0,
            "rejected": rejected,
            "reviewable_rejections": 0,
        }
        for proposal in proposals:
            verdict = generator.evaluate_candidate_3d(
                proposal,
                view_name=view_name,
                view_data=view,
                clean_depth=clean_depth,
                cfg=cfg,
                kdtree=obj_tree,
                cloud_pts=target_points,
                all_view_looks=view_looks,
                build_geom=False,
            )
            stage = verdict["stage"]
            if stage != "FINAL":
                rejected[stage] = rejected.get(stage, 0) + 1
                if stage not in RULE_TITLES:
                    continue

            segments = verdict["segments_world"]
            center = verdict["center_world"]
            outward = verdict["n_world"]
            closing = segments[0][0] - segments[1][0]
            separation = float(np.linalg.norm(closing))
            normal_length = float(np.linalg.norm(outward))
            width = float(verdict["pose"]["w_3d"])
            if (
                not np.isfinite([separation, normal_length, width]).all()
                or min(separation, normal_length, width) <= generator.DEPTH_EPS
            ):
                continue
            outward = outward / normal_length
            closing /= separation
            if np.linalg.norm(np.cross(outward, closing)) < 1e-8:
                continue
            palm = segments[3][0]
            segments[3] = (palm, palm + hand["wrist_corridor_m"] * outward)
            clearance = local_clearance(
                np.asarray(segments) + offset, center + offset, closing, outward, hand, clouds
            )
            candidates.append(
                {
                    "id": f"{view_name}:{proposal['rank']}",
                    "view": view_name,
                    "view_rank": proposal["rank"],
                    "view_score": proposal.get("score"),
                    "center_m": center.tolist(),
                    "normal_outward": outward.tolist(),
                    "closing_axis": closing.tolist(),
                    "width_m": width,
                    "open_model_fits": separation <= hand["max_opening_m"],
                    "segments_m": np.asarray(segments).tolist(),
                    "clearance": clearance,
                    "generator_rejection": None if stage == "FINAL" else {
                        "rule": stage, "reason": verdict["detail"],
                    },
                }
            )
            count = "accepted" if stage == "FINAL" else "reviewable_rejections"
            diagnostics[view_name][count] += 1
    return candidates, diagnostics


def run(config, output, profile_request=None):
    capture = json.loads((output / "capture.json").read_text(encoding="utf-8"))
    if (capture["frame"], capture["units"]) != ("robot_base", "m") or capture["scope"] not in {
        "historical_simulation_replay",
        "current_kinect_capture",
    }:
        raise ValueError("Expected a Kinect artifact in robot-base meters")
    target = load_cloud(output / "target.npz", capture["target_sha256"], capture)
    scene = load_cloud(output / "scene.npz", capture["scene_sha256"], capture)
    target_mask, rows = scene["target_mask"], target["scene_rows"]
    if (
        target_mask.dtype != bool
        or target_mask.shape != (len(scene["points"]),)
        or target_mask.all()
        or rows.shape != (len(target["points"]),)
        or not rows.size
        or not np.issubdtype(rows.dtype, np.integer)
        or (rows < 0).any()
        or (rows >= len(target_mask)).any()
        or not target_mask[rows].all()
        or not np.array_equal(scene["points"][rows], target["points"])
        or not np.array_equal(scene["colors"][rows], target["colors"])
    ):
        raise ValueError("The target rows do not belong to the labelled full scene")
    collision_points, collision_target_mask, robot_exclusion = collision_scene(
        output, capture, scene["points"], target_mask
    )
    target_points = target["points"].astype(float)
    target_top_z_m = float(target_points[:, 2].max())
    max_clutter_z_m = target_top_z_m + CLUTTER_HEIGHT_ABOVE_TARGET_M
    keep = collision_target_mask | (collision_points[:, 2].astype(float) <= max_clutter_z_m)
    hand = config["hand_model"]
    points = collision_points[keep].astype(float)
    mask = collision_target_mask[keep]
    if profile_request is not None:
        profile_candidates = json.loads(profile_request.read_text(encoding="utf-8"))
        clouds = clearance_clouds(points, mask)
        write_json(
            profile_request.with_suffix(".clearance.json"),
            {
                item["id"]: local_clearance(
                    np.asarray(item["segments_m"], dtype=float),
                    np.asarray(item["center_m"], dtype=float),
                    np.asarray(item["closing_axis"], dtype=float),
                    np.asarray(item["normal_outward"], dtype=float),
                    hand, clouds,
                )
                for item in profile_candidates
            },
        )
        return
    cfg = generator.load_config()
    cfg.finger_len = hand["finger_length_m"]
    cfg.max_gripper_width = hand["max_opening_m"]
    generator.set_random_seeds(getattr(cfg, "random_seed", 42))
    grasp_z_offset_mm = config.get("grasp_z_offset_mm", 0)
    candidates, diagnostics = generate_candidates(
        target_points,
        target["colors"] / 255.0,
        cfg,
        hand,
        points,
        mask,
        grasp_z_offset_mm,
    )
    write_json(
        output / "grasps.json",
        {
            "schema_version": 1,
            "scene_id": capture["scene_id"],
            "object_id": capture["object_id"],
            "robot_registration_id": capture["robot_registration_id"],
            "robot_origin_id": capture["robot_origin_id"],
            "coordinate_source": capture["coordinate_source"],
            "frame": capture["frame"],
            "units": capture["units"],
            "scope": capture["scope"],
            "robot_exclusion": robot_exclusion,
            "clutter_height_filter": {
                "target_top_z_m": target_top_z_m,
                "max_clutter_z_m": max_clutter_z_m,
                "excluded_point_count": int(np.count_nonzero(~keep)),
            },
            "view_diagnostics": diagnostics,
            "hand_model": hand,
            "grasp_z_offset_mm": grasp_z_offset_mm,
            "candidates": candidates,
        },
    )


if __name__ == "__main__":
    config_path, output_path, *profile_path = map(Path, sys.argv[1:])
    run(json.loads(config_path.read_text(encoding="utf-8")), output_path, next(iter(profile_path), None))
