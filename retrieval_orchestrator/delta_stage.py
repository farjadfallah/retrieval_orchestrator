"""Convert grasp axes and prepare motions using only the simulated controller."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from delta_gripper.contracts import LocalAngles, Motion, Position, Settings
from delta_gripper.core.geometry import rotation
from delta_gripper.server.coordinator import Coordinator, ServiceError
from replay import WORKSPACE, write_json

SHAFT_SWAP_THRESHOLD_DEG = 180.0
FINGER_SWAP_ROTATION = np.diag([-1.0, -1.0, 1.0])


def unit(vector):
    vector = np.asarray(vector, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-8:
        raise ValueError("Expected a finite, nonzero XYZ vector")
    return vector / np.linalg.norm(vector)


def tool_rotation(outward, closing):
    z_axis = -unit(outward)
    x_axis = unit(closing)
    x_axis = unit(x_axis - z_axis * np.dot(x_axis, z_axis))
    return np.column_stack((x_axis, np.cross(z_axis, x_axis), z_axis))


def inverse_wrist(desired, calibration, start, symmetric_jaws, max_tilt_deg=90.0):
    """Solve on the nonnegative physical tilt branch, correcting shaft range at the shaft."""
    tool_z = desired[:, 2]
    beta = math.degrees(math.atan2(np.linalg.norm(tool_z[:2]), -tool_z[2]))
    if beta < 1e-7:
        # At tool-down the upper mount is unconstrained, so retain its current angle.
        tilt = calibration.tilt_zero_deg
        upper = start.base_rotation_deg
    else:
        tilt = calibration.tilt_zero_deg + beta / calibration.tilt_gain
        heading = math.degrees(math.atan2(tool_z[1], tool_z[0]))
        upper = (
            (heading - calibration.mounting_azimuth_deg) / calibration.upper_sign
            + calibration.upper_reference_deg
        ) % 360.0

    if not -1e-7 <= tilt <= max_tilt_deg + 1e-7:
        return []
    local = {
        "tilt_deg": float(np.clip(tilt, 0.0, max_tilt_deg)),
        "base_rotation_deg": upper,
    }
    # Use the physical shaft reference as the pivot for the residual, with a
    # valid command even for profiles that express the reference modulo 360°.
    reference_spin = float(np.clip(calibration.spin_reference_deg, 0.0, SHAFT_SWAP_THRESHOLD_DEG))
    reference = rotation(LocalAngles(**local, spin_deg=reference_spin), calibration)
    targets = (desired, desired @ FINGER_SWAP_ROTATION) if symmetric_jaws else (desired,)
    solutions = []
    for target in targets:
        residual = reference.T @ target
        spin = (
            reference_spin
            + math.degrees(math.atan2(residual[1, 0], residual[0, 0])) / calibration.spin_sign
        )
        spin = (spin + 1e-8) % 360.0 - 1e-8
        if not symmetric_jaws and spin > SHAFT_SWAP_THRESHOLD_DEG + 1e-7:
            # A shaft half-turn preserves the approach axis and reverses the closing axis.
            spin -= 180.0
            target = target @ FINGER_SWAP_ROTATION
        if not -1e-7 <= spin <= SHAFT_SWAP_THRESHOLD_DEG + 1e-7:
            continue
        angles = LocalAngles(**local, spin_deg=float(np.clip(spin, 0.0, SHAFT_SWAP_THRESHOLD_DEG)))
        if np.allclose(rotation(angles, calibration), target, atol=1e-7):
            solutions.append(angles)

    return sorted(solutions, key=lambda angles: abs(angles.spin_deg - start.spin_deg))


def fingers_swapped(orientation, closing_axis):
    return bool(orientation[:, 0] @ closing_axis < 0.0)


def prepare_direction(controller, candidates, direction, options):
    outward = unit(direction)
    minimum_alignment = math.cos(math.radians(options["max_direction_error_deg"]))
    matches = []
    rejected = {}
    direction_candidate_count = 0
    for candidate in candidates:
        alignment = float(np.dot(unit(candidate["normal_outward"]), outward))
        if alignment < minimum_alignment:
            continue
        if candidate.get("generator_rejection"):
            rejected[candidate["id"]] = candidate["generator_rejection"]["rule"]
            continue
        direction_candidate_count += 1
        if not candidate["open_model_fits"] or not candidate["clearance"]["is_free"]:
            rejected[candidate["id"]] = candidate["clearance"]["colliding_part"] or "jaw opening"
            continue
        matches.append((candidate, alignment))
    matches.sort(
        key=lambda match: (
            match[0]["clearance"]["min_clear_mm"]
            if match[0]["clearance"]["min_clear_mm"] is not None
            else math.inf,
            match[1],
            -match[0]["view_rank"],
        ),
        reverse=True,
    )

    settings = controller.settings
    start = LocalAngles.model_validate(controller.devices["hand"].snapshot()["value"])
    for candidate, alignment in matches:
        desired = tool_rotation(candidate["normal_outward"], candidate["closing_axis"])
        solutions = inverse_wrist(desired, settings.calibration, start, options["symmetric_jaws"])
        if not solutions:
            rejected[candidate["id"]] = "wrist orientation outside command limits"
        for angles in solutions:
            physical_rotation = rotation(angles, settings.calibration)
            center = np.asarray(candidate["center_m"], dtype=float)
            tcp_mm = 1000 * (
                center + physical_rotation @ np.asarray(options["tool_offset_m"], dtype=float)
            )
            move = Motion(
                kind="combined",
                position_mm=Position(x=tcp_mm[0], y=tcp_mm[1], z=tcp_mm[2]),
                orientation=angles,
                duration_s=options["duration_s"],
            )
            try:
                preview = controller.prepare_combined(move)
            except (ServiceError, ValueError) as error:
                rejected[candidate["id"]] = str(error)
                continue
            prepared = controller.prepared_moves[preview["id"]]["plan"]
            samples = [prepared.sample(t) for t in np.linspace(0, 1, 31)]
            controller.cancel_combined(preview["id"])
            rejected.pop(candidate["id"], None)
            return {
                "status": "prepared",
                "requested_direction": outward.tolist(),
                "candidate_id": candidate["id"],
                "fingers_swapped": fingers_swapped(physical_rotation, candidate["closing_axis"]),
                "angular_error_deg": math.degrees(math.acos(float(np.clip(alignment, -1, 1)))),
                "direction_candidate_count": direction_candidate_count,
                "rejected": rejected,
                "controller_preview": preview,
                "preview_disposition": "cancelled",
                "path_samples": samples,
            }
    return {
        "status": "no usable preview",
        "requested_direction": outward.tolist(),
        "rejected": rejected,
        "direction_candidate_count": direction_candidate_count,
    }


def run(config, output):
    options = config["previews"]
    if not options["directions"] or not 0 < options["max_direction_error_deg"] < 90:
        raise ValueError(
            "Supply preview directions and an angular tolerance between 0 and 90 degrees"
        )
    grasps = json.loads((output / "grasps.json").read_text(encoding="utf-8"))
    capture = json.loads((output / "capture.json").read_text(encoding="utf-8"))
    for key in (
        "scene_id",
        "object_id",
        "robot_origin_id",
        "robot_registration_id",
        "coordinate_source",
        "frame",
        "units",
        "scope",
    ):
        if grasps[key] != capture[key]:
            raise ValueError(f"Grasps differ from the capture manifest at {key}")
    if (grasps["frame"], grasps["units"], grasps["scope"]) != (
        "robot_base",
        "m",
        "historical_simulation_replay",
    ):
        raise ValueError("Expected robot-base meters from a recorded replay")
    settings = Settings.model_validate_json(
        (WORKSPACE / options["controller_settings"]).read_text(encoding="utf-8")
    )
    if settings.backend != "sim":
        raise ValueError("Recorded replay accepts only a simulated controller configuration")

    controller = Coordinator(settings)
    try:
        delta, hand = controller.devices["delta"], controller.devices["hand"]
        delta.connect()
        delta.enable()
        hand.connect()
        hand.reference()
        directions = {
            name: prepare_direction(controller, grasps["candidates"], vector, options)
            for name, vector in options["directions"].items()
        }
    finally:
        controller.shutdown()
    write_json(
        output / "previews.json",
        {
            "schema_version": 1,
            "backend": "sim",
            "executed": False,
            "scene_id": grasps["scene_id"],
            "robot_registration_id": grasps["robot_registration_id"],
            "robot_origin_id": grasps["robot_origin_id"],
            "coordinate_source": grasps["coordinate_source"],
            "geometry_id": settings.geometry.id,
            "calibration_id": settings.calibration.id,
            "calibration_verified": settings.calibration.verified,
            "max_direction_error_deg": options["max_direction_error_deg"],
            "trajectory_clearance_checked": False,
            "directions": directions,
        },
    )


if __name__ == "__main__":
    config_path, output_path = map(Path, sys.argv[1:])
    run(json.loads(config_path.read_text(encoding="utf-8")), output_path)
