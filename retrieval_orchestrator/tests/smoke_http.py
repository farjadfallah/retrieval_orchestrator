"""Exercise the complete episode over loopback using real services and a simulated grasp."""

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import httpx
import numpy as np
import uvicorn
from delta_gripper.contracts import Calibration, LocalAngles
from delta_gripper.core.geometry import rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_clients import DeltaClient, KinectClient, ServiceConnection, ServiceFailure
from live_episode import EpisodeRunner
from replay import HERE, WORKSPACE, write_json
from web import create_app

TEST_CALIBRATION = Calibration(tilt_zero_deg=17, spin_reference_deg=40, spin_sign=-1)
SIDE = rotation(
    LocalAngles(tilt_deg=102, spin_deg=60, base_rotation_deg=205), TEST_CALIBRATION
)


def ports():
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.socket()) for _ in range(3)]
        for listener in listeners:
            listener.bind(("127.0.0.1", 0))
        return [listener.getsockname()[1] for listener in listeners]


def wait_http(client, path, deadline=50):
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        try:
            return client.get(path)
        except (httpx.RequestError, ServiceConnection):
            time.sleep(0.15)
    raise TimeoutError(f"Service never opened {path}")


def start(stack, log, command, import_path):
    env = {**os.environ, "PYTHONPATH": import_path}
    file = stack.enter_context(log.open("wb"))
    process = subprocess.Popen(command, env=env, stdout=file, stderr=subprocess.STDOUT)

    def stop():
        process.terminate()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()

    stack.callback(stop)


def fixture_grasps(folder):
    capture = json.loads((folder / "capture.json").read_text())
    assert (
        capture["target_points"] > 50 and capture["scope"] == "current_kinect_capture"
    )
    side = capture["object_id"] == 2
    center = np.array([.04, .02, -.465 if side else -.54])
    outward = -SIDE[:, 2] if side else np.array([0., 0., 1.])
    closing = SIDE[:, 0] if side else np.array([1., 0., 0.])
    tip1, tip2 = center + .02 * closing, center - .02 * closing
    palm1, palm2 = tip1 + .05 * outward, tip2 + .05 * outward
    segments = [
        [tip1, palm1], [tip2, palm2], [palm1, palm2],
        [center + .05 * outward, center + .15 * outward],
    ]
    write_json(
        folder / "grasps.json",
        {
            **capture,
            "view_diagnostics": {"top": {"accepted": 1}},
            "grasp_z_offset_mm": 0,
            "candidates": [
                {
                    "id": "fixture:1",
                    "view_rank": 1,
                    "width_m": 0.04,
                    "center_m": center.tolist(),
                    "normal_outward": outward.tolist(),
                    "closing_axis": closing.tolist(),
                    "open_model_fits": True,
                    "generator_rejection": {"rule": "R04", "reason": "Fixture view rejection"} if side else None,
                    "segments_m": np.asarray(segments).tolist(),
                    "clearance": {
                        "is_free": True,
                        "min_clear_mm": 15,
                        "colliding_part": None,
                    },
                }
            ],
        },
    )


def exercise(client, runner):
    assert client.get("/").status_code == 200
    page = client.get("/").text
    token = re.search(r'name="orchestrator-token" content="([^"]+)"', page)[1]
    headers = {"X-Orchestrator-Token": token}

    def post(path, payload):
        reply = client.post(path, json=payload, headers=headers)
        assert reply.status_code == 200, reply.text
        return reply.json()

    plan = {
        "status": "success",
        "episode_id": "smoke",
        "final_plan": [
            "pick_and_place(2, front)",
            "grasp(1, top)",
        ],
    }
    data = post(
        "/api/episode",
        {
            "workspace": "Fixture workspace",
            "scene": "Initial fixture",
            "plan": plan,
            "confirmed": True,
        },
    )
    assert client.post("/api/episode/actions", json={}).status_code == 403
    assert data["local_shaft_reference_deg"] == 40
    assert data["local_shaft_sign"] == -1
    assert data["delta_model"]["calibration"]["spin_reference_deg"] == 90
    assert data["delta_model"]["calibration"]["spin_sign"] == 1
    jogged = False
    adjusted = 0
    finger_retried = False
    finger_recovered = False
    capture_retried = False
    manual_capture_used = False
    motion_retried = False
    motion_skipped = False
    revert_checkpoint = None
    reverted = False
    stale_checked = False
    invalid_pixel_checked = False
    discarded = False
    repeated = False
    requests = set()
    end = time.monotonic() + 135
    while data["stage"] != "complete" and time.monotonic() < end:
        stage = data["stage"]
        command, args = "advance", {}
        if data["job"] or stage in {"robot_pending", "generating"}:
            command = "poll"
            if data["command"]:
                requests.add(data["command"]["id"])
            time.sleep(0.07)
        elif data.get("kinect_recovery"):
            failed = data["kinect_recovery"]
            if failed["action"] == "capture":
                job = runner.kinect.waitless_job(data["workspace_id"], "capture", **failed["payload"])
                for _ in range(100):
                    job = runner.kinect.get(f"/api/jobs/{job['id']}")
                    if job["status"] not in {"queued", "running"}:
                        break
                    time.sleep(0.05)
                assert job["status"] == "complete", job
                command = "use_kinect_result"
                manual_capture_used = True
            else:
                command = "retry_kinect"
                capture_retried = True
        elif stage == "recover_motion":
            recovery = {"id": data["id"], "revision": data["revision"]}
            previous_record = data["motion_record"]
            previous_preview = data["preview"]["id"]
            if not motion_retried:
                for reviewed in (False, True):
                    declined = post("/api/episode/actions", {
                        **recovery, "revision": data["revision"],
                        "command": "skip_motion", "reviewed": reviewed,
                    })
                    assert declined["stage"] == "recover_motion"
                    assert declined["command"] == data["command"] and declined["queue"] == data["queue"]
                    if reviewed:
                        assert "TCP" in declined["message"]
                    data = declined
                command, args = "retry_motion", {"reviewed": True}
            else:
                command, args = "skip_motion", {"reviewed": True}
        elif (stage == "motion_queue" and not reverted and data.get("motion_history")
              and data["motion_history"][-1]["label"] == "Travel over the selected placement point"):
            revert_checkpoint = data["motion_history"][-1]
            next_queue = data["queue"]
            for next_command in ("preview_revert", "cancel_revert", "preview_revert"):
                data = post("/api/episode/actions", {
                    "id": data["id"], "revision": data["revision"], "command": next_command,
                })
                assert data["message"] is None, data["message"]
                assert data["command"] is None
                if next_command == "cancel_revert":
                    assert data["stage"] == "motion_queue" and data["queue"] == next_queue
                else:
                    assert data["stage"] == "review_motion" and data["motion_revert"]
                    np.testing.assert_allclose(data["preview"]["target_tcp_mm"],
                                               revert_checkpoint["start_pose"]["tcp"], atol=1e-9)
                    assert data["preview"]["target_hand_local"] == revert_checkpoint["start_pose"]["angles"]
            command, args = "execute", {"reviewed": True}
        elif stage == "review_grasps":
            command, args = "select_grasp", {"candidate_id": "fixture:1"}
            original = data["candidates"][0]
            generated_center = np.array(original["center_m"])
            np.testing.assert_array_equal(original["preview_center_m"], generated_center)
            np.testing.assert_array_equal(original["preview_segments_m"], original["segments_m"])
            if data["action_index"] == 0:
                assert not data["candidates"][0]["available"]
                declined = post("/api/episode/actions", {
                    "id": data["id"], "revision": data["revision"], "command": command, **args,
                })
                assert declined["stage"] == "review_grasps" and declined["command"] is None
                assert "override" in declined["message"]
                data = declined
                args["override_rejection"] = True
            else:
                expected_profiles = {
                    "front": LocalAngles(tilt_deg=65, spin_deg=40, base_rotation_deg=146),
                    "back": LocalAngles(tilt_deg=65, spin_deg=40, base_rotation_deg=326),
                    "right": LocalAngles(tilt_deg=65, spin_deg=40, base_rotation_deg=56),
                    "left": LocalAngles(tilt_deg=65, spin_deg=40, base_rotation_deg=236),
                    "top_90": LocalAngles(tilt_deg=17, spin_deg=40, base_rotation_deg=56),
                    "top_180": LocalAngles(tilt_deg=17, spin_deg=40, base_rotation_deg=146),
                }
                assert data["grasp_profiles"] == {
                    name: angles.model_dump() for name, angles in expected_profiles.items()
                }
                for profile in ("left", "top_90", "top_180", "none", "left"):
                    data = post("/api/episode/actions", {
                        "id": data["id"], "revision": data["revision"],
                        "command": "choose_grasp_profile", "profile": profile,
                    })
                    assert data["message"] is None, data["message"]
                    assert data["stage"] == "review_grasps" and data["command"] is None
                    assert data["grasp_profile"] == profile
                    candidate = data["candidates"][0]
                    assert candidate["center_m"] == original["center_m"]
                    assert candidate["segments_m"] == original["segments_m"]
                    if profile == "none":
                        assert candidate["preview_segments_m"] == original["preview_segments_m"]
                        continue
                    preview = np.asarray(candidate["preview_segments_m"])
                    profile_angles = expected_profiles[profile]
                    assert data["grasp_profiles"][profile] == profile_angles.model_dump()
                    profile_rotation = rotation(profile_angles, TEST_CALIBRATION)
                    np.testing.assert_allclose(np.mean(preview[:2, 0], axis=0), generated_center)
                    np.testing.assert_allclose(preview[0, 0] - preview[1, 0], .04 * profile_rotation[:, 0])
                    np.testing.assert_allclose(preview[0, 1] - preview[0, 0], -.05 * profile_rotation[:, 2])
                    assert "Outside the requested direction tolerance" not in candidate["rejection_reasons"]
                    assert "fixture:1" in data["grasp_profile_checks"][profile]
                args["override_rejection"] = bool(candidate["rejection_reasons"])
        elif stage in {"review_motion", "review_fingers"}:
            command = "execute"
            if stage == "review_motion" and data["home_initialized"] and not discarded:
                command = "reprepare"
                discarded = True
            elif (stage == "review_motion" and data["action_index"] == 0
                    and data["after_queue"] == "close_ready" and adjusted < 2
                    and not data["queue"][0].get("yaw_only")):
                command, args = "jog", {"delta_mm": [0, 0, 50], "delta_deg": [0, 45, 0]} if adjusted == 0 else {
                    "delta_mm": [1, 0, 1], "delta_deg": [0, 1, 0],
                }
                previous_approach = data["queue"][-1]["body"]
                adjusted += 1
        elif stage == "close_ready" and not jogged:
            command, args = "jog", {"delta_mm": [0, 2, 0]}
            jogged = True
        elif stage == "recover_fingers":
            declined = post("/api/episode/actions", {
                "id": data["id"], "revision": data["revision"], "command": "retry_fingers",
            })
            assert declined["stage"] == "recover_fingers" and declined["command"] == data["command"]
            data = declined
            command, args = "retry_fingers", {"reviewed": True}
            finger_recovered = True
        elif stage == "inspect_grasp" and not finger_retried:
            command, args = "retry_fingers", {"reviewed": True}
            finger_retried = True
        elif stage == "capture_placement":
            command, args = "capture_placement", {"camera_id": "1"}
        elif stage == "review_scene" and data["removed_id"] == 2 and not repeated:
            command = "recapture_scene"
            repeated = True
        elif stage == "choose_placement":
            view = data["placement_view"]
            if not invalid_pixel_checked:
                invalid = post(
                    "/api/episode/actions",
                    {
                        "id": data["id"],
                        "revision": data["revision"],
                        "command": "placement_pixel",
                        "capture_id": view["capture_id"],
                        "pixel": [-1, 0],
                    },
                )
                assert (
                    invalid["placement_point"] is None
                    and "native RGB image" in invalid["message"]
                ), invalid["message"]
                invalid_pixel_checked = True
                data = invalid
            assert client.get(
                f"/api/episode/{data['id']}/images/{view['file']}"
            ).content.startswith(b"\x89PNG")
            if data["placement_point"] is None:
                command, args = (
                    "placement_pixel",
                    {"capture_id": view["capture_id"], "pixel": [300, 200]},
                )
            else:
                command, args = "plan_placement", {"offset_mm": 150, "reviewed": True}
        elif stage == "review_view":
            image = data["pending_photo"]["file"]
            assert client.get(
                f"/api/episode/{data['id']}/images/{image}"
            ).content.startswith(b"\x89PNG")
        payload = {
            "id": data["id"],
            "revision": data["revision"],
            "command": command,
            **args,
        }
        if command == "jog":
            queued, previous_preview = data["queue"], data["preview"]
        data = post(
            "/api/episode/actions",
            payload,
        )
        if command == "select_grasp":
            selected_pose = data["grasp"]
            assert selected_pose["grasp_z_offset_mm"] == 0
            np.testing.assert_allclose(selected_pose["target"], generated_center * 1000)
        if command == "select_grasp" and data["action_index"] == 1:
            assert selected_pose["orientation_profile"] == "left"
            assert selected_pose["angles"] == profile_angles.model_dump()
            np.testing.assert_allclose(
                np.subtract(selected_pose["pregrasp"], selected_pose["target"]),
                -runner.settings["standoff_mm"] * profile_rotation[:, 2],
            )
        if command == "plan_placement":
            placement = data["placement"]
            home_z = data["expected_pose"]["tcp"][2]
            release_z = placement["release_tcp_mm"][2]
            assert np.isclose(placement["drop_high_mm"][2], max(home_z - 50, release_z))
            assert np.isclose(placement["return_height_mm"], max(home_z, release_z))
        if revert_checkpoint and not reverted and command == "poll" and not data.get("motion_revert"):
            assert data["stage"] == "motion_queue" and data["queue"] == revert_checkpoint["queue"]
            np.testing.assert_allclose(data["expected_pose"]["tcp"], revert_checkpoint["start_pose"]["tcp"], atol=1e-9)
            assert data["expected_pose"]["angles"] == revert_checkpoint["start_pose"]["angles"]
            reverted = True
        if command == "execute" and stage == "review_fingers":
            assert not data.get("motion_history")
        if command == "jog":
            assert data["stage"] == stage and data["command"] is None, data["message"]
            assert data["queue"] == queued and data["preview"] == previous_preview
            frames = data["adjustment_draft"]["path"]
            assert len(frames) >= 31 and frames[0]["time_s"] == 0 and frames[-1]["time_s"] > 0
            if stage == "review_motion":
                after = data["adjustment_draft"]["queue"][-1]["body"]
                np.testing.assert_allclose(list(after["position_mm"].values()),
                                           np.add(list(previous_approach["position_mm"].values()), args["delta_mm"]))
                assert after["orientation"]["spin_deg"] == previous_approach["orientation"]["spin_deg"] + args["delta_deg"][1]
                if adjusted == 1:
                    data = post("/api/episode/actions", {
                        **payload, "revision": data["revision"], "command": "execute", "reviewed": True,
                    })
                    assert not data["command"] and "Apply or discard" in data["message"]
                    data = post("/api/episode/actions", {
                        **payload, "revision": data["revision"], "command": "discard_adjustment",
                    })
                    assert not data.get("adjustment_draft") and data["preview"] == previous_preview
                    data = post("/api/episode/actions", {**payload, "revision": data["revision"]})
            data = post("/api/episode/actions", {
                **payload, "revision": data["revision"], "command": "apply_adjustment",
            })
            assert not data.get("adjustment_draft") and data["stage"] == "review_motion" and data["command"] is None
        if command == "retry_fingers":
            assert data["stage"] == "review_fingers" and data["command"] is None
        if command == "retry_motion":
            assert data["stage"] == "review_motion" and data["command"] is None, data["message"]
            assert data["preview"]["id"] != previous_preview
            assert data["last_recovery"]["move"] == previous_record
            motion_retried = True
        if command == "skip_motion":
            assert data["stage"] != "recover_motion" and data["command"] is None, data["message"]
            record = json.loads((runner.folder(data) / previous_record).read_text())
            assert record["status"] == "skipped_verified_endpoint"
            motion_skipped = True
        if command == "recapture_scene":
            assert (
                data["previous_photos"]
                and "/001/" in data["previous_photos"][0]["file"]
            )
        if command == "execute" and not stale_checked:
            assert (
                client.post(
                    "/api/episode/actions", json=payload, headers=headers
                ).status_code
                == 400
            )
            stale_checked = True
        if data["message"] and not data["job"] and data["stage"] != "complete":
            if data["stage"] == "recover_fingers" and "Finger command failed" in data["message"]:
                continue
            if data.get("kinect_recovery") or data["stage"] == "recover_motion":
                continue
            if (
                data["stage"] == "robot_pending"
                and "fixture dropped the reply" in data["message"]
            ):
                continue
            raise AssertionError((stage, command, data["message"]))
    assert data["stage"] == "complete", data["stage"]
    remote = runner.kinect.workspace(data["workspace_id"])["episodes"][0]
    assert [item["removed_id"] for item in remote["steps"]] == [None, None, 2, 1]
    assert jogged and adjusted == 2 and finger_retried and finger_recovered and len(requests) >= 20
    assert (
        capture_retried
        and manual_capture_used
        and motion_retried
        and motion_skipped
        and reverted
        and stale_checked
        and invalid_pixel_checked
        and discarded
        and repeated
    )
    assert runner.delta.state()["devices"]["hand"]["fingers"] == "close"
    assert (
        runner.delta.state()["devices"]["hand"]["value"]
        == LocalAngles(tilt_deg=17).model_dump()
    )
    folder = runner.folder(data)
    manifest = json.loads((folder / "episode.json").read_text())
    assert (
        manifest["status"] == "complete"
        and manifest["actions"][0]["after"] == manifest["actions"][1]["before"]
    )
    sources = {manifest["initial"]} | {
        action[key] for action in manifest["actions"] for key in ("before", "after")
    }
    assert len(sources) == 4
    assert list(manifest["observations"].values()).count("repeated") == 1
    sources.update(manifest["observations"])
    assert len(sources) == 5
    for source in sources:
        scene = json.loads((folder / source).read_text())
        assert scene["point_count"] > 50 and scene["frame"] == "robot_base"
        assert (
            (folder / scene["scene"])
            .read_bytes()
            .startswith(b"ply\nformat binary_little_endian")
        )
        assert len(scene["views"]) == 2 and all(
            (folder / view["file"]).is_file() for view in scene["views"]
        )
    first = manifest["actions"][0]
    second = manifest["actions"][1]
    assert second["direction"] == "top" and second["selected_grasp"]["direction"] == "left"
    assert second["selected_grasp"]["pose"]["orientation_profile"] == "left"
    assert second["selected_grasp"]["pose"]["local_shaft_reference_deg"] == 40
    assert second["selected_grasp"]["pose"]["local_shaft_sign"] == -1
    placement = json.loads((folder / first["placement"]).read_text())
    assert np.allclose(
        np.subtract(placement["release_tcp_mm"], placement["surface_mm"]), [0, 0, 150]
    )
    assert placement["orientation"] == LocalAngles(tilt_deg=17).model_dump()
    assert (folder / first["selected_grasp"]["candidates"]).is_file()
    assert first["selected_grasp"]["pose"]["angles"]["tilt_deg"] > 90
    assert first["selected_grasp"]["pose"]["overridden_rejections"] == ["R04 · Fixture view rejection"]
    trajectory = json.loads((folder / first["trajectory"]).read_text())
    assert trajectory["kind"] == "planned_tcp" and trajectory["units"] == "m"
    turned = False
    for segment in trajectory["segments"]:
        move = json.loads((folder / segment["preview"]).read_text())
        assert not move["relative_jog"] and move["status"] == "completed"
        assert move["local_shaft_reference_deg"] == 40
        assert move["local_shaft_sign"] == -1
        for row in move["samples"]:
            expected = rotation(LocalAngles.model_validate(row["orientation"]), TEST_CALIBRATION)
            np.testing.assert_allclose(row["rotation"], expected, atol=1e-10)
            np.testing.assert_allclose(row["finger_closing_axis"], expected[:, 0], atol=1e-10)
            np.testing.assert_allclose(np.mean(row["tip_positions_mm"], axis=0), row["tcp_mm"], atol=1e-10)
        angles = [
            LocalAngles.model_validate(row["orientation"]).vector()
            for row in move["samples"]
        ]
        if np.ptp(angles, axis=0)[1:].max() > 1e-6:
            turned = True
            assert np.allclose(np.asarray(angles)[:, 0], 17)
            assert np.allclose(
                [row["xyz_m"] for row in segment["samples"]],
                segment["samples"][0]["xyz_m"],
            )
    assert turned
    print(
        f"Verified calibrated home, stationary wrist rotation, click-to-place, five archived scenes, "
        f"capture retry, lost reply recovery, cumulative approach edits, grasp profile override, finger recovery and retry, "
        f"and {len(requests)} reviewed robot commands"
    )


def main():
    with ExitStack() as stack:
        directory = Path(
            stack.enter_context(tempfile.TemporaryDirectory(prefix="retrieval-http-"))
        )
        print("Smoke output", directory, flush=True)
        kinect_port, delta_port, web_port = ports()
        kinect_source = WORKSPACE / "kinect_calibration" / "modular_code"
        delta_source = (
            WORKSPACE
            / "delta_gripper_joint_controller"
            / "new_farjad_pipeline_local_lab_pc"
        )
        conda = os.environ.get("CONDA_EXE", "conda")
        start(
            stack,
            directory / "kinect.log",
            [
                conda,
                "run",
                "--no-capture-output",
                "-n",
                "pointcloudgen",
                "python",
                "-B",
                str(HERE / "tests" / "kinect_fixture.py"),
                str(directory / "kinect"),
                str(kinect_port),
            ],
            os.pathsep.join(map(str, (kinect_source, kinect_source / "tests"))),
        )
        sim = json.loads(
            (delta_source / "configs" / "simulation_nominal.json").read_text()
        )
        sim["calibration"] = TEST_CALIBRATION.model_copy(
            update={"spin_reference_deg": 90, "spin_sign": 1}
        ).model_dump()
        sim["limits"].update(
            max_delta_speed_mm_s=5000,
            max_hand_input_speed_deg_s=4000,
            max_hand_tilt_deg=110,
        )
        write_json(directory / "delta.json", sim)
        start(
            stack,
            directory / "delta.log",
            [
                sys.executable,
                "-B",
                "-m",
                "delta_gripper",
                "--config",
                str(directory / "delta.json"),
                "--port",
                str(delta_port),
                "--log-dir",
                str(directory / "delta-logs"),
            ],
            str(delta_source / "src"),
        )
        kinect = KinectClient(f"http://127.0.0.1:{kinect_port}")
        delta = DeltaClient(f"http://127.0.0.1:{delta_port}")
        try:
            wait_http(kinect, "/api/state")
            wait_http(delta, "/v1/capabilities")
            for command in (
                "delta/connect",
                "delta/enable",
                "hand/connect",
                "hand/reference",
            ):
                op = delta.post(f"/v1/devices/{command}", {})
                while op["status"] not in {"completed", "failed", "cancelled"}:
                    time.sleep(0.03)
                    op = delta.get(f"/v1/operations/{op['id']}")
                assert op["status"] == "completed", op
            settings = json.loads((HERE / "orchestrator.example.json").read_text())
            settings.update(capture_pairs=3, duration_s=0.18, rotation_s_per_90_deg=0.4)
            settings["directions"]["front"] = (-SIDE[:, 2]).tolist()
            send = delta.command
            dropped = False
            failed_motion = {}
            skipped_motion = False

            start_job = kinect.waitless_job
            rejected_export = False

            def reject_first_export(workspace_id, action, **payload):
                nonlocal rejected_export
                if action == "retrieval-cloud" and not rejected_export:
                    rejected_export = True
                    raise ServiceFailure("Kinect", 409, "Fixture temporary export failure")
                return start_job(workspace_id, action, **payload)

            kinect.waitless_job = reject_first_export

            def drop_first_reply(command, request_id):
                nonlocal dropped
                if dropped and not failed_motion and command not in {"open", "close"}:
                    data = runner.load()
                    preview = data["preview"]
                    start = data.get("expected_pose")
                    if (data["home_initialized"] and start
                            and np.linalg.norm(np.subtract(start["tcp"], preview["target_tcp_mm"])) > 4):
                        result = {
                            "id": "fixture-failed-motion",
                            "status": "failed",
                            "action": "verified_motion",
                            "error": {"message": "Fixture write timeout before motion"},
                        }
                        failed_motion[request_id] = result
                        return result
                result = send(command, request_id)
                if not dropped:
                    dropped = True
                    raise ServiceConnection("Delta fixture dropped the reply")
                return result

            delta.command = drop_first_reply
            read_operation = delta.operation
            reported_finger_failure = False

            def report_one_finger_failure(request_id):
                nonlocal reported_finger_failure, skipped_motion
                if request_id in failed_motion:
                    return failed_motion[request_id]
                result = read_operation(request_id)
                if result["status"] == "completed" and result["action"] == "hand.close" and not reported_finger_failure:
                    reported_finger_failure = True
                    return {**result, "status": "failed"}
                if (failed_motion and not skipped_motion
                        and runner.load()["after_queue"] == "removed"
                        and result["status"] == "completed" and result["action"] == "verified_motion"):
                    skipped_motion = True
                    return {**result, "status": "cancelled"}
                return result

            delta.operation = report_one_finger_failure
            tested_worker = False

            def generate(folder):
                nonlocal tested_worker
                if not tested_worker:
                    runner.generate_grasps(folder)
                    result = json.loads((folder / "grasps.json").read_text())
                    assert result["scope"] == "current_kinect_capture"
                    assert result["grasp_z_offset_mm"] == 0
                    tested_worker = True
                # The fixture camera sees a flat calibration board. Inject a pose
                # solely to exercise the remaining motion and approval states.
                fixture_grasps(folder)

            runner = EpisodeRunner(
                directory / "runs", kinect, delta, settings, conda,
                generate=generate, local_shaft_reference_deg=40, local_shaft_sign=-1,
            )
            server = uvicorn.Server(
                uvicorn.Config(
                    create_app(runner),
                    host="127.0.0.1",
                    port=web_port,
                    log_level="error",
                )
            )
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            try:
                with httpx.Client(
                    base_url=f"http://127.0.0.1:{web_port}", trust_env=False, timeout=20
                ) as client:
                    wait_http(client, "/api/episode")
                    exercise(client, runner)
                    assert tested_worker
            finally:
                server.should_exit = True
                thread.join(8)
        except BaseException:
            for name in ("kinect.log", "delta.log"):
                print(name, (directory / name).read_text()[-5000:], file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
