"""Persist one supervised retrieval episode and advance it at approval boundaries."""

import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import UTC, datetime
from hashlib import file_digest
from threading import RLock
from uuid import uuid4

import numpy as np
from delta_gripper.contracts import Calibration, Geometry, LocalAngles
from delta_gripper.core.geometry import rotation, scene
from delta_stage import fingers_swapped, inverse_wrist, tool_rotation, unit
from episode_archive import EpisodeArchive, atomic_json
from live_clients import KinectClient, ServiceConnection, ServiceFailure
from plan_schema import normalize_plan
from replay import worker, write_json

GRASP_PROFILES = {
    # Saved profile IDs map to tilt, shaft, and upper mount in degrees.
    "front": (65, 40, 146),
    "back": (65, 40, 326),
    "right": (65, 40, 56),
    "left": (65, 40, 236),
    "top_90": (17, 40, 56),
    "top_180": (17, 40, 146),
}
GRASP_Z_OFFSET_MM = 0
PLACEMENT_TRAVEL_DROP_MM = 50.0
REVERT_STAGES = {
    "motion_queue", "review_motion", "review_fingers", "close_ready",
    "capture_placement", "choose_placement", "removed", "target_held", "start_capture",
}
TERMINAL_OPERATION = {"completed", "failed", "cancelled"}
LEGACY_MOTION_ERRORS = {
    "Delta reported a failed or cancelled command. Inspect the devices.",
    "Delta state differs from the reviewed endpoint. Inspect the devices.",
}


def vector(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all():
        raise ValueError("Enter three finite XYZ values")
    return result


def saved_ids(views):
    return {
        mask["object_id"]
        for view in views
        for mask in (view.get("saved_masks") or {}).get("masks", [])
    }


def resolve(records, reference, label):
    exact_ids = [record for record in records if record["id"] == reference]
    matches = exact_ids or [record for record in records if record["name"] == reference]
    if len(matches) != 1:
        raise ValueError(
            f"Choose one {label}. The supplied name matched {len(matches)} records."
        )
    return matches[0]


def movement(label, point, angles, duration):
    return {
        "label": label,
        "body": {
            "kind": "combined",
            "position_mm": dict(zip("xyz", vector(point).tolist(), strict=True)),
            "orientation": LocalAngles.model_validate(angles).model_dump(),
            "duration_s": duration,
        },
    }


class EpisodeRunner:
    def __init__(
        self, root, kinect, delta, settings, conda, allow_live=False, generate=None,
        *, local_shaft_reference_deg=None, local_shaft_sign=None,
    ):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.kinect, self.delta = kinect, delta
        self.settings = {
            "rotation_s_per_90_deg": 5.0,
            "tilt_move_multiplier": 2.0,
            "placement_offset_mm": 150.0,
            **settings,
        }
        self.conda, self.allow_live = conda, allow_live
        self.local_shaft_reference_deg = local_shaft_reference_deg
        self.local_shaft_sign = local_shaft_sign
        self.lock = RLock()
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="retrieval-grasps"
        )
        self.generate = generate or self.generate_grasps
        self.future = None

    @property
    def path(self):
        return self.root / "active.json"

    def load(self):
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if (data["stage"] == "halted"
                    and data.get("message") in LEGACY_MOTION_ERRORS
                    and (data.get("command") or {}).get("previous_stage") == "review_motion"
                    and data.get("preview") and data.get("queue")):
                data["stage"] = "recover_motion"
            return data
        return None

    def save(self, data):
        temporary = self.path.with_suffix(".partial")
        write_json(temporary, data)
        temporary.replace(self.path)

    def checkpoint(self, data, event, stage_before=None, decision=None):
        data["revision"] += 1
        self.save(data)
        if data["stage"] in {"complete", "abandoned", "halted"} and data.get(
            "archive_version"
        ):
            self.archive(data).update(
                data, episode={"status": data["stage"], "message": data.get("message")}
            )
        elif stage_before == "recover_motion" and data.get("archive_version") and (
            "last_recovery" in data or data["stage"] not in {"recover_motion", "robot_pending"}
        ):
            self.archive(data).update(data, episode={"status": "active", "message": None})
        with (self.folder(data) / "events.jsonl").open("a", encoding="utf-8") as file:
            file.write(
                json.dumps(
                    {
                        "time": datetime.now(UTC).isoformat(),
                        "event": event,
                        "stage_before": stage_before,
                        "revision": data["revision"],
                        "stage": data["stage"],
                        "action_index": data["action_index"],
                        "scene_id": data.get("scene_id"),
                        "grasp_id": data.get("selected"),
                        "artifacts": data.get("artifacts"),
                        "job_id": (data.get("job") or {}).get("id"),
                        "preview_id": (data.get("preview") or {}).get("id"),
                        "robot_request": data.get("command"),
                        "decision": decision,
                        "message": data.get("message"),
                        **({"recovery": data["last_recovery"]} if "last_recovery" in data else {}),
                    }
                )
                + "\n"
            )

    def folder(self, data):
        return self.root / data["id"]

    def archive(self, data):
        return EpisodeArchive(self.folder(data))

    def snapshot(self):
        with self.lock:
            data = self.load()
            if data and data["stage"] == "review_grasps":
                self.decorate_candidates(data)
            return data

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.kinect.close()
        self.delta.close()

    def catalog(self, workspace_id=None):
        if not workspace_id:
            return self.kinect.get("/api/state")["workspaces"]
        state = self.kinect.workspace(workspace_id)
        return [
            scene
            for scene in state["scenes"]
            if scene.get("scene_kind") == "raw" and scene["status"] == "complete"
        ]

    def create(self, workspace_ref, scene_ref, plan, confirmed):
        with self.lock:
            previous = self.load()
            if previous and previous["stage"] not in {"complete", "abandoned"}:
                raise ValueError(
                    "Finish or abandon the existing episode before creating another"
                )
            if confirmed is not True:
                raise ValueError(
                    "Confirm this plan uses the selected scene's labelled images"
                )
            actions = normalize_plan(plan)
            if len(actions) > 100 or any(
                action["object_id"] > 999 for action in actions
            ):
                raise ValueError(
                    "Use at most 100 actions and object IDs in the Kinect overlay range"
                )
            workspace = resolve(self.catalog(), workspace_ref, "workspace")
            workspace_id = workspace["id"]
            scene = resolve(
                self.catalog(workspace_id), scene_ref, "completed raw scene"
            )
            info = self.kinect.registration(workspace_id)
            if scene["shared_frame_id"] != info["shared_frame_id"]:
                raise ValueError("Choose a scene in the current camera workspace frame")
            views = self.kinect.overlays(workspace_id, scene["id"])
            missing = {action["object_id"] for action in actions} - saved_ids(views)
            if missing:
                raise ValueError(
                    f"Save overlay masks for these IDs in Kinect first: {sorted(missing)}"
                )
            model = self.delta.capabilities()
            state = self.delta.state()
            self.check_delta(model, state, info)
            episode_id = uuid4().hex
            data = {
                "id": episode_id,
                "revision": 0,
                "stage": "connect_episode",
                "action_index": 0,
                "workspace_id": workspace_id,
                "workspace_name": workspace["name"],
                "initial_scene_id": scene["id"],
                "scene_name": scene["name"],
                "scene_id": None,
                "camera_ids": scene["camera_ids"],
                "capture_index": 0,
                "home_initialized": False,
                "photos": [],
                "capture_pass": 1,
                "previous_photos": [],
                "removed_id": None,
                "actions": actions,
                "initial_views": [
                    {
                        "camera_id": view["camera_id"],
                        "mask_revision_id": (view.get("saved_masks") or {}).get("id"),
                        "render_url": view.get("render_url"),
                    }
                    for view in views
                ],
                "kinect_registration": info,
                "delta_model": self.model_identity(model),
                "local_shaft_reference_deg": self.local_shaft_reference_deg,
                "local_shaft_sign": self.local_shaft_sign,
                "episode_name": f"Retrieval {scene['name'][:70]} {episode_id[:10]}",
                "job": None,
                "command": None,
                "message": None,
                "archive_version": 1,
                "settings": self.settings,
            }
            self.folder(data).mkdir()
            write_json(self.folder(data) / "final_answer.json", plan)
            self.archive(data).initialize(data)
            self.checkpoint(data, "imported plan")
            return data

    @staticmethod
    def model_identity(model):
        identity = {
            key: model[key]
            for key in ("server_session_id", "backend", "calibration", "geometry")
        }
        identity["max_tilt_deg"] = model.get("hand_local_limits", {}).get(
            "max_tilt_deg", 90.0
        )
        return identity

    def check_delta(self, model, state, info):
        if not model.get("combined_verification", {}).get("supported"):
            raise ValueError(
                "Use the lab Delta API that supports prepared combined moves"
            )
        if (
            model["server_session_id"] != state["server_session_id"]
            or model["backend"] != state["backend"]
        ):
            raise ValueError("The Delta server restarted while reading readiness")
        if model["backend"] == "live":
            if (
                not self.allow_live
                or info["synthetic"]
                or not model["calibration"]["verified"]
            ):
                raise ValueError(
                    "Live execution requires explicit live mode, real Kinect data, and verified hand calibration"
                )
        elif model["backend"] != "sim":
            raise ValueError("Unknown Delta controller backend")
        for device in ("delta", "hand"):
            value = state["devices"].get(device, {})
            if (
                not value.get("connected")
                or not value.get("ready")
                or value.get("fault")
            ):
                raise ValueError(
                    f"Set up and reference {device} in the standalone Delta panel first"
                )
        if state.get("reservations") or not state.get("scene"):
            raise ValueError("Wait for the Delta and hand to become idle")

    def robot_state(self, data, stationary=True):
        info = self.kinect.registration(data["workspace_id"])
        if info != data["kinect_registration"]:
            raise ValueError(
                "Kinect registration or server session changed. Start a new episode."
            )
        model = self.delta.capabilities()
        state = self.delta.state()
        self.check_delta(model, state, info)
        if self.model_identity(model) != data["delta_model"]:
            raise ValueError(
                "Delta calibration or server session changed. Start a new episode."
            )
        pose = {
            "tcp": state["scene"]["tcp_mm"],
            "angles": state["devices"]["hand"]["value"],
        }
        previous = data.get("expected_pose")
        if (
            stationary
            and previous
            and (
                np.linalg.norm(vector(previous["tcp"]) - vector(pose["tcp"])) > 2
                or previous["angles"] != pose["angles"]
            )
        ):
            raise ValueError(
                "The controller pose changed outside this episode. Inspect the robot before continuing."
            )
        return pose

    def kinect_path(self, data, suffix):
        return f"/api/workspaces/{data['workspace_id']}/{suffix}"

    def capture_name(self, data):
        return f"{data['episode_name']} · capture {data.get('capture_pass', 1)}"

    def start_kinect_job(self, data, action, **payload):
        if (
            self.kinect.registration(data["workspace_id"])
            != data["kinect_registration"]
        ):
            raise ValueError("The Kinect registration changed. Start a new episode.")
        key = uuid4().hex
        data["job"] = {"action": action, "key": key, "id": None, "payload": payload}
        data.pop("kinect_recovery", None)
        self.save(data)
        try:
            result = self.kinect.waitless_job(
                data["workspace_id"],
                "capture" if action == "placement-capture" else action,
                orchestrator_request=key,
                **payload,
            )
        except ServiceFailure as error:
            if error.status < 500:
                self.kinect_job_failed(data, str(error))
            raise
        data["job"]["id"] = result["id"]

    @staticmethod
    def kinect_job_failed(data, message):
        data["kinect_recovery"] = data["job"]
        data.update(job=None, message=message)

    def poll_kinect(self, data):
        pending = data["job"]
        if pending["id"] is None:
            jobs = self.kinect.workspace(data["workspace_id"])["jobs"]
            job = next(
                (
                    item
                    for item in jobs
                    if item["payload"].get("orchestrator_request") == pending["key"]
                ),
                None,
            )
            if job is None:
                data["message"] = (
                    "Kinect has no record of this submission. Clear the missing job to retry."
                )
                return
            pending["id"] = job["id"]
        try:
            job = self.kinect.get(f"/api/jobs/{pending['id']}")
        except ServiceFailure as error:
            if error.status != 404:
                raise
            pending["missing"] = True
            self.kinect_job_failed(data, "Kinect has no record of this job. Inspect Kinect before retrying.")
            return
        if job["status"] in {"queued", "running"}:
            messages = job.get("messages", [])
            data["message"] = (
                messages[-1]["message"] if messages else f"Kinect {job['status']}"
            )
            return
        if job["status"] != "complete":
            self.kinect_job_failed(data, job.get("error") or "Kinect job failed. Retry the current command.")
            return
        self.accept_kinect_result(data, pending, job["result"])

    def accept_kinect_result(self, data, pending, result):
        action = pending["action"]
        if action == "capture":
            expected = data["camera_ids"][data["capture_index"]]
            if (
                result["camera_id"] != expected
                or result["scene_id"] != data["scene_id"]
            ):
                raise ValueError("Kinect returned an unexpected camera or scene")
            filename = f"{self.observation_folder(data)}/images/{result['id']}.png"
            self.archive(data).download(
                self.kinect, KinectClient.capture_image(result), filename
            )
            data["pending_photo"] = {
                "camera_id": expected,
                "file": filename,
                "capture_id": result["id"],
            }
            data["stage"] = "review_view"
        elif action == "finish-scene":
            approved = {
                photo["camera_id"]: photo["capture_id"] for photo in data["photos"]
            }
            changed = approved != result["captures"]
            data.update(
                stage="review_scene" if changed else "archive_observation",
                capture_mismatch=changed,
                job=None,
                message=(
                    "A saved view changed after approval. Repeat this capture."
                    if changed
                    else None
                ),
            )
            data.pop("kinect_recovery", None)
            if not changed:
                self.archive_scene(data)
            return
        elif action == "episode-masks":
            data["mask_report"] = result
            self.load_masks(data)
        elif action == "retrieval-cloud":
            self.record_archived_scene(data, result)
        elif action == "placement-capture":
            if (
                result["purpose"] != "preview"
                or result["camera_id"] != data["placement_camera"]
            ):
                raise ValueError("Kinect returned an unexpected placement camera")
            folder = self.archive(data).action_folder(data)
            filename = f"{folder}/placement/views/{result['id']}.png"
            self.archive(data).download(
                self.kinect, KinectClient.capture_image(result), filename
            )
            data.update(
                stage="choose_placement",
                placement_view={
                    "camera_id": result["camera_id"],
                    "capture_id": result["id"],
                    "file": filename,
                    "rgb_size": result["rgb_size"],
                },
                placement_point=None,
            )
        elif action == "retrieval-pair":
            if (
                result["scene_id"] != data["scene_id"]
                or result["object_id"] != self.action(data)["object_id"]
                or result["robot_registration_id"]
                != data["kinect_registration"]["robot_registration_id"]
            ):
                raise ValueError(
                    "Kinect returned a cloud from another scene, object, or registration"
                )
            relative = (
                f"{self.archive(data).action_folder(data)}/grasps/{pending['id']}"
            )
            folder = self.folder(data) / relative
            for kind in ("target", "scene"):
                self.archive(data).download(
                    self.kinect,
                    KinectClient.artifact(result[kind]),
                    f"{relative}/{kind}.npz",
                )
            atomic_json(
                folder / "capture.json",
                {
                    **result,
                    "masks": data["masks"],
                    "scene": "scene.npz",
                    "target": "target.npz",
                },
            )
            self.offer_cloud(data, relative, result)
        data["job"] = None
        data.pop("kinect_recovery", None)
        data["message"] = None

    def retry_kinect(self, data):
        failed = data["kinect_recovery"]
        if failed.get("missing") and self.kinect.workspace(data["workspace_id"]).get("busy"):
            raise ValueError("Wait for Kinect to finish its current job")
        if "payload" not in failed:
            # Older checkpoints did not save job parameters.
            if failed["action"] == "placement-capture":
                self.capture_placement(data, data["placement_camera"])
            else:
                self.advance(data)
            return
        if failed["action"] in {"capture", "placement-capture"}:
            self.robot_state(data)
        self.start_kinect_job(data, failed["action"], **failed["payload"])

    def use_kinect_result(self, data):
        failed = data["kinect_recovery"]
        action = failed["action"]
        if self.kinect.registration(data["workspace_id"]) != data["kinect_registration"]:
            raise ValueError("The Kinect registration changed. Start a new episode.")
        if action == "episode-masks":
            self.load_masks(data, require_masks=True)
        elif action in {"capture", "finish-scene"}:
            if action == "capture":
                self.robot_state(data)
            workspace = self.kinect.workspace(data["workspace_id"])
            if workspace.get("busy"):
                raise ValueError("Wait for Kinect to finish its current job")
            scene = next(item for item in workspace["scenes"] if item["id"] == data["scene_id"])
            if action == "capture":
                camera = data["camera_ids"][data["capture_index"]]
                capture_id = scene["captures"].get(camera)
                result = next((item for item in workspace["captures"] if item["id"] == capture_id), None)
                if result is None:
                    raise ValueError("Capture this camera in the same episode scene in Kinect first")
            else:
                if scene["status"] != "complete":
                    raise ValueError("Finish saving this scene in Kinect first")
                result = scene
            self.accept_kinect_result(data, failed, result)
        else:
            raise ValueError("This command needs its own capture or result. Retry it from the current step.")
        data.pop("kinect_recovery", None)

    @staticmethod
    def action(data):
        return data["actions"][data["action_index"]]

    @staticmethod
    def offer_cloud(data, relative, capture):
        if capture.get("processing_recipe"):
            data["filtered_cloud_artifacts"] = relative
        data.update(
            artifacts=relative,
            cloud={
                "points": capture["preview"],
                "context": capture.get("scene_preview", []),
                "count": capture["target_points"],
            },
            candidates=[],
            selected=None,
            grasp_record=None,
            grasp_diagnostics={},
            grasp_profile="none",
            grasp_profile_checks={},
            stage="review_cloud",
        )

    def reuse_filtered_cloud(self, data):
        relative = data.get("filtered_cloud_artifacts")
        if not relative:
            return False
        folder = self.folder(data) / relative
        capture = json.loads((folder / "capture.json").read_text(encoding="utf-8"))
        object_id = self.action(data)["object_id"]
        approved = {mask["revision_id"] for mask in data["masks"]}
        if (
            not capture.get("processing_recipe")
            or capture["scene_id"] != data["scene_id"]
            or capture["object_id"] != object_id
            or {mask["revision_id"] for mask in capture["masks"]} != approved
        ):
            return False
        info = self.kinect.registration(data["workspace_id"])
        if info != data["kinect_registration"] or any(
            capture.get(key) != value for key, value in info.items()
        ):
            raise ValueError("Kinect registration changed. Start a new episode.")
        views = self.kinect.overlays(data["workspace_id"], data["scene_id"])
        revisions = [view.get("saved_masks") or {} for view in views]
        current = {
            revision["id"] for revision in revisions
            if any(mask["object_id"] == object_id for mask in revision.get("masks", []))
        }
        if current != approved:
            raise ValueError("The target masks changed. Reload and review the latest masks.")
        for kind in ("scene", "target"):
            with (folder / f"{kind}.npz").open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != capture[f"{kind}_sha256"]:
                    raise ValueError("Saved filtered cloud failed its integrity check.")
        self.offer_cloud(data, relative, capture)
        return True

    def load_masks(self, data, require_masks=False):
        views = self.kinect.overlays(data["workspace_id"], data["scene_id"])
        number = self.action(data)["object_id"]
        masks = []
        for view in views:
            revision = view.get("saved_masks") or {}
            match = next(
                (
                    mask
                    for mask in revision.get("masks", [])
                    if mask["object_id"] == number
                ),
                None,
            )
            if match:
                filename = f"{self.archive(data).action_folder(data)}/masks/{revision['id']}.png"
                self.archive(data).download(self.kinect, match["url"], filename)
                masks.append(
                    {
                        "camera_id": view["camera_id"],
                        "file": filename,
                        "revision_id": revision.get("id"),
                    }
                )
        if require_masks and not masks:
            raise ValueError("Save a mask for the current object in Kinect first")
        data["masks"] = masks
        data["stage"] = "review_masks"

    def connect_episode(self, data):
        existing = self.kinect.workspace(data["workspace_id"])["episodes"]
        episode = next(
            (item for item in existing if item["name"] == data["episode_name"]), None
        )
        if episode is None:
            episode = self.kinect.post(
                self.kinect_path(data, "episodes"),
                {
                    "scene_id": data["initial_scene_id"],
                    "name": data["episode_name"],
                },
            )
        data["kinect_episode_id"] = episode["id"]
        photos = []
        for view in self.kinect.overlays(
            data["workspace_id"], data["initial_scene_id"]
        ):
            camera = view["camera_id"]
            filename = f"initial/images/camera-{camera}.png"
            self.archive(data).download(self.kinect, view["image_url"], filename)
            photo = {"camera_id": camera, "file": filename}
            if view.get("render_url"):
                overlay = f"initial/images/camera-{camera}-labels.png"
                self.archive(data).download(self.kinect, view["render_url"], overlay)
                photo["labels"] = overlay
            photos.append(photo)
        data["previous_photos"] = photos
        self.archive_scene(data, initial=True)

    @staticmethod
    def observation_folder(data):
        return f"observations/{data['capture_pass']:03d}"

    def archive_scene(self, data, initial=False):
        if data.get("capture_mismatch"):
            raise ValueError(
                "The saved scene differs from the approved camera views. Repeat the capture."
            )
        self.start_kinect_job(
            data,
            "retrieval-cloud",
            scene_id=data["initial_scene_id"] if initial else data["scene_id"],
            registration_id=data["kinect_registration"]["robot_registration_id"],
            historical=initial,
        )

    def record_archived_scene(self, data, result):
        initial = data["stage"] == "connect_episode"
        expected = data["initial_scene_id"] if initial else data["scene_id"]
        if result["scene_id"] != expected or any(
            result[key] != value for key, value in data["kinect_registration"].items()
        ):
            raise ValueError(
                "The archived scene belongs to another capture or robot frame"
            )
        archive = self.archive(data)
        reference = archive.scene(
            self.kinect,
            "initial" if initial else self.observation_folder(data),
            result,
            data["previous_photos"] if initial else data["photos"],
        )
        if initial:
            archive.update(
                data,
                episode={
                    "initial": reference,
                    "kinect_episode_id": data["kinect_episode_id"],
                },
            )
            data["stage"] = "setup_home"
        else:
            archive.update(data, observation=(reference, "review_pending"))
            data.update(stage="review_scene", observation_ref=reference)

    def start_capture(self, data):
        self.robot_state(data)
        name = self.capture_name(data)
        scenes = self.kinect.workspace(data["workspace_id"])["scenes"]
        scene = next((item for item in scenes if item["name"] == name), None)
        if scene is None:
            scene = self.kinect.post(
                self.kinect_path(data, "action"),
                {
                    "action": "scene",
                    "name": name,
                    "camera_ids": data["camera_ids"],
                    "strict": True,
                },
            )
        data.update(scene_id=scene["id"], capture_index=0, stage="capture")
        data.pop("motion_history", None)

    def confirm_scene(self, data):
        if data.get("capture_mismatch") or not data.get("observation_ref"):
            raise ValueError(
                "The saved scene differs from the approved camera views. Repeat the capture."
            )
        reference = data["observation_ref"]
        episode_id = data["kinect_episode_id"]
        state = self.kinect.workspace(data["workspace_id"])
        episode = next(item for item in state["episodes"] if item["id"] == episode_id)
        recorded = next(
            (step for step in episode["steps"] if step["scene_id"] == data["scene_id"]),
            None,
        )
        if recorded and recorded["removed_id"] != data["removed_id"]:
            raise ValueError("Kinect episode disagrees on the object removed")
        if recorded is None:
            suffix = "observations" if data["removed_id"] is None else "steps"
            body = {"scene_id": data["scene_id"]}
            if suffix == "steps":
                body["removed_id"] = data["removed_id"]
            self.kinect.post(
                self.kinect_path(data, f"episodes/{episode_id}/{suffix}"), body
            )
        self.archive(data).update(data, observation=(reference, "accepted"))
        if data["removed_id"] is not None:
            self.archive(data).update(
                data,
                action={
                    "after": reference,
                    "trajectory": self.archive(data).trajectory(data),
                },
            )
            if self.action(data)["action"] == "grasp":
                data.update(
                    stage="complete",
                    message="Target held at staging. Episode recorded.",
                )
                return
            data["action_index"] += 1
        self.archive(data).update(data, action={"before": reference})
        data.update(
            stage="refresh_masks",
            removed_id=None,
            masks=[],
            mask_report=None,
            cloud=None,
            artifacts=None,
            filtered_cloud_artifacts=None,
            grasp_record=None,
            candidates=[],
            fallback=False,
            selected=None,
        )

    def generate_grasps(self, folder):
        config = folder / "grasp-config.json"
        write_json(config, {
            "hand_model": self.settings["hand_model"],
            "grasp_z_offset_mm": GRASP_Z_OFFSET_MM,
        })
        worker(
            self.conda,
            "grasp_gen",
            "grasp_stage.py",
            config,
            folder,
            output=folder,
            import_path="grasp_gen",
            timeout=240,
        )

    def start_generator(self, data):
        folder = self.folder(data) / data["artifacts"]
        data["stage"] = "generating"
        self.save(data)
        self.future = self.executor.submit(self.generate, folder)

    def poll_generator(self, data):
        folder = self.folder(data) / data["artifacts"]
        if self.future is not None and not self.future.done():
            return
        try:
            if self.future is not None:
                self.future.result()
            result = json.loads((folder / "grasps.json").read_text(encoding="utf-8"))
            if (
                result["scene_id"] != data["scene_id"]
                or result["object_id"] != self.action(data)["object_id"]
                or result["scope"] != "current_kinect_capture"
                or result["robot_registration_id"]
                != data["kinect_registration"]["robot_registration_id"]
            ):
                raise ValueError(
                    "Grasp result belongs to another capture or registration"
                )
        except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
            data.update(
                stage="review_cloud",
                message=f"Grasp generation interrupted or failed: {error}",
            )
            return
        finally:
            self.future = None
        data.update(
            stage="review_grasps",
            candidates=result["candidates"],
            grasp_diagnostics=result["view_diagnostics"],
            grasp_profile="none",
            grasp_profile_checks={},
            grasp_profile_checks_z_offset_mm=GRASP_Z_OFFSET_MM,
            generated_clearance_z_offset_mm=result.get("grasp_z_offset_mm", 0),
            message=None,
        )
        reference = f"{data['artifacts']}/generated-{data['revision']:05d}.json"
        atomic_json(self.folder(data) / reference, result)
        data["grasp_record"] = reference
        self.archive(data).update(data, grasp=reference)

    def direction(self, data):
        key = "top" if data.get("fallback") else self.action(data)["direction"]
        return unit(self.settings["directions"][key])

    def bind_grasp_profiles(self, data):
        # Bind changes at grasp review so already-planned motions retain their model.
        if (
            data.get("local_shaft_reference_deg") != self.local_shaft_reference_deg
            or data.get("local_shaft_sign") != self.local_shaft_sign
        ):
            data["local_shaft_reference_deg"] = self.local_shaft_reference_deg
            data["local_shaft_sign"] = self.local_shaft_sign
            data["grasp_profile_checks"] = {}
        previous = data.get("grasp_profiles", {})
        profiles = {
            name: self.profile_angles(name).model_dump() for name in GRASP_PROFILES
        }
        checks = data.setdefault("grasp_profile_checks", {})
        for name, angles in profiles.items():
            if previous.get(name) != angles:
                checks.pop(name, None)
        data["grasp_profiles"] = profiles

    @staticmethod
    def wrist_calibration(data):
        calibration = Calibration.model_validate(data["delta_model"]["calibration"])
        reference = data.get("local_shaft_reference_deg")
        sign = data.get("local_shaft_sign")
        # TEMPORARY: remove the local override after the lab PC reports the measured
        # shaft calibration. The Delta server is the long-term calibration source.
        return calibration.model_copy(
            update={
                "spin_reference_deg": calibration.spin_reference_deg if reference is None else reference,
                "spin_sign": calibration.spin_sign if sign is None else sign,
            }
        )

    def grasp_wrist_solutions(self, data, candidate, calibration, start_angles):
        return inverse_wrist(
            tool_rotation(candidate["normal_outward"], candidate["closing_axis"]),
            calibration,
            start_angles,
            self.settings["symmetric_jaws"],
            max_tilt_deg=data["delta_model"]["max_tilt_deg"],
        )

    @staticmethod
    def profile_angles(name):
        tilt, shaft, upper = GRASP_PROFILES[name]
        return LocalAngles(tilt_deg=tilt, spin_deg=shaft, base_rotation_deg=upper)

    @staticmethod
    def review_geometry(candidate, orientation=None):
        center = vector(candidate["center_m"])
        segments = np.asarray(candidate["segments_m"])
        outward, closing = candidate["normal_outward"], candidate["closing_axis"]
        if orientation is not None:
            generated = tool_rotation(outward, closing)
            segments = (segments - center) @ generated @ orientation.T + center
            outward = (-orientation[:, 2]).tolist()
            closing = orientation[:, 0].tolist()
        shift = np.array([0, 0, GRASP_Z_OFFSET_MM / 1000])
        return {
            "id": candidate["id"],
            "center_m": (center + shift).tolist(),
            "segments_m": (segments + shift).tolist(),
            "normal_outward": outward,
            "closing_axis": closing,
        }

    def choose_grasp_profile(self, data, name):
        if not isinstance(name, str) or (name != "none" and name not in GRASP_PROFILES):
            raise ValueError("Choose one of the listed grasp orientation profiles")
        self.bind_grasp_profiles(data)
        if data.get("grasp_profile_checks_z_offset_mm") != GRASP_Z_OFFSET_MM:
            data.update(grasp_profile_checks={}, grasp_profile_checks_z_offset_mm=GRASP_Z_OFFSET_MM)
        cached = data.setdefault("grasp_profile_checks", {})
        generated_clearance_is_current = data.get("generated_clearance_z_offset_mm") == GRASP_Z_OFFSET_MM
        if name not in cached and data["candidates"] and (name != "none" or not generated_clearance_is_current):
            calibration = self.wrist_calibration(data)
            angles = self.profile_angles(name) if name != "none" else None
            if angles is None or angles.tilt_deg <= data["delta_model"]["max_tilt_deg"]:
                orientation = rotation(angles, calibration) if angles else None
                folder = self.folder(data) / data["artifacts"]
                generation = (self.folder(data) / data["grasp_record"]).stem
                shaft = data.get("local_shaft_reference_deg")
                suffix = f"-shaft{shaft:g}" if shaft is not None else ""
                sign = data.get("local_shaft_sign")
                if sign is not None:
                    suffix += f"-sign{sign:+d}"
                if angles is not None:
                    suffix += f"-t{angles.tilt_deg:g}-s{angles.spin_deg:g}-u{angles.base_rotation_deg:g}"
                request = folder / f"{generation}-profile-{name}-z{GRASP_Z_OFFSET_MM}mm{suffix}.json"
                result = request.with_suffix(".clearance.json")
                config = request.with_suffix(".config.json")
                write_json(config, {"hand_model": self.settings["hand_model"]})
                write_json(
                    request,
                    [self.review_geometry(item, orientation) for item in data["candidates"]],
                )
                result.unlink(missing_ok=True)
                try:
                    worker(
                        self.conda, "grasp_gen", "grasp_stage.py",
                        config, folder, request,
                        output=folder, import_path="grasp_gen", timeout=60,
                    )
                except (RuntimeError, subprocess.SubprocessError) as error:
                    raise ValueError(f"Could not check clearance at the grasp positions. {error}") from error
                checks = json.loads(result.read_text(encoding="utf-8"))
                if set(checks) != {candidate["id"] for candidate in data["candidates"]}:
                    raise ValueError("The profile clearance check did not return all candidates")
                cached[name] = checks
        data["grasp_profile"] = name
        self.decorate_candidates(data)

    def decorate_candidates(self, data):
        self.bind_grasp_profiles(data)
        calibration = self.wrist_calibration(data)
        profile = data.get("grasp_profile", "none")
        if profile not in GRASP_PROFILES:
            # A review saved with the old Top profile needs a new profile selection.
            profile = data["grasp_profile"] = "none"
        data["grasp_z_offset_mm"] = GRASP_Z_OFFSET_MM
        profile_checks = {}
        if data.get("grasp_profile_checks_z_offset_mm") == GRASP_Z_OFFSET_MM:
            profile_checks = data.get("grasp_profile_checks", {}).get(profile, {})
        angles = self.profile_angles(profile) if profile != "none" else None
        orientation = rotation(angles, calibration) if angles else None
        if not angles:
            direction = self.direction(data)
            tolerance = self.settings["direction_tolerance_deg"]
            pose = data.get("expected_pose") or {}
            start_angles = LocalAngles.model_validate(pose.get("angles") or {})
        for candidate in data["candidates"]:
            preview = self.review_geometry(candidate, orientation)
            candidate["preview_center_m"] = preview["center_m"]
            candidate["preview_segments_m"] = preview["segments_m"]
            clearance = profile_checks.get(candidate["id"])
            reasons = []
            rejection = candidate.get("generator_rejection")
            if rejection:
                source = "Original generator · " if angles else ""
                reasons.append(f"{source}{rejection['rule']} · {rejection['reason']}")
            if not candidate["open_model_fits"]:
                reasons.append("Exceeds the modeled jaw opening")
            if angles:
                reachable = angles.tilt_deg <= data["delta_model"]["max_tilt_deg"]
                candidate["wrist_reachable"] = reachable
                candidate["wrist_requires_finger_swap"] = False
                candidate["direction_error_deg"] = 0.0
            else:
                alignment = np.clip(np.dot(unit(candidate["normal_outward"]), direction), -1, 1)
                candidate["direction_error_deg"] = math.degrees(math.acos(float(alignment)))
                if data.get("generated_clearance_z_offset_mm") == GRASP_Z_OFFSET_MM:
                    clearance = candidate["clearance"]
                solutions = self.grasp_wrist_solutions(data, candidate, calibration, start_angles)
                candidate["wrist_reachable"] = bool(solutions)
                candidate["wrist_requires_finger_swap"] = bool(solutions) and all(
                    fingers_swapped(rotation(solution, calibration), candidate["closing_axis"])
                    for solution in solutions
                )
            if clearance is not None and not clearance["is_free"]:
                reasons.append(clearance.get("reason") or clearance.get("colliding_part") or "Local collision")
            if not angles and candidate["direction_error_deg"] > tolerance:
                reasons.append("Outside the requested direction tolerance")
            candidate["review_clearance_mm"] = clearance["min_clear_mm"] if clearance else None
            candidate["clearance_pending"] = candidate["wrist_reachable"] and clearance is None
            candidate["rejection_reasons"] = reasons
            candidate["available"] = not reasons and candidate["wrist_reachable"] and clearance is not None
        data["candidates"].sort(
            key=lambda item: (
                not item["available"],
                not item["wrist_reachable"],
                -(
                    item["review_clearance_mm"]
                    if item["review_clearance_mm"] is not None
                    else math.inf
                ),
                item["direction_error_deg"],
                item["view_rank"],
            )
        )

    def solve_grasp(self, data, candidate_id, override_rejection=False):
        self.decorate_candidates(data)
        chosen = next(
            (item for item in data["candidates"] if item["id"] == candidate_id), None
        )
        if not chosen:
            raise ValueError("Choose a grasp from the current review")
        profile = data["grasp_profile"]
        calibration = self.wrist_calibration(data)
        angles = self.profile_angles(profile) if profile != "none" else None
        if angles and angles.tilt_deg > data["delta_model"]["max_tilt_deg"]:
            raise ValueError("The selected profile exceeds the controller's tilt limit")
        if chosen["clearance_pending"]:
            self.choose_grasp_profile(data, profile)
            override_rejection = False
            if chosen["clearance_pending"]:
                raise ValueError("Check clearance at the grasp position before planning")
        rejections = chosen["rejection_reasons"]
        if rejections and override_rejection is not True:
            raise ValueError("Confirm the rejected-grasp override before planning the approach")
        pose = self.robot_state(data)
        start_angles = LocalAngles.model_validate(pose["angles"])
        solutions = [angles] if angles else self.grasp_wrist_solutions(data, chosen, calibration, start_angles)
        if not solutions:
            raise ValueError(
                f"Planning blocked for {chosen['id']}. Its wrist orientation is outside the calibrated tilt and shaft limits."
            )
        duration = self.settings["duration_s"]
        problem = None
        for solution in solutions:
            physical_rotation = rotation(solution, calibration)
            outward = -physical_rotation[:, 2] if angles else unit(chosen["normal_outward"])
            target = 1000 * (
                vector(chosen["preview_center_m"])
                + physical_rotation @ vector(self.settings["tool_offset_m"])
            )
            pregrasp = target + self.settings["standoff_mm"] * outward
            above = pregrasp + [0, 0, self.settings["clearance_mm"]]
            upright = solution.model_copy(
                update={"tilt_deg": self.home_angles(data).tilt_deg}
            )
            route = self.yaw_route(data, pose["tcp"], start_angles, upright) + [
                self.travel(
                    "Move above the pre-grasp point and set tilt",
                    above,
                    upright,
                    solution,
                ),
                movement(
                    "Descend to the pre-grasp point", pregrasp, solution, duration
                ),
                movement("Approach the object", target, solution, duration),
            ]
            try:
                self.preflight(data, pose, route)
            except ServiceFailure as error:
                problem = str(error)
                continue
            data["selected"] = chosen["id"]
            data["expected_pose"] = pose
            data["grasp"] = {
                "target": target.tolist(),
                "pregrasp": pregrasp.tolist(),
                "above": above.tolist(),
                "angles": solution.model_dump(),
                "fingers_swapped": angles is None and fingers_swapped(physical_rotation, chosen["closing_axis"]),
                "orientation_profile": profile if angles else None,
                "grasp_z_offset_mm": GRASP_Z_OFFSET_MM,
                "local_shaft_reference_deg": data.get("local_shaft_reference_deg"),
                "local_shaft_sign": data.get("local_shaft_sign"),
                "jog_mm": [0, 0, 0],
                "overridden_rejections": rejections,
            }
            if angles:
                data["grasp"]["profile_clearance"] = data["grasp_profile_checks"][profile][chosen["id"]]
            self.archive(data).update(
                data,
                action={
                    "selected_grasp": {
                        "id": chosen["id"],
                        "candidates": data["grasp_record"],
                        "pose": data["grasp"],
                        "direction": profile.split("_", 1)[0] if angles else (
                            "top" if data["fallback"] else self.action(data)["direction"]
                        ),
                    }
                },
            )
            self.schedule(
                data,
                [{"label": "Open fingers for approach", "finger": "open"}, *route],
                "close_ready",
            )
            return
        raise ValueError(
            f"The candidate approach exceeds the controller limits. {problem}"
        )

    @staticmethod
    def home_angles(data):
        tilt = data["delta_model"]["calibration"]["tilt_zero_deg"]
        if not 0 <= tilt <= data["delta_model"]["max_tilt_deg"]:
            raise ValueError(
                "Calibrated perpendicular tilt is outside the active controller limits"
            )
        return LocalAngles(tilt_deg=tilt, spin_deg=90, base_rotation_deg=180)

    def yaw_route(self, data, point, start, goal):
        span = max(
            abs(start.spin_deg - goal.spin_deg),
            abs(start.base_rotation_deg - goal.base_rotation_deg),
        )
        if span < 1e-6:
            return []
        self.check_rotation(data, point, start, point, goal)
        duration = self.settings["rotation_s_per_90_deg"] * span / 90
        step = movement(
            "Rotate shaft and upper mount at perpendicular tilt",
            point,
            goal,
            duration,
        )
        step["yaw_only"] = True
        return [step]

    def travel(self, label, point, start, goal):
        duration = self.settings["duration_s"]
        if abs(start.tilt_deg - goal.tilt_deg) > 1e-6:
            tilt_time = (
                self.settings["rotation_s_per_90_deg"]
                * abs(start.tilt_deg - goal.tilt_deg)
                / 90
            )
            duration = max(duration, tilt_time) * self.settings["tilt_move_multiplier"]
        return movement(label, point, goal, duration)

    @staticmethod
    def check_rotation(data, start_point, start, end_point, end):
        if (
            abs(start.spin_deg - end.spin_deg) < 1e-6
            and abs(start.base_rotation_deg - end.base_rotation_deg) < 1e-6
        ):
            return
        perpendicular = EpisodeRunner.home_angles(data).tilt_deg
        if (
            abs(start.tilt_deg - perpendicular) > 1e-6
            or abs(end.tilt_deg - perpendicular) > 1e-6
            or np.linalg.norm(vector(start_point) - vector(end_point)) > 1e-6
        ):
            raise ValueError(
                "Shaft and upper mount can rotate only at a stationary TCP and calibrated perpendicular tilt"
            )

    def home_route(self, data, point, angles):
        home, goal = self.settings["staging_mm"], self.home_angles(data)
        upright = angles.model_copy(update={"tilt_deg": goal.tilt_deg})
        path = []
        if np.linalg.norm(vector(point) - vector(home)) > 1e-6 or angles != upright:
            path.append(
                self.travel(
                    "Return to home and make the hand perpendicular",
                    home,
                    angles,
                    upright,
                )
            )
        return path + self.yaw_route(data, home, upright, goal)

    def setup_home(self, data):
        pose = self.robot_state(data)
        route = self.home_route(
            data, pose["tcp"], LocalAngles.model_validate(pose["angles"])
        )
        self.preflight(data, pose, route)
        if route:
            self.schedule(data, route, "start_capture")
        else:
            data.update(stage="start_capture", home_initialized=True)

    def preflight(self, data, pose, route, samples_per_move=2):
        calibration = Calibration.model_validate(data["delta_model"]["calibration"])
        angles = LocalAngles.model_validate(pose["angles"])
        geometry = data["delta_model"]["geometry"]
        length = (
            calibration.tcp_length_mm
            or geometry["pivot_to_body_mm"] + geometry["fingers_length_mm"]
        )
        reference = (
            vector(pose["tcp"])
            - length * (rotation(angles, calibration)[:, 2] - [0, 0, -1])
        ).tolist()
        point = pose["tcp"]
        path = []
        elapsed = 0.0
        for step in route:
            end = LocalAngles.model_validate(step["body"]["orientation"])
            endpoint = list(step["body"]["position_mm"].values())
            self.check_rotation(data, point, angles, endpoint, end)
            result = self.delta.inspect(
                step["body"], reference, angles.model_dump(), samples=samples_per_move
            )
            self.check_sample_model(data, result)
            last = result["samples"][-1]
            reference = last["downward_reference_mm"]
            point, angles = last["tcp_mm"], end
            if samples_per_move > 2:
                for sample in self.wrist_preview_samples(data, result["samples"])[1 if path else 0:]:
                    path.append({**sample, "time_s": elapsed + sample["time_s"], "segment_label": step["label"]})
                elapsed += step["body"]["duration_s"]
        return path

    @staticmethod
    def check_sample_model(data, result):
        if any(
            result[key] != data["delta_model"][key]
            for key in ("geometry", "calibration")
        ):
            raise ValueError(
                "The Delta preview and active model disagree. Refresh the standalone controller."
            )

    def wrist_preview_samples(self, data, samples):
        calibration = self.wrist_calibration(data)
        server = data["delta_model"]["calibration"]
        if (
            calibration.spin_reference_deg == server.get("spin_reference_deg", 90)
            and calibration.spin_sign == server.get("spin_sign", 1)
        ):
            return samples
        geometry = Geometry.model_validate(data["delta_model"]["geometry"])
        corrected = []
        for sample in samples:
            local = scene(
                sample["downward_reference_mm"],
                LocalAngles.model_validate(sample["orientation"]),
                geometry,
                calibration,
            )
            # Shaft calibration rotates the fingers around the tool axis. The server's
            # planned TCP path, actuator targets and execution checks still apply.
            corrected.append({
                **sample,
                **{key: local[key] for key in (
                    "rotation", "finger_closing_axis", "tip_positions_mm", "physical_angles_deg",
                )},
            })
        return corrected

    @staticmethod
    def schedule(data, queue, after):
        data.update(
            queue=queue,
            after_queue=after,
            stage="motion_queue",
            preview=None,
            path=None,
            motion_record=None,
        )

    def prepare_next(self, data, pose=None):
        if pose is None:
            pose = self.robot_state(data)
        step = data["queue"][0]
        if "finger" in step:
            data.update(stage="review_fingers", finger=step["finger"])
            return
        if step.get("yaw_only"):
            step["body"]["position_mm"] = dict(zip("xyz", pose["tcp"], strict=True))
        self.check_rotation(
            data,
            pose["tcp"],
            LocalAngles.model_validate(pose["angles"]),
            list(step["body"]["position_mm"].values()),
            LocalAngles.model_validate(step["body"]["orientation"]),
        )
        preview = self.delta.prepare(step["body"])
        try:
            if preview["server_session_id"] != data["delta_model"]["server_session_id"]:
                raise ValueError(
                    "The prepared move belongs to another controller session"
                )
            path = self.delta.sample(preview)
            self.check_sample_model(data, path)
            if not np.allclose(
                path["samples"][-1]["downward_reference_mm"], preview["target_delta_mm"]
            ):
                raise ValueError(
                    "The sampled path differs from the controller's prepared endpoint"
                )
            samples = self.wrist_preview_samples(data, path["samples"])
        except (ServiceFailure, ServiceConnection, ValueError):
            try:
                self.delta.cancel(preview["id"])
            except (ServiceFailure, ServiceConnection):
                pass
            raise
        record = self.archive(data).preview(data, step, preview, samples)
        data.update(stage="review_motion", preview=preview, path=samples, motion_record=record)

    def submit_approved(self, data, reviewed):
        if data["delta_model"]["backend"] == "live" and reviewed is not True:
            raise ValueError(
                "Confirm the workspace and approved segment in the live cell"
            )
        pose = self.robot_state(data)
        command = (
            data["preview"]["id"]
            if data["stage"] == "review_motion"
            else data["finger"]
        )
        request_id = data.pop("retry_request_id", None) or uuid4().hex
        prior_stage = data["stage"]
        if prior_stage == "review_fingers":
            # A finger command can change what the gripper is carrying even if it fails.
            data.pop("motion_history", None)
        elif data.get("motion_revert"):
            data["motion_revert"]["started"] = True
        data.update(
            command={
                "id": request_id,
                "command": command,
                "previous_stage": prior_stage,
                "start_pose": pose,
            },
            stage="robot_pending",
            operation=None,
        )
        self.save(data)  # Keep the request identity even if the HTTP response is lost.
        self.archive(data).update_move(
            data.get("motion_record"), status="approved", request_id=request_id
        )
        try:
            op = self.delta.command(command, request_id)
        except ServiceFailure as error:
            if error.status < 500:
                self.archive(data).update_move(data.get("motion_record"), status="rejected")
                self.interrupt_command(data, str(error))
            raise
        data["command"]["operation_id"] = op["id"]

    @staticmethod
    def interrupt_command(data, message):
        finger = data["command"]["previous_stage"] == "review_fingers"
        data.update(stage="recover_fingers" if finger else "recover_motion", message=message)

    def poll_command(self, data):
        try:
            op = self.delta.operation(data["command"]["id"])
        except ServiceFailure as error:
            if error.status != 404:
                raise
            self.interrupt_command(data, "Delta has no record of this request. Inspect the devices before continuing.")
            return
        data["operation"] = op
        if op["status"] not in TERMINAL_OPERATION:
            data["stage"] = "robot_pending"
            return
        if op["status"] != "completed":
            self.archive(data).update_move(
                data.get("motion_record"), status=op["status"], result=op
            )
            reason = "Finger command" if data["command"]["previous_stage"] == "review_fingers" else "Delta motion"
            error = (op.get("error") or {}).get("message")
            self.interrupt_command(data, f"{reason} {op['status']}. {error or 'Inspect the devices.'}")
            return
        try:
            pose = self.robot_state(data, stationary=data["command"]["previous_stage"] == "review_fingers")
        except (ServiceFailure, ServiceConnection, ValueError) as error:
            self.interrupt_command(data, f"Delta reported completion, but the endpoint could not be verified. {error}")
            return
        if data["preview"] is not None and (
            np.linalg.norm(
                vector(pose["tcp"]) - vector(data["preview"]["target_tcp_mm"])
            )
            > 3
            or pose["angles"] != data["preview"]["target_hand_local"]
        ):
            self.archive(data).update_move(
                data.get("motion_record"), status="endpoint_mismatch", result=op
            )
            self.interrupt_command(data, "Delta state differs from the reviewed endpoint. Inspect the devices.")
            return
        self.archive(data).update_move(
            data.get("motion_record"), status="completed", result=op
        )
        if data.get("motion_record") and data.get("home_initialized"):
            self.archive(data).update(
                data, action={"trajectory": self.archive(data).trajectory(data)}
            )
        self.finish_queue_step(data, pose, executed=True)

    def finish_queue_step(self, data, pose, *, executed=False):
        revert = data.get("motion_revert")
        step = data["queue"][0]
        if not revert:
            if not executed or "finger" in step:
                data.pop("motion_history", None)
            elif (data.get("command") or {}).get("start_pose"):
                grasp = data.get("grasp") or {}
                data.setdefault("motion_history", []).append({
                    "label": step["label"],
                    "record": data.get("motion_record"),
                    "start_pose": data["command"]["start_pose"],
                    "end_pose": pose,
                    "queue": deepcopy(data["queue"]),
                    "after_queue": data["after_queue"],
                    "home_initialized": data.get("home_initialized", False),
                    "offsets": {key: grasp[key] for key in ("jog_mm", "jog_deg") if key in grasp},
                })
        data["queue"].pop(0)
        if "jog_total" in step:
            data["grasp"]["jog_mm"] = step["jog_total"]
        data.update(
            expected_pose=pose,
            command=None,
            preview=None,
            path=None,
            motion_record=None,
            message=None,
            stage="motion_queue" if data["queue"] else data["after_queue"],
        )
        if data["stage"] == "start_capture":
            data["home_initialized"] = True
        if revert and not data["queue"]:
            previous = data["motion_history"].pop()
            data.pop("motion_revert")
            data["home_initialized"] = previous["home_initialized"]
            grasp = data.get("grasp") or {}
            for key in ("jog_mm", "jog_deg"):
                grasp.pop(key, None)
            grasp.update(previous["offsets"])
            if previous["after_queue"] == "capture_placement":
                data.update(placement_camera=None, placement_view=None, placement_point=None)
            self.schedule(data, previous["queue"], previous["after_queue"])

    def preview_revert(self, data):
        if (data["stage"] not in REVERT_STAGES or data.get("motion_revert")
                or not data.get("motion_history")):
            raise ValueError("There is no completed movement to revert at this step")
        previous = data["motion_history"][-1]
        pose = self.robot_state(data)
        self.require_recovery_pose(pose, previous["end_pose"])
        start = LocalAngles.model_validate(pose["angles"])
        saved = previous["start_pose"]
        goal = LocalAngles.model_validate(saved["angles"])
        point = saved["tcp"]
        duration = previous["queue"][0]["body"]["duration_s"]
        route = []
        if start.vector()[1:] != goal.vector()[1:]:
            route = self.yaw_route(data, pose["tcp"], start, goal)
        if not route or np.linalg.norm(vector(pose["tcp"]) - vector(point)) > 1e-6:
            route.append(movement("Return to the saved pose", point, goal, duration))
        for step in route:
            step["reverts_move"] = previous["record"]
            step["relative_jog"] = previous["queue"][0].get("relative_jog", False)
        self.preflight(data, pose, route)
        stage = data["stage"]
        if data.get("preview"):
            self.delta.cancel(data["preview"]["id"])
            self.archive(data).update_move(data.get("motion_record"), status="discarded_for_revert")
            stage = "motion_queue"
        data["motion_revert"] = {
            "label": previous["label"],
            "started": False,
            "resume_stage": stage,
            "queue": data.get("queue", []),
            "after_queue": data.get("after_queue"),
        }
        self.schedule(data, route, "motion_queue")
        self.prepare_next(data, pose=pose)

    def cancel_revert(self, data):
        revert = data.get("motion_revert")
        if not revert or revert["started"] or data["stage"] not in {"motion_queue", "review_motion"}:
            raise ValueError("This revert has already started or is unavailable")
        if data.get("preview"):
            self.delta.cancel(data["preview"]["id"])
            self.archive(data).update_move(data.get("motion_record"), status="discarded")
        self.schedule(data, revert["queue"], revert["after_queue"])
        data.pop("motion_revert")
        data["stage"] = revert["resume_stage"]

    @staticmethod
    def require_recovery_review(reviewed):
        if reviewed is not True:
            raise ValueError("Inspect the workcell and confirm the recovery before continuing")

    def check_interrupted_command(self, data, previous_stage):
        command = data.get("command")
        if not command:
            return
        if command["previous_stage"] != previous_stage:
            raise ValueError("The saved request belongs to another review step")
        try:
            operation = self.delta.operation(command["id"])
        except ServiceFailure as error:
            if error.status != 404:
                raise
        else:
            data["operation"] = operation
            if operation["status"] not in TERMINAL_OPERATION:
                raise ValueError("Wait for the existing Delta command to finish before continuing")
            return operation

    @staticmethod
    def require_recovery_pose(pose, expected):
        current_angles = LocalAngles.model_validate(pose["angles"]).vector()
        expected_angles = LocalAngles.model_validate(expected["angles"]).vector()
        if (np.linalg.norm(vector(pose["tcp"]) - vector(expected["tcp"])) > 2
                or np.max(np.abs(np.subtract(current_angles, expected_angles))) > 0.2):
            raise ValueError("Restore the required TCP and wrist pose in the Delta panel before skipping or retrying")

    def recover_motion(self, data, reviewed, skip=False):
        self.require_recovery_review(reviewed)
        operation = self.check_interrupted_command(data, "review_motion")
        pose = self.robot_state(data, stationary=False)
        old_record = data.get("motion_record")
        recovery = {
            "request": data.get("command"),
            "operation": data.get("operation"),
            "move": old_record,
            "pose": pose,
        }
        if skip:
            preview = data["preview"]
            self.require_recovery_pose(pose, {
                "tcp": preview["target_tcp_mm"], "angles": preview["target_hand_local"],
            })
        if operation is None:
            # Expire the old verify token before proceeding so a late request
            # cannot start this movement after a new path has been prepared.
            self.delta.cancel(data["preview"]["id"])
        if skip:
            self.archive(data).update_move(
                old_record, status="skipped_verified_endpoint", recovery_pose=pose,
            )
            self.finish_queue_step(data, pose)
        else:
            # The current pose can differ after a partial move or manual correction.
            # Prepare it as a new path with the same goal and a separate approval.
            self.prepare_next(data, pose=pose)
            data.update(expected_pose=pose, command=None, operation=None)
        data["last_recovery"] = recovery

    def recover_fingers(self, data, reviewed, skip=False):
        self.require_recovery_review(reviewed)
        operation = self.check_interrupted_command(data, "review_fingers")
        pose = self.robot_state(data, stationary=False)
        self.require_recovery_pose(pose, data["expected_pose"])
        if skip:
            data["last_recovery"] = {"request": data.get("command"), "finger": data["finger"], "pose": pose}
            self.finish_queue_step(data, pose)
            return
        stage = data["stage"]
        if stage in {"inspect_grasp", "inspect_release"}:
            finger = "close" if stage == "inspect_grasp" else "open"
            self.schedule(data, [{"label": f"Retry finger {finger}", "finger": finger}], stage)
        if data.get("command") and operation is None:
            # Keep the same idempotency key if the controller never saw the reply.
            data["retry_request_id"] = data["command"]["id"]
        data.update(stage="review_fingers", finger=data["queue"][0]["finger"],
                    command=None, expected_pose=pose, operation=None)

    def jog(self, data, delta_mm, delta_deg=None):
        shift = vector(delta_mm)
        turn = vector([0, 0, 0] if delta_deg is None else delta_deg)
        if not (shift.any() or turn.any()):
            raise ValueError("Enter a nonzero position or wrist adjustment")
        pose = self.robot_state(data)
        final_jog = data["stage"] == "close_ready"
        after = "close_ready" if final_jog else data["after_queue"]
        start = LocalAngles.model_validate(pose["angles"])
        queue = deepcopy(data.get("queue") or [])
        if after == "close_ready":
            total = vector(queue[-1].get("jog_total", data["grasp"]["jog_mm"]) if queue else data["grasp"]["jog_mm"]) + shift
            total_turn = vector(data["grasp"].get("jog_deg", [0, 0, 0])) + turn
            if final_jog:
                queue = [movement("Apply relative robot-frame jog", pose["tcp"], start, self.settings["duration_s"])]
                queue[0]["relative_jog"] = True
            else:
                queue = [step for step in queue if not (step.get("yaw_only") or step.get("adjustment_setup"))]
            angle_keys = ("tilt_deg", "spin_deg", "base_rotation_deg")
            previous = start
            for step in queue:
                body = step["body"]
                goal = LocalAngles.model_validate({
                    key: body["orientation"][key] + delta for key, delta in zip(angle_keys, turn, strict=True)
                })
                point = vector(list(body["position_mm"].values())) + shift
                revised = self.travel(step["label"], point, previous, goal)["body"]
                revised["duration_s"] = max(body["duration_s"], revised["duration_s"])
                step["body"] = revised
                step.pop("jog_total", None)
                previous = goal
            first = LocalAngles.model_validate(queue[0]["body"]["orientation"])
            setup = self.adjustment_wrist_setup(data, pose["tcp"], start, first)
            if setup:
                travel = self.travel(queue[0]["label"], list(queue[0]["body"]["position_mm"].values()),
                                     LocalAngles.model_validate(setup[-1]["body"]["orientation"]), first)
                queue[0]["body"]["duration_s"] = max(queue[0]["body"]["duration_s"], travel["body"]["duration_s"])
            for step in setup:
                step["adjustment_setup"] = True
                step["relative_jog"] = bool(queue[0].get("relative_jog"))
            queue = setup + queue
        else:
            if turn.any():
                raise ValueError("Wrist adjustments are available during the grasp approach and final grasp review")
            if queue[0].get("yaw_only") and not (len(queue) > 1 and queue[1].get("after_yaw_adjustment")):
                body = queue[0]["body"]
                added = movement("Move by the requested XYZ adjustment", list(body["position_mm"].values()),
                                 body["orientation"], self.settings["duration_s"])
                added["after_yaw_adjustment"] = True
                queue.insert(1, added)
            first = queue[1] if queue[0].get("yaw_only") else queue[0]
            body = first["body"]
            point = vector(list(body["position_mm"].values())) + shift
            body["position_mm"] = dict(zip("xyz", point.tolist(), strict=True))
        path = self.preflight(data, pose, [step for step in queue if "body" in step], samples_per_move=31)
        data["adjustment_draft"] = {
            "pose": pose, "queue": queue, "after": after, "path": path,
            "grasp_offsets": {"jog_mm": total.tolist(), "jog_deg": total_turn.tolist()}
            if after == "close_ready" else None,
        }

    def apply_adjustment(self, data):
        draft = data["adjustment_draft"]
        pose = self.robot_state(data)
        if (np.linalg.norm(vector(pose["tcp"]) - vector(draft["pose"]["tcp"])) > 0.5
                or pose["angles"] != draft["pose"]["angles"]):
            raise ValueError("The robot moved since the adjustment preview. Discard it and preview the adjustment again.")
        if data["preview"] is not None:
            self.delta.cancel(data["preview"]["id"])
            self.archive(data).update_move(data.get("motion_record"), status="adjusted")
        if draft["grasp_offsets"] is not None:
            data["grasp"].update(draft["grasp_offsets"])
        self.schedule(data, draft["queue"], draft["after"])
        data.pop("adjustment_draft")
        self.prepare_next(data)

    def adjustment_wrist_setup(self, data, point, start, goal):
        if np.allclose(start.vector()[1:], goal.vector()[1:], rtol=0, atol=1e-6):
            return []
        tilt = self.home_angles(data).tilt_deg
        upright = start.model_copy(update={"tilt_deg": tilt})
        next_upright = goal.model_copy(update={"tilt_deg": tilt})
        setup = [] if start == upright else [self.travel(
            "Bring the wrist to perpendicular at the current TCP", point, start, upright
        )]
        return setup + self.yaw_route(data, point, upright, next_upright)

    def retreat(self, data):
        pose = self.robot_state(data)
        grasp = data["grasp"]
        shift = vector(grasp["jog_mm"])
        settings = self.settings
        duration = settings["duration_s"]
        angles = LocalAngles.model_validate(pose["angles"])
        lifted = vector(grasp["above"]) + shift
        route = [
            movement(
                "Withdraw along the approach direction",
                vector(grasp["pregrasp"]) + shift,
                pose["angles"],
                duration,
            ),
            movement(
                "Lift the carried object",
                lifted,
                pose["angles"],
                duration,
            ),
        ] + self.home_route(data, lifted, angles)
        self.preflight(data, pose, route)
        after = (
            "target_held"
            if self.action(data)["action"] == "grasp"
            else "capture_placement"
        )
        data.update(placement_camera=None, placement_view=None, placement_point=None)
        self.schedule(data, route, after)

    def capture_placement(self, data, camera_id):
        if camera_id not in data["camera_ids"]:
            raise ValueError("Choose a camera from the episode")
        self.robot_state(data)
        data.update(
            stage="capture_placement",
            placement_camera=camera_id,
            placement_view=None,
            placement_point=None,
        )
        self.start_kinect_job(
            data,
            "placement-capture",
            camera_id=camera_id,
            purpose="preview",
            pairs=self.settings["capture_pairs"],
        )

    def resolve_placement(self, data, capture_id, pixel):
        view = data["placement_view"]
        if capture_id != view["capture_id"]:
            raise ValueError("Choose a point on the current placement view")
        data["placement_point"] = None
        self.robot_state(data)
        result = self.kinect.post(
            self.kinect_path(data, "retrieval-placement-pixel"),
            {
                "capture_id": capture_id,
                "pixel": pixel,
                "registration_id": data["kinect_registration"]["robot_registration_id"],
            },
        )
        if (
            result["capture_id"] != capture_id
            or result["pixel"] != pixel
            or result["camera_id"] != view["camera_id"]
            or (result["frame"], result["units"]) != ("robot_base", "m")
            or any(
                result[key] != value
                for key, value in data["kinect_registration"].items()
            )
        ):
            raise ValueError(
                "The measured pixel belongs to another capture or robot frame"
            )
        data["placement_point"] = {
            **result,
            "surface_mm": (vector(result["xyz_m"]) * 1000).tolist(),
        }

    def place(self, data, offset_mm):
        selected = data["placement_point"]
        if selected is None:
            raise ValueError("Click a placement pixel with measured depth first")
        if (
            type(offset_mm) not in (int, float)
            or not math.isfinite(offset_mm)
            or offset_mm < 0
        ):
            raise ValueError(
                "Enter a finite release height at or above the clicked surface"
            )
        pose = self.robot_state(data)
        angles = self.home_angles(data)
        if pose["angles"] != angles.model_dump():
            raise ValueError(
                "Return to the calibrated home orientation before placement"
            )
        up = unit(self.settings["table_up"])
        if np.dot(up, [0, 0, 1]) < math.cos(math.radians(1)):
            raise ValueError(
                "The robot Z axis must be perpendicular to the placement surface"
            )
        release = vector(selected["surface_mm"]) + offset_mm * up
        home = vector(pose["tcp"])
        home_height, release_height = float(home @ up), float(release @ up)
        height = max(home_height - PLACEMENT_TRAVEL_DROP_MM, release_height)
        home_high = home + max(0.0, height - home_height) * up
        drop_high = release + (height - release @ up) * up
        duration = self.settings["duration_s"]
        route = self.placement_route(
            home,
            angles,
            duration,
            [
                ("Raise the object at home", home_high),
                ("Travel over the selected placement point", drop_high),
                ("Lower to the reviewed release height", release),
            ],
        )
        self.preflight(data, pose, route)
        placement = {
            **selected,
            "view": data["placement_view"],
            "release_offset_mm": offset_mm,
            "release_tcp_mm": release.tolist(),
            "drop_high_mm": drop_high.tolist(),
            "home_high_mm": home_high.tolist(),
            "return_height_mm": float((release + max(0.0, home_height - release_height) * up)[2]),
            "orientation": angles.model_dump(),
        }
        data["placement"] = placement
        reference = f"{self.archive(data).action_folder(data)}/placement/placement.json"
        atomic_json(self.folder(data) / reference, placement)
        self.archive(data).update(data, action={"placement": reference})
        self.schedule(
            data,
            [
                *route,
                {
                    "label": "Open fingers at the reviewed release point",
                    "finger": "open",
                },
            ],
            "inspect_release",
        )

    @staticmethod
    def placement_route(start, angles, duration, checkpoints):
        route = []
        for label, endpoint in checkpoints:
            if np.linalg.norm(vector(start) - vector(endpoint)) > 1e-6:
                route.append(movement(label, endpoint, angles, duration))
            start = endpoint
        return route

    def return_from_placement(self, data):
        pose = self.robot_state(data)
        placement = data["placement"]
        release = vector(pose["tcp"])
        lift_height = max(release[2], placement.get("return_height_mm", placement["drop_high_mm"][2]))
        route = self.placement_route(
            pose["tcp"],
            self.home_angles(data),
            self.settings["duration_s"],
            [
                ("Lift vertically from the placement point", [*release[:2], lift_height]),
                ("Travel back over home", [*placement["home_high_mm"][:2], lift_height]),
                ("Return to the home position", self.settings["staging_mm"]),
            ],
        )
        self.preflight(data, pose, route)
        if route:
            self.schedule(data, route, "removed")
        else:
            data["stage"] = "removed"

    def begin_recap(self, data, removed_id, *, repeat=False):
        data.pop("motion_history", None)
        data.update(
            removed_id=removed_id,
            capture_pass=data.get("capture_pass", 1) + 1,
            previous_photos=data["previous_photos"] if repeat else data["photos"],
            photos=[],
            observation_ref=None,
            stage="start_capture",
        )

    def advance(self, data):
        stage = data["stage"]
        if stage == "connect_episode":
            self.connect_episode(data)
        elif stage == "setup_home":
            self.setup_home(data)
        elif stage == "start_capture":
            self.start_capture(data)
        elif stage == "capture":
            self.robot_state(data)
            self.start_kinect_job(
                data,
                "capture",
                camera_id=data["camera_ids"][data["capture_index"]],
                purpose="scene",
                scene_id=data["scene_id"],
                stationary_confirmed=True,
                pairs=self.settings["capture_pairs"],
            )
        elif stage == "review_view":
            data["photos"].append(data.pop("pending_photo"))
            data["capture_index"] += 1
            data["stage"] = (
                "finish_scene"
                if data["capture_index"] == len(data["camera_ids"])
                else "capture"
            )
        elif stage == "finish_scene":
            self.start_kinect_job(data, "finish-scene", scene_id=data["scene_id"])
        elif stage == "archive_observation":
            self.archive_scene(data)
        elif stage == "review_scene":
            self.confirm_scene(data)
        elif stage == "refresh_masks":
            self.start_kinect_job(
                data,
                "episode-masks",
                scene_id=data["scene_id"],
                episode_id=data["kinect_episode_id"],
                object_id=self.action(data)["object_id"],
                expansion=0,
            )
        elif stage == "review_masks":
            if not data["masks"]:
                raise ValueError(
                    "Save a mask in Kinect for the current object, then reload the masks"
                )
            if self.reuse_filtered_cloud(data):
                return
            self.start_kinect_job(
                data,
                "retrieval-pair",
                scene_id=data["scene_id"],
                object_id=self.action(data)["object_id"],
                registration_id=data["kinect_registration"]["robot_registration_id"],
                mask_revision_ids=[mask["revision_id"] for mask in data["masks"]],
            )
        elif stage == "review_cloud":
            self.start_generator(data)
        elif stage == "motion_queue":
            self.prepare_next(data)
        elif stage == "close_ready":
            self.schedule(
                data,
                [{"label": "Close fingers on the selected object", "finger": "close"}],
                "inspect_grasp",
            )
        elif stage == "inspect_grasp":
            self.retreat(data)
        elif stage == "inspect_release":
            self.return_from_placement(data)
        elif stage in {"removed", "target_held"}:
            self.begin_recap(data, self.action(data)["object_id"])
        else:
            raise ValueError("Choose an action available at the current stage")

    def dispatch(self, body):
        with self.lock:
            data = self.load()
            if not data or (data["id"], data["revision"]) != (
                body.get("id"),
                body.get("revision"),
            ):
                raise ValueError("This review is stale. Reload the current episode.")
            command = body.get("command")
            stage = data["stage"]
            data.pop("last_recovery", None)
            data.pop("poll_paused", None)
            data["message"] = None
            try:
                if (
                    command not in {"stop", "abandon"}
                    and data["settings"] != self.settings
                ):
                    raise ValueError(
                        "The orchestrator profile changed. Start a new episode."
                    )
                if command == "stop" and stage not in {"complete", "abandoned"}:
                    if data["delta_model"]["backend"] == "live" and not self.allow_live:
                        raise ValueError(
                            "Restart the orchestrator in live mode or use the standalone stop control"
                        )
                    data.pop("adjustment_draft", None)
                    data.pop("kinect_recovery", None)
                    data.pop("retry_request_id", None)
                    data.update(stage="halted", job=None)
                    self.save(data)
                    self.delta.stop()
                    data["message"] = (
                        "Stop requested. Inspect the devices in the Delta panel."
                    )
                elif command == "abandon" and stage not in {"complete", "abandoned"}:
                    if (
                        data["job"]
                        or stage == "generating"
                        or (self.future and not self.future.done())
                    ):
                        raise ValueError(
                            "Wait for the pending job, or cancel it in Kinect first"
                        )
                    if stage == "robot_pending":
                        raise ValueError(
                            "Resolve or stop the pending robot command before abandoning"
                        )
                    if body.get("reviewed") is not True:
                        raise ValueError(
                            "Confirm the physical workcell state before abandoning"
                        )
                    if stage == "review_motion":
                        self.delta.cancel(data["preview"]["id"])
                    data.pop("adjustment_draft", None)
                    data["stage"] = "abandoned"
                elif stage in {"complete", "abandoned", "halted"}:
                    raise ValueError("This episode is closed or halted")
                elif data.get("adjustment_draft"):
                    if command == "apply_adjustment":
                        self.apply_adjustment(data)
                    elif command == "discard_adjustment":
                        data.pop("adjustment_draft")
                    else:
                        raise ValueError("Apply or discard the adjustment before continuing")
                elif data["job"]:
                    if command == "poll":
                        self.poll_kinect(data)
                    elif command == "retry_missing" and data["job"]["id"] is None:
                        self.require_recovery_review(body.get("reviewed"))
                        self.poll_kinect(data)
                        if data["job"] and data["job"]["id"] is None:
                            if self.kinect.workspace(data["workspace_id"]).get("busy"):
                                raise ValueError("Wait for Kinect to finish its current job")
                            self.kinect_job_failed(data, "No submission was found. Review the available recovery choices.")
                    else:
                        raise ValueError("Wait for the Kinect job")
                elif command in {"retry_kinect", "use_kinect_result"} and data.get("kinect_recovery"):
                    if command == "retry_kinect":
                        self.retry_kinect(data)
                    else:
                        self.use_kinect_result(data)
                elif command == "poll" and stage == "generating":
                    self.poll_generator(data)
                    if data["stage"] == "review_grasps":
                        self.decorate_candidates(data)
                elif command == "poll" and stage in {"robot_pending", "recover_motion", "recover_fingers"} and data.get("command"):
                    self.poll_command(data)
                elif command == "preview_revert":
                    self.preview_revert(data)
                elif command == "cancel_revert":
                    self.cancel_revert(data)
                elif command in {"retry_motion", "skip_motion"} and stage in {"recover_motion", "review_motion"}:
                    self.recover_motion(data, body.get("reviewed"), skip=command == "skip_motion")
                elif command == "skip_fingers" and stage == "recover_fingers":
                    self.recover_fingers(data, body.get("reviewed"), skip=True)
                elif command == "retry_fingers" and (
                    stage in {"recover_fingers", "review_fingers", "inspect_grasp", "inspect_release"}
                    or stage == "robot_pending" and (data.get("command") or {}).get("previous_stage") == "review_fingers"
                ):
                    self.recover_fingers(data, body.get("reviewed"))
                elif command == "recapture_view" and stage == "review_view":
                    data.update(stage="capture", pending_photo=None)
                elif (
                    command == "reload_masks"
                    and stage in {"refresh_masks", "review_masks"}
                    or command == "edit_masks"
                    and stage in {"review_cloud", "review_grasps"}
                ):
                    self.load_masks(data)
                    data.pop("kinect_recovery", None)
                elif command == "refresh_masks" and stage == "review_masks":
                    data["stage"] = "refresh_masks"
                elif command == "recapture_scene" and stage in {
                    "review_grasps",
                    "review_scene",
                }:
                    if stage == "review_scene" and data.get("observation_ref"):
                        self.archive(data).update(
                            data, observation=(data["observation_ref"], "repeated")
                        )
                    self.begin_recap(
                        data, data["removed_id"], repeat=stage == "review_scene"
                    )
                elif command == "mark_failure" and (
                    stage in {"inspect_grasp", "inspect_release"}
                    or stage == "review_scene"
                    and data["removed_id"] is not None
                ):
                    reason = {
                        "inspect_grasp": "Operator could not confirm the grasp",
                        "inspect_release": "Operator could not confirm release",
                        "review_scene": "Operator detected instability in the remaining scene",
                    }[stage]
                    if stage == "review_scene" and data.get("observation_ref"):
                        self.archive(data).update(
                            data,
                            observation=(data["observation_ref"], "scene_disturbance"),
                        )
                    data.update(stage="halted", message=reason, failure=reason)
                elif command == "choose_direction" and stage == "review_grasps":
                    data["fallback"] = body.get("fallback") is True
                    self.decorate_candidates(data)
                elif command == "choose_grasp_profile" and stage == "review_grasps":
                    self.choose_grasp_profile(data, body.get("profile"))
                elif command == "select_grasp" and stage == "review_grasps":
                    self.solve_grasp(data, body.get("candidate_id"), body.get("override_rejection"))
                elif command == "regenerate_grasps" and stage == "review_grasps":
                    self.start_generator(data)
                elif command == "capture_placement" and stage in {
                    "capture_placement",
                    "choose_placement",
                }:
                    self.capture_placement(data, body.get("camera_id"))
                elif command == "placement_pixel" and stage == "choose_placement":
                    self.resolve_placement(
                        data, body.get("capture_id"), body.get("pixel")
                    )
                elif (
                    command == "plan_placement"
                    and stage == "choose_placement"
                    and body.get("reviewed") is True
                ):
                    self.place(data, body.get("offset_mm"))
                elif command == "jog" and stage in {"close_ready", "review_motion"} and not data.get("motion_revert"):
                    self.jog(data, body.get("delta_mm"), body.get("delta_deg"))
                elif command == "execute" and stage in {
                    "review_motion",
                    "review_fingers",
                }:
                    self.submit_approved(data, body.get("reviewed"))
                elif command == "reprepare" and stage == "review_motion":
                    self.delta.cancel(data["preview"]["id"])
                    self.archive(data).update_move(
                        data.get("motion_record"), status="discarded"
                    )
                    data.update(stage="motion_queue", preview=None, path=None)
                elif command == "advance":
                    self.advance(data)
                else:
                    raise ValueError("Command is unavailable at this step")
            except (
                ServiceFailure,
                ServiceConnection,
                ValueError,
                OSError,
                StopIteration,
            ) as error:
                data["message"] = (
                    str(error)
                    or "A referenced record is missing from the standalone service"
                )
                if command == "poll":
                    data["poll_paused"] = True
            if data["stage"] != stage and command not in {"poll", "retry_missing"} and not data["job"]:
                data.pop("kinect_recovery", None)
            decisions = {
                "execute": ("reviewed",),
                "retry_fingers": ("reviewed",),
                "skip_fingers": ("reviewed",),
                "retry_motion": ("reviewed",),
                "skip_motion": ("reviewed",),
                "retry_missing": ("reviewed",),
                "jog": ("delta_mm", "delta_deg"),
                "select_grasp": ("candidate_id", "override_rejection"),
                "choose_direction": ("fallback",),
                "choose_grasp_profile": ("profile",),
                "capture_placement": ("camera_id",),
                "placement_pixel": ("capture_id", "pixel"),
                "plan_placement": ("offset_mm", "reviewed"),
            }
            detail = {key: body.get(key) for key in decisions.get(command, ())}
            self.checkpoint(data, command, stage_before=stage, decision=detail or None)
            return data
