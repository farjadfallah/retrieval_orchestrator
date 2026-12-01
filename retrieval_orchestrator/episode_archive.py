"""Portable point clouds, images and planned motion for one episode."""

import json
from hashlib import sha256

from replay import write_json


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    write_json(temporary, value)
    temporary.replace(path)


class EpisodeArchive:
    def __init__(self, root):
        self.root = root

    def initialize(self, data):
        actions = []
        for index, step in enumerate(data["actions"]):
            actions.append(
                {
                    **step,
                    "index": index,
                    "folder": self.action_folder(data, index),
                    "before": None,
                    "after": None,
                    "grasps": [],
                    "selected_grasp": None,
                }
            )
        atomic_json(
            self.root / "episode.json",
            {
                "schema_version": 1,
                "episode_id": data["id"],
                "workspace": data["workspace_name"],
                "initial_scene": data["scene_name"],
                "kinect_registration": data["kinect_registration"],
                "delta_model": data["delta_model"],
                "profile": data["settings"],
                "plan": "final_answer.json",
                "events": "events.jsonl",
                "initial": None,
                "observations": {},
                "actions": actions,
                "frame": "robot_base",
                "cloud_units": "m",
                "trajectory_kind": "planned_tcp",
                "status": "active",
            },
        )

    def update(self, data, *, episode=None, action=None, grasp=None, observation=None):
        path = self.root / "episode.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if episode:
            manifest.update(episode)
        if observation:
            reference, status = observation
            manifest["observations"][reference] = status
        if action or grasp:
            step = manifest["actions"][data["action_index"]]
            if action:
                step.update(action)
            if grasp and grasp not in step["grasps"]:
                step["grasps"].append(grasp)
        atomic_json(path, manifest)

    @staticmethod
    def action_folder(data, index=None):
        index = data["action_index"] if index is None else index
        return f"actions/{index + 1:02d}-id-{data['actions'][index]['object_id']}"

    def download(self, client, url, relative):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        client.download(url, path)
        return path

    def scene(self, client, folder, result, views):
        path = self.download(
            client, client.artifact(result["scene"]), f"{folder}/scene.ply"
        )
        with path.open("rb") as file:
            digest = sha256()
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != result["scene_sha256"]:
            path.unlink()
            raise ValueError("Downloaded scene cloud failed its integrity check")
        reference = f"{folder}/scene.json"
        atomic_json(
            self.root / reference,
            {**result, "scene": f"{folder}/scene.ply", "views": views},
        )
        return reference

    def preview(self, data, step, preview, samples):
        folder = self.action_folder(data) if data.get("home_initialized") else "setup"
        name = f"{folder}/moves/{data['revision']:05d}-{preview['id']}.json"
        atomic_json(
            self.root / name,
            {
                "label": step["label"],
                "preview": preview,
                "samples": samples,
                "local_shaft_reference_deg": data.get("local_shaft_reference_deg"),
                "local_shaft_sign": data.get("local_shaft_sign"),
                "relative_jog": "jog_total" in step or step.get("relative_jog", False),
                **({"reverts_move": step["reverts_move"]} if "reverts_move" in step else {}),
                "status": "previewed",
            },
        )
        return name

    def update_move(self, relative, **fields):
        if relative:
            path = self.root / relative
            record = json.loads(path.read_text(encoding="utf-8"))
            record.update(fields)
            atomic_json(path, record)

    def trajectory(self, data):
        folder = self.action_folder(data)
        moves = []
        time_s = 0.0
        for path in sorted((self.root / folder / "moves").glob("*.json")):
            move = json.loads(path.read_text(encoding="utf-8"))
            if move["status"] != "completed" or move["relative_jog"]:
                continue
            moves.append(
                {
                    "label": move["label"],
                    "preview": path.relative_to(self.root).as_posix(),
                    "samples": [
                        {
                            "t_s": round(time_s + point["time_s"], 6),
                            "xyz_m": [round(mm / 1000, 7) for mm in point["tcp_mm"]],
                        }
                        for point in move["samples"]
                    ],
                }
            )
            time_s += move["preview"]["duration_s"]
        reference = f"{folder}/trajectory.json"
        atomic_json(
            self.root / reference,
            {
                "frame": "robot_base",
                "units": "m",
                "kind": "planned_tcp",
                "time_basis": "movement_only",
                "segments": moves,
            },
        )
        return reference
