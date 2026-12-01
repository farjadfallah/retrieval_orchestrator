"""Standalone Kinect server fixture used only by the loopback smoke test."""

import sys
from pathlib import Path

import numpy as np
from kinect_pipeline.simulation import SimulatedAcquisition
from kinect_pipeline.webapp import create_app
from test_lab import demo_pixels
from waitress import serve


class BoxMasks:
    def segment(self, rgb, prompt, purpose, progress, *, sam_variant, boxes):
        masks = []
        for box in boxes:
            x0, y0, x1, y1 = box["box"]
            mask = np.zeros(rgb.shape[:2], dtype=bool)
            mask[y0:y1, x0:x1] = True
            masks.append(mask)
        return np.asarray(masks), {"sam_model": "box fixture", "sam_variant": sam_variant}


class OneBusyCapture(SimulatedAcquisition):
    busy_next = False

    def capture(self, *args, **kwargs):
        if self.busy_next:
            self.busy_next = False
            raise ValueError("Fixture Kinect busy. Retry capture.")
        return super().capture(*args, **kwargs)


def main():
    root, port = Path(sys.argv[1]), int(sys.argv[2])
    acquisition = OneBusyCapture()
    app = create_app(root, acquisition)
    lab = app.extensions["lab"]
    overlays = app.extensions["processing"].overlay_masks
    overlays.segmenter = BoxMasks()
    workspace = lab.create_workspace("Fixture workspace", 2)
    wid = workspace["id"]
    round_data = lab.begin_round(wid, "setup", axes_confirmed=True)
    cameras = ["1", "2"]
    for camera_id in cameras:
        acquisition.connect(camera_id)
        capture = lab.capture(
            wid, camera_id, "grid", round_id=round_data["id"], stationary_confirmed=True, pairs=3
        )
        obs = lab.observe_grid(
            wid, round_data["id"], capture["id"], demo_pixels(acquisition, workspace, camera_id)
        )
        lab.activate_calibration(wid, lab.fit_camera(wid, obs["id"])["id"])
    acquisition.connect("1")
    capture = lab.capture(wid, "1", "anchor", pairs=3)
    anchor = lab.anchor(wid, capture["id"], demo_pixels(acquisition, workspace, "1")[0])
    robot_point = np.asarray(anchor["shared_point_m"]) + [-0.04, -0.04, -0.54]
    lab.register_robot(wid, anchor["id"], robot_point, axes_confirmed=True, tcp_confirmed=True)
    acquisition.all_connected = True
    scene = lab.begin_scene(wid, "Initial fixture", cameras)
    for camera_id in cameras:
        lab.capture(
            wid, camera_id, "scene", scene_id=scene["id"], stationary_confirmed=True, pairs=3
        )
    scene = lab.finish_scene(wid, scene["id"])
    for camera_id in cameras:
        rgb, reference = overlays.reference(scene, camera_id)
        for oid, box in [(1, [187, 132, 240, 184]), (2, [255, 170, 323, 228])]:
            x0, y0, x1, y1 = box
            mask = np.zeros(rgb.shape[:2], dtype=bool)
            mask[y0:y1, x0:x1] = True
            overlays.publish_update(
                scene,
                dict(reference, boxes=[box], sam_model="fixture", sam_variant="b"),
                mask,
                oid,
                {"fixture": True},
            )
    acquisition.busy_next = True
    serve(app, host="127.0.0.1", port=port, threads=4)


if __name__ == "__main__":
    main()
