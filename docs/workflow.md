# Coordinator profiles, recovery, and replay

## Profiles and home

Copy `retrieval_orchestrator/orchestrator.example.json` to an ignored `*.local.json` and adjust it for the workcell. `staging_mm` is the home TCP in the Delta controller's frame. `directions` maps planner view names to robot-frame vectors. The example uses front +X, back −X, right +Y, left −Y, and top +Z. Check them against the labelled images and the registered workcell. Hand dimensions and the tool offset are in meters. Distances such as standoff and release height are in millimeters.

The reported physical hand home is tilt **18°**, shaft **40°**, and upper mount **146°**, aligned with the workcell Y axis. The current coordinator's episode-home routine uses the controller's calibrated `tilt_zero_deg`, shaft **90°**, and upper mount **180°**. Its hard-coded `top_180` grasp profile is **17°**, **40°**, **146°**, in tilt, shaft, upper order. Review the displayed motion and the controller profile before relying on any named pose.

`retrieval_orchestrator/orchestrator.lab.example.json` records the local SRC workcell settings, including the temporary shaft reference **40°** and sign **−1**. The override applies to newly planned grasps and their previews. Once the server's fitted profile reports those values in `/v1/capabilities`, remove the two `temporary_local_shaft_*` keys and start a new episode with the new controller session. The included Delta checkout already supports `limits.max_hand_tilt_deg`; its default command limit is 90°, with opt-in up to 110° after checking the installed range.

## Review and recovery

The grasp worker screens local finger, palm, and approach clearance using the measured scene. The controller checks the requested TCP path and configured kinematic limits. The operator reviews Delta-link clearance, carried-object clearance, placement, and scene stability. Live mode requires an active real Kinect registration, the controller's verified calibration, ready devices, and individual command approval.

When a move fails, restore device readiness in the separate Delta panel and inspect the physical pose and grasp. Use **Preview motion retry** to plan from the current pose or **Skip verified motion** after confirming the endpoint. **Preview revert of last move** prepares a return to the saved TCP and wrist while that motion history is available. If a finger command fails, use **Recover or retry fingers** and check the physical wrist and finger state before advancing. Reconnects or re-referencing can change controller session state. Inspect the workcell and restart setup when the Kinect registration or robot origin changes.

## Archive and grasp worker

`episode.json` is the portable index with paths relative to the episode folder. The archive has the original planner output and `events.jsonl`, robot-frame colored PLY and camera PNGs under `initial/` and `observations/`, and reviewed masks, paired clouds, grasps, placement picks, previews, and results under `actions/`. `trajectory.json` records sampled planned TCP XYZ in meters. Live wrist angles are command history.

The core grasp worker runs headlessly in `grasp_gen` with numerical and geometry dependencies from `environment.yml`. It reuses the saved target mask and cloud, so it needs no segmentation weights. To inspect the generator's separate CLI:

```bash
conda run -n grasp_gen python grasp_gen/main.py --help
conda run -n grasp_gen python grasp_gen/check_clutter_collisions.py --help
```

Standalone generator modes that run DINO or SAM need their optional PyTorch/model packages and weights. The corresponding provider modules in `grasp_gen/Files/` describe those dependencies.

## Offline replay and integration tests

The existing replay and smoke scripts use local source trees. For these commands, make the following local links from this repository root if you placed the three checkouts next to one another. The browser console uses service URLs and only requires the generator bundled here.

```bash
ln -s ../kinect_calibration kinect_calibration
mkdir -p delta_gripper_joint_controller
ln -s ../../delta_gripper_joint_controller delta_gripper_joint_controller/new_farjad_pipeline_local_lab_pc
```

If the checkouts live elsewhere, point the links at their actual paths. The smoke test needs the Kinect `pointcloudgen` environment, Delta `delta_server` environment, and bundled `grasp_gen` environment. It starts real local HTTP services with simulated hardware and synthetic inputs, and exercises the real grasp worker.

```bash
conda run --no-capture-output -n delta_server python -B retrieval_orchestrator/tests/smoke_http.py
```

For offline replay, copy `retrieval_orchestrator/replay.example.json` to a local profile. Point it at a Kinect archive you recorded, set the saved scene and robot registration IDs, and select the target object and approach directions. The workers read the saved archive, generate grasps and prepare simulator previews.

```bash
conda run --no-capture-output -n delta_server python retrieval_orchestrator/replay.py replay \
  --config retrieval_orchestrator/replay.local.json --output runs/replay
```

For the optional `replay.py check-plan` command, provide the separate planner checkout at `agentic_farmework/` and its `pybullet` environment. Live plan upload accepts a planner result file directly.
