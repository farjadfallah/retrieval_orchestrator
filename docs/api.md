# Coordinator and grasp interfaces

The console listens on `http://127.0.0.1:8090/` by default. Read the current token from the `orchestrator-token` meta tag on `GET /` and send it as `X-Orchestrator-Token` with each JSON POST. The browser UI remains the operator interface for approvals.

| Request | Purpose |
| --- | --- |
| `GET /api/setup` | List Kinect workspaces. Supply `?workspace=WORKSPACE_ID` for that workspace's scenes. |
| `POST /api/episode` | Create an episode using `workspace`, `scene`, the parsed planner `plan` object, and `confirmed: true` after matching the labelled scene. |
| `GET /api/episode` | Read the current state, stage, revision, review data, and progress. |
| `POST /api/episode/actions` | Send the episode `id`, current `revision`, stage-specific `command`, and its fields. Reload after a stale revision error. |
| `GET /api/episode/{id}/images/{relative_png}` | Retrieve an episode PNG by its relative path. |

A minimal action-plan shape is shown below. Upload the real planner result for an episode. `pick_and_place` applies to a blocker, and the final `grasp` must select ID 1. Directions are `top`, `front`, `back`, `left`, and `right`.

```json
{
  "status": "success",
  "final_plan": ["pick_and_place(2, front)", "grasp(1, top)"]
}
```

The [console JavaScript](../retrieval_orchestrator/static/console.js) shows the action fields alongside their review controls. The coordinator's [service clients](../retrieval_orchestrator/live_clients.py) use Kinect's local action token and poll jobs by ID. They use Delta's prepared-motion and request lookup endpoints to submit and track reviewed movements. The standalone APIs remain the integration points for other workcells.

## Grasp worker

`grasp_stage.py` receives a JSON profile and an existing working directory. Inputs are `capture.json`, `scene.npz`, and `target.npz` from Kinect or the offline replay stage. The manifest binds both arrays to hashes, a scene, robot registration, and object ID. The arrays contain metric robot-frame XYZ and RGB. The target carries row indices into the scene. The output `grasps.json` records candidate points, approach and closing directions, widths, clearance checks, and per-view diagnostics.

The worker launches via the `grasp_gen` Conda environment. It imports the bundled generator from `grasp_gen/`, using its point-based grasp rules and local clutter screen. See the [worker](../retrieval_orchestrator/grasp_stage.py) for the numerical schema and the [replay launcher](../retrieval_orchestrator/replay.py) for the subprocess contract.
