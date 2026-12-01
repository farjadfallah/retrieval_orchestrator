# SRC retrieval coordinator and grasp generator

The coordinator turns a successful planner result into one supervised retrieval episode. It uses Kinect for robot-frame observations and object masks, launches the bundled geometric grasp generator on the reviewed target cloud, and sends approved motions to the Delta server. The Kinect and Delta services are separate deployments. The grasp generator stays in `grasp_gen/` with its existing entry points so it can move to a lab-maintained repository later.

## Run the console

1. Start the Kinect browser service, create a workspace, calibrate the cameras and robot frame, then save an initial raw scene. In **Overlays**, assign **front**, **back**, **left**, and **right** to the labelled views and save the object ID masks. Export the labelled images to the planner's episode folder using **Save As**, or download them as a ZIP with **Save**.
2. Run the separate SRC planner on those views and keep the successful `final_answer.json`. For a dry run, use Kinect demo data and the Delta simulator.
3. Start the Delta service and use its panel to connect and enable the Delta, then connect and reference the hand. For live use, start Guardian on the lab PC before the Delta API. Leave both services running.
4. On the machine running Kinect, install the `delta_server` environment from the Delta repository. It supplies both the web dependencies and the Delta geometry and request models imported by the coordinator. Create the separate `grasp_gen` environment from this repository's root, then start the console.

```bash
conda env create -f environment.yml
conda run --no-capture-output -n delta_server python retrieval_orchestrator/web.py \
  --config retrieval_orchestrator/orchestrator.example.json \
  --kinect-url http://127.0.0.1:8765 --delta-url http://127.0.0.1:8000
```

Open `http://127.0.0.1:8090/`. Set `--delta-url` to the lab PC API origin when using a remote server. For live use, copy the example to a local profile, check the installed hand dimensions, staging TCP, directions, clearance, and timings, then launch with `--allow-live`. The current lab example records the temporary shaft override used in this workcell. [Profiles and launch details](docs/workflow.md)

## Run an episode

- Choose the workspace and saved scene, upload the plan, and confirm the plan matches the labelled images. The plan moves blockers in order and ends by grasping target ID 1.
- For each item, capture a fresh view from each camera and review the refreshed ID masks. Approve the robot-frame target cloud to start the grasp worker. Review candidates, requested direction, clearance and wrist angles before choosing one.
- Review each prepared approach segment and approve finger closure separately. After confirming the grip, review retreat and the move to staging. For a blocker, take a fresh placement image, click an empty measured surface, set the release height, and review travel and release. Compare the verification capture before advancing. The final target is held at staging after verification.
- If a Kinect job fails, retry after inspecting the service or use the verified matching capture from Kinect. After an uncertain robot reply, inspect the original request in the Delta panel. Resume with a fresh preview after restoring readiness. Use the coordinator as the source of robot commands during an active episode.

The console stores generated archives under `retrieval_orchestrator/runs/orchestrator/` by default. Use `--runs` to select a different directory. Each episode includes plan provenance, observations, grasp candidates, and reviewed motions. [Archive, recovery and replay](docs/workflow.md) · [Interfaces and payloads](docs/api.md)
