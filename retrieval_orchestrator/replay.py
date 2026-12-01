"""Replay a Kinect archive across isolated Conda environments."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def worker(conda, environment, script, *arguments, output, import_path, timeout=None):
    print(f"Running {Path(script).stem} in {environment}", flush=True)
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(WORKSPACE / import_path),
        MPLBACKEND="Agg",
        MPLCONFIGDIR=str(output / ".matplotlib"),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    command = [
        conda,
        "run",
        "--no-capture-output",
        "-n",
        environment,
        "python",
        "-B",
        "-u",
        str(HERE / script),
        *map(str, arguments),
    ]
    with (output / f"{Path(script).stem}.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command,
            cwd=WORKSPACE,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=timeout,
        )
    if result.returncode:
        raise RuntimeError(f"{environment} stage failed. See {log.name}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conda", default=os.environ.get("CONDA_EXE", "conda"))
    subcommands = parser.add_subparsers(dest="command", required=True)
    replay = subcommands.add_parser("replay", help="Build top and side controller previews")
    replay.add_argument("--config", type=Path, required=True)
    plan = subcommands.add_parser("check-plan", help="Import a saved agentic final answer")
    plan.add_argument("plan", type=Path)
    for subcommand in (replay, plan):
        subcommand.add_argument("--output", type=Path, required=True, help="A new output directory")
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=False)
        if args.command == "check-plan":
            worker(
                args.conda,
                "pybullet",
                "plan_stage.py",
                args.plan.resolve(),
                output,
                output=output,
                import_path="agentic_farmework",
            )
            print(output / "plan.json")
            return 0

        config = args.config.resolve()
        worker(
            args.conda,
            "pointcloudgen",
            "kinect_stage.py",
            config,
            output,
            output=output,
            import_path="kinect_calibration/modular_code",
        )
        worker(
            args.conda,
            "grasp_gen",
            "grasp_stage.py",
            config,
            output,
            output=output,
            import_path="grasp_gen",
        )
        worker(
            args.conda,
            "delta_server",
            "delta_stage.py",
            config,
            output,
            output=output,
            import_path=("delta_gripper_joint_controller/new_farjad_pipeline_local_lab_pc/src"),
        )
        report_path = output / "previews.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for name, result in report["directions"].items():
            print(f"{name}: {result['status']}")
        print(report_path)
        return (
            0
            if all(result["status"] == "prepared" for result in report["directions"].values())
            else 2
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
