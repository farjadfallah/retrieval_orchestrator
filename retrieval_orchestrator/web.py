"""Local browser console for the supervised retrieval orchestrator."""

import argparse
import json
import math
import os
import re
import secrets
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from live_clients import DeltaClient, KinectClient, ServiceConnection, ServiceFailure
from live_episode import EpisodeRunner, vector
from replay import HERE

ASSETS = HERE / "static"


def validate_settings(settings):
    names = {"top", "front", "back", "left", "right"}
    durations = (
        "duration_s",
        "standoff_mm",
        "clearance_mm",
    )
    for key in durations:
        if (
            not isinstance(settings[key], (int, float))
            or not math.isfinite(settings[key])
            or settings[key] <= 0
        ):
            raise ValueError(f"{key} must be positive and finite")
    if not 0 < settings["direction_tolerance_deg"] < 90:
        raise ValueError("Direction tolerance must be between zero and 90 degrees")
    if (
        type(settings["capture_pairs"]) is not int
        or not 3 <= settings["capture_pairs"] <= 120
    ):
        raise ValueError("Capture pairs must be between 3 and 120")
    if set(settings["directions"]) != names:
        raise ValueError(
            "Supply robot-frame vectors for top, front, back, left, and right"
        )
    for item in settings["directions"].values():
        if not vector(item).any():
            raise ValueError("Direction vectors must be nonzero")
    for key in ("staging_mm", "tool_offset_m", "table_up"):
        vector(settings[key])
    if not vector(settings["table_up"]).any():
        raise ValueError("table_up must be a nonzero vector")
    for name, default, minimum, maximum in (
        ("rotation_s_per_90_deg", 5.0, 0.1, 5.0),
        ("tilt_move_multiplier", 2.0, 1.0, math.inf),
        ("placement_offset_mm", 150.0, 0.0, math.inf),
    ):
        value = settings.get(name, default)
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not minimum <= value <= maximum
        ):
            raise ValueError(f"Invalid {name}")
    for key in (
        "max_opening_m",
        "finger_length_m",
        "wrist_corridor_m",
        "finger_clearance_m",
        "palm_clearance_m",
    ):
        value = settings["hand_model"][key]
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be positive and finite")


def create_app(runner):
    token = secrets.token_urlsafe(32)

    @asynccontextmanager
    async def lifespan(app):
        yield
        runner.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"]
    )

    @app.middleware("http")
    async def local_actions(request, call_next):
        if request.method == "POST" and not secrets.compare_digest(
            request.headers.get("x-orchestrator-token", ""), token
        ):
            return JSONResponse(
                {"error": "Reload the local console before sending commands"}, 403
            )
        result = await call_next(request)
        result.headers["Cache-Control"] = "no-store"
        result.headers["X-Content-Type-Options"] = "nosniff"
        result.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self'; frame-ancestors 'none'; object-src 'none'"
        )
        return result

    @app.exception_handler(ValueError)
    @app.exception_handler(ServiceConnection)
    @app.exception_handler(ServiceFailure)
    async def error(request, exc):
        return JSONResponse({"error": str(exc)}, 400)

    @app.get("/")
    def index():
        return HTMLResponse(
            (ASSETS / "index.html")
            .read_text(encoding="utf-8")
            .replace("__TOKEN__", token)
        )

    @app.get("/static/{asset}")
    def static(asset: str):
        if asset not in {"console.css", "console.js"}:
            raise HTTPException(404)
        return FileResponse(ASSETS / asset)

    @app.get("/api/setup")
    def setup(workspace: str | None = None):
        entries = runner.catalog(workspace)
        return {
            "entries": [
                {key: item[key] for key in ("id", "name", "created_at")}
                for item in entries
            ],
            "directions": runner.settings["directions"],
        }

    @app.get("/api/episode")
    def current():
        return runner.snapshot()

    @app.post("/api/episode")
    def create(body: dict):
        return runner.create(
            body.get("workspace"),
            body.get("scene"),
            body.get("plan"),
            body.get("confirmed"),
        )

    @app.post("/api/episode/actions")
    def action(body: dict):
        return runner.dispatch(body)

    @app.get("/api/episode/{episode_id}/images/{name:path}")
    def image(episode_id: str, name: str):
        relative = Path(name)
        if (
            not re.fullmatch(r"[0-9a-f]{32}", episode_id)
            or not re.fullmatch(r"[A-Za-z0-9_./-]+\.png", name)
            or relative.is_absolute()
            or ".." in relative.parts
        ):
            raise HTTPException(404)
        folder = (runner.root / episode_id).resolve()
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder) or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type="image/png")

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--kinect-url", default="http://127.0.0.1:8765")
    parser.add_argument("--delta-url", default="http://127.0.0.1:8000")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--runs", type=Path, default=HERE / "runs" / "orchestrator")
    parser.add_argument("--conda", default=os.environ.get("CONDA_EXE", "conda"))
    parser.add_argument(
        "--allow-live",
        action="store_true",
        help="Allow individually approved motions on a live Delta",
    )
    args = parser.parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    # Keep the temporary local overrides outside the episode's settings identity.
    # Once calibrated on the lab PC, omit these keys and use the server profile.
    local_shaft_reference_deg = settings.pop("temporary_local_shaft_reference_deg", None)
    local_shaft_sign = settings.pop("temporary_local_shaft_sign", None)
    if local_shaft_reference_deg is not None and (
        type(local_shaft_reference_deg) not in (int, float)
        or not 0 <= local_shaft_reference_deg <= 180
    ):
        parser.error("temporary_local_shaft_reference_deg must be between 0 and 180")
    if local_shaft_sign is not None and (type(local_shaft_sign) is not int or local_shaft_sign not in (-1, 1)):
        parser.error("temporary_local_shaft_sign must be -1 or 1")
    validate_settings(settings)
    runs = args.runs.resolve()
    runs.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(runs / ".server-lock.sqlite3", timeout=0)) as lease:
        try:
            lease.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            parser.error(f"Cannot acquire the run folder lock: {error}")
        runner = EpisodeRunner(
            runs,
            KinectClient(args.kinect_url),
            DeltaClient(args.delta_url),
            settings,
            args.conda,
            args.allow_live,
            local_shaft_reference_deg=local_shaft_reference_deg,
            local_shaft_sign=local_shaft_sign,
        )
        previous = runner.snapshot()
        if (
            previous
            and previous["stage"] not in {"complete", "abandoned"}
            and not previous.get("archive_version")
        ):
            runner.close()
            parser.error(
                "Finish the existing episode with the previous version or specify a new --runs directory"
            )
        uvicorn.run(create_app(runner), host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
