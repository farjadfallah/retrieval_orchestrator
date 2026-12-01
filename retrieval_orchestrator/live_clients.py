"""HTTP adapters for the standalone Kinect and Delta servers."""

from html.parser import HTMLParser
from pathlib import PurePosixPath
from urllib.parse import quote, urlsplit

import httpx


class ServiceFailure(RuntimeError):
    def __init__(self, service, status, message):
        super().__init__(f"{service}: {message}")
        self.status = status


class ServiceConnection(RuntimeError):
    """The server's outcome is unknown after a failed connection."""


class JsonService:
    def __init__(self, name, url, transport=None):
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(f"Set {name} to a service origin such as http://127.0.0.1:8000")
        self.name = name
        self.http = httpx.Client(
            base_url=url.rstrip("/"),
            timeout=30,
            trust_env=False,
            transport=transport,
        )

    def response(self, method, path, body=None, headers=None):
        try:
            return self.http.request(method, path, json=body, headers=headers)
        except httpx.RequestError as error:
            raise ServiceConnection(f"{self.name}: {error}") from error

    def result(self, response):
        if response.is_success:
            return response.json()
        try:
            payload = response.json()
            error = payload.get("error", payload.get("detail", response.reason_phrase))
            if isinstance(error, dict):
                error = error.get("message", error)
        except ValueError:
            error = response.reason_phrase
        raise ServiceFailure(self.name, response.status_code, str(error))

    def get(self, path):
        return self.result(self.response("GET", path))

    def post(self, path, body):
        return self.result(self.response("POST", path, body))

    def close(self):
        self.http.close()


class LabToken(HTMLParser):
    value = None

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "meta" and fields.get("name") == "lab-token":
            self.value = fields.get("content")


class KinectClient(JsonService):
    def __init__(self, url, transport=None):
        super().__init__("Kinect", url, transport)
        self.token = None

    def post(self, path, body):
        for _ in range(2):
            if self.token is None:
                page = self.response("GET", "/")
                if not page.is_success:
                    self.result(page)
                token = LabToken()
                token.feed(page.text)
                if not token.value:
                    raise ValueError(
                        "Kinect's running browser service did not provide its local token"
                    )
                self.token = token.value
            result = self.response("POST", path, body, {"X-Lab-Token": self.token})
            if result.status_code != 403:
                return self.result(result)
            self.token = None
        return self.result(result)

    def workspace(self, workspace_id):
        return self.get("/api/state?workspace=" + quote(workspace_id, safe=""))

    def registration(self, workspace_id):
        return self.get(f"/api/workspaces/{workspace_id}/retrieval-registration")

    def overlays(self, workspace_id, scene_id):
        return self.get(f"/api/workspaces/{workspace_id}/overlays/{scene_id}")["views"]

    def waitless_job(self, workspace_id, action, **payload):
        return self.post(f"/api/workspaces/{workspace_id}/jobs", {"action": action, **payload})

    def download(self, path, destination):
        if not path.startswith("/api/files/"):
            raise ValueError("Expected a Kinect file artifact")
        temp = destination.with_suffix(".partial")
        try:
            with self.http.stream("GET", path) as response:
                if not response.is_success:
                    response.read()
                    self.result(response)
                size = 0
                with temp.open("wb") as file:
                    for block in response.iter_bytes():
                        size += len(block)
                        if size > 256 * 1024 * 1024:
                            raise ValueError("Kinect artifact exceeds the download limit")
                        file.write(block)
            temp.replace(destination)
        except httpx.RequestError as error:
            raise ServiceConnection(f"Kinect: {error}") from error
        finally:
            temp.unlink(missing_ok=True)

    @staticmethod
    def artifact(relative):
        path = PurePosixPath(relative.replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Expected a relative Kinect artifact path")
        return "/api/files/" + quote(path.as_posix(), safe="/")

    @staticmethod
    def capture_image(capture):
        if capture.get("image", "").startswith("/api/files/"):
            return capture["image"]
        path = PurePosixPath(capture["frame"].replace("\\", "/"))
        return KinectClient.artifact(str(path.with_name("rgb.png")))


class DeltaClient(JsonService):
    def __init__(self, url, transport=None):
        super().__init__("Delta", url, transport)

    def capabilities(self):
        return self.get("/v1/capabilities")

    def state(self):
        return self.get("/v1/state")

    def prepare(self, motion):
        return self.post("/v1/motions/combined/prepare", motion)

    def sample(self, preview):
        return self.inspect(preview["move"], preview["start_delta_mm"], preview["start_hand_local"])

    def inspect(self, motion, start_mm, start_angles, samples=31):
        return self.post(
            "/v1/plans/preview",
            {
                "move": motion,
                "samples": samples,
                "start_position_mm": dict(zip("xyz", start_mm)),
                "start_orientation": start_angles,
                "compensation": True,
            },
        )

    def cancel(self, preview_id):
        return self.post(f"/v1/prepared-motions/{preview_id}/cancel", {})

    def command(self, command, request_id):
        if command in {"open", "close"}:
            return self.post(f"/v1/hand/{command}", {"request_id": request_id})
        return self.post(f"/v1/prepared-motions/{command}/verify", {"request_id": request_id})

    def operation(self, request_id):
        return self.get(f"/v1/requests/{request_id}")

    def stop(self):
        return self.post("/v1/stop", {})
