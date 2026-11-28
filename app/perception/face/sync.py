"""Keep the local face gallery in sync with the face profiles registered in the SYNA app.

Every ``interval_seconds``:
  GET  /api/v1/homes/{homeId}/face-profiles
  - profile removed in the app          -> forget it locally
  - PENDING_TRAINING / TRAINING          -> PUT .../training {TRAINING}, GET .../sample (video),
                                            learn it, PUT .../training {TRAINED | FAILED}
  - TRAINED but missing locally          -> learn again silently (new machine, deleted cache)
  - FAILED                               -> wait until the user records a new video
"""

from __future__ import annotations

import logging
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import requests

from ...command.auth_client import AuthClient
from .gallery import FaceGallery
from .trainer import TrainingConfig, TrainingOutcome, train_from_video

log = logging.getLogger("perception.face.sync")


class FaceBackendError(RuntimeError):
    pass


class FaceBackendClient:
    """Small JSON / download client for the biometric endpoints of backend_hesta."""

    def __init__(self, base_url: str, auth: AuthClient, session: requests.Session | None = None,
                 timeout: float = 15.0):
        self._base = base_url.rstrip("/")
        self._auth = auth
        self._http = session or requests.Session()
        self._timeout = timeout

    def _headers(self) -> dict[str, str]:
        token = self._auth.get_access_token()
        return {"Authorization": f"Bearer {token}"} if token else {}

    def _send(self, method: str, path: str, *, json: Any = None, stream: bool = False,
              timeout: float | None = None, _retry: bool = True) -> requests.Response:
        url = f"{self._base}{path}"
        try:
            resp = self._http.request(method, url, json=json, headers=self._headers(), stream=stream,
                                      timeout=timeout or self._timeout)
        except requests.RequestException as exc:
            raise FaceBackendError(f"Cannot reach backend {url}: {exc}") from exc
        if resp.status_code == 401 and _retry:
            self._auth.invalidate()
            return self._send(method, path, json=json, stream=stream, timeout=timeout, _retry=False)
        if resp.status_code >= 400:
            detail = ""
            try:
                detail = resp.json().get("message", "")
            except ValueError:
                pass
            raise FaceBackendError(f"{method} {path} -> HTTP {resp.status_code} {detail}".strip())
        return resp

    @staticmethod
    def _unwrap(resp: requests.Response) -> Any:
        payload = resp.json()
        if isinstance(payload, dict) and ("result" in payload or "data" in payload):
            return payload.get("result", payload.get("data"))
        return payload

    def get_json(self, path: str) -> Any:
        return self._unwrap(self._send("GET", path))

    def put_json(self, path: str, body: dict[str, Any]) -> Any:
        return self._unwrap(self._send("PUT", path, json=body))

    def post_json(self, path: str, body: dict[str, Any]) -> Any:
        return self._unwrap(self._send("POST", path, json=body))

    def download(self, path: str, dest: Path) -> Path:
        resp = self._send("GET", path, stream=True, timeout=120)
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
        return dest


@dataclass(frozen=True)
class ProfileInfo:
    """What the camera HUD needs to know about a registered person."""
    profile_id: str
    name: str
    status: str
    unlock_enabled: bool
    door_name: str | None


class FaceProfileSync:
    def __init__(
        self,
        client: FaceBackendClient,
        home_id: str,
        gallery: FaceGallery,
        engine_factory: Callable[[], Any],
        training_config: TrainingConfig,
        interval_seconds: float = 10.0,
        trainer: Callable[..., TrainingOutcome] = train_from_video,
    ):
        self._client = client
        self._home_id = home_id
        self._gallery = gallery
        self._engine_factory = engine_factory
        self._engine = None  # created lazily in the sync thread (OpenCV nets are per thread)
        self._cfg = training_config
        self._interval = interval_seconds
        self._trainer = trainer
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._profiles: dict[str, ProfileInfo] = {}
        self._lock = threading.Lock()
        self.last_error: str | None = None

    @property
    def profiles(self) -> dict[str, ProfileInfo]:
        with self._lock:
            return dict(self._profiles)

    def _path(self, suffix: str = "") -> str:
        return f"/api/v1/homes/{self._home_id}/face-profiles{suffix}"

    def sync_once(self) -> bool:
        try:
            profiles = self._client.get_json(self._path()) or []
        except FaceBackendError as exc:
            self.last_error = str(exc)
            log.warning("Face profile sync failed: %s", exc)
            return False
        self.last_error = None

        remote_ids = set()
        infos = {}
        for p in profiles:
            pid = str(p.get("id"))
            remote_ids.add(pid)
            infos[pid] = ProfileInfo(pid, p.get("displayName") or "?", p.get("status") or "",
                                     bool(p.get("unlockEnabled")), p.get("doorName"))
            self._gallery.rename(pid, infos[pid].name)
        with self._lock:
            self._profiles = infos
        for pid in self._gallery.profile_ids():
            if pid not in remote_ids:
                log.info("Face profile %s was removed in the app: forgetting it", pid)
                self._gallery.remove(pid)

        for p in profiles:
            if self._stop.is_set():
                break
            if self._needs_training(p):
                self._train(p)
        self._gallery.flush()  # persist self-learned samples
        return True

    def _needs_training(self, p: dict[str, Any]) -> bool:
        if not p.get("hasSample"):
            return False
        status = p.get("status")
        version = int(p.get("sampleVersion") or 0)
        local = self._gallery.version_of(str(p.get("id")))
        if status in ("PENDING_TRAINING", "TRAINING"):
            # TRAINING seen at the start of a sync = a previous run died mid-way (or its report was lost)
            return True
        if status == "TRAINED":
            return local != int(p.get("trainedVersion") or version)
        return False

    def _report(self, pid: str, version: int, status: str, outcome: TrainingOutcome | None = None,
                message: str | None = None) -> None:
        body: dict[str, Any] = {"sampleVersion": version, "status": status,
                                "message": (message or (outcome.message if outcome else None))}
        if outcome is not None and outcome.samples_used:
            body["samplesUsed"] = outcome.samples_used
            body["qualityScore"] = round(outcome.quality, 4)
        try:
            self._client.put_json(self._path(f"/{pid}/training"), body)
        except FaceBackendError as exc:
            log.warning("Cannot report training of %s: %s", pid, exc)

    def _train(self, p: dict[str, Any]) -> None:
        pid = str(p.get("id"))
        name = p.get("displayName") or "?"
        version = int(p.get("sampleVersion") or 1)
        silent = p.get("status") == "TRAINED"
        log.info("Learning the face of %s (profile %s, video v%d)", name, pid, version)
        if not silent:
            self._report(pid, version, "TRAINING", message="AI đang học khuôn mặt...")
        if self._engine is None:
            self._engine = self._engine_factory()
        with tempfile.TemporaryDirectory(prefix="syna-face-") as tmp:
            video = Path(tmp) / f"{pid}_v{version}.mp4"
            try:
                self._client.download(self._path(f"/{pid}/sample"), video)
            except FaceBackendError as exc:
                log.warning("Cannot download face video of %s: %s", name, exc)
                if not silent:
                    self._report(pid, version, "FAILED", message="Không tải được video khuôn mặt từ máy chủ.")
                return
            try:
                outcome = self._trainer(self._engine, video, self._cfg)
            except Exception as exc:  # never kill the sync thread
                log.exception("Face training crashed for %s", name)
                outcome = TrainingOutcome(False, f"Lỗi khi học khuôn mặt: {exc}")
        if outcome.ok and outcome.embeddings is not None:
            self._gallery.set_identity(pid, name, version, outcome.embeddings, quality=outcome.quality)
            self._report(pid, version, "TRAINED", outcome)
            log.info("Learned %s: %s", name, outcome.message)
        else:
            self._report(pid, version, "FAILED", outcome)
            log.info("Could not learn %s: %s", name, outcome.message)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="face-profile-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._gallery.flush()

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.sync_once()
            except Exception:
                log.exception("Unexpected error in face profile sync")
