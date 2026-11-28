"""Face AI: gallery (identify / calibrate / self-learning / persistence), sample selection,
recognition tracker and backend profile sync. Synthetic embeddings: no camera or model needed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.perception.face.engine import FaceObservation, estimate_pose, normalize
from app.perception.face.gallery import FaceGallery, FaceMatch
from app.perception.face.recognizer import RecognitionTracker, TrackerConfig
from app.perception.face.sync import FaceProfileSync
from app.perception.face.trainer import TrainingConfig, TrainingOutcome, evaluate, select_samples

DIM = 128
rng = np.random.default_rng(42)


def person(seed: int) -> np.ndarray:
    return normalize(np.random.default_rng(seed).normal(size=DIM))


def looks_of(center: np.ndarray, n: int, noise: float = 0.35) -> np.ndarray:
    """n embeddings of the same person (cosine to the center ~0.85-0.95)."""
    return np.vstack([normalize(center + rng.normal(scale=noise / np.sqrt(DIM), size=DIM) * np.sqrt(DIM) * 0.1)
                      for _ in range(n)])


def obs(embedding: np.ndarray, yaw: float = 0.0, pitch: float = 0.0, sharpness: float = 100.0) -> FaceObservation:
    return FaceObservation(face=None, embedding=normalize(embedding), sharpness=sharpness, yaw=yaw, pitch=pitch)


# ---------------------------------------------------------------- engine helpers

def test_pose_estimate_from_landmarks():
    frontal = np.array([[40, 50], [80, 50], [60, 72], [45, 90], [75, 90]], dtype=np.float32)
    yaw, pitch = estimate_pose(frontal)
    assert abs(yaw) < 5 and abs(pitch) < 10
    turned = frontal.copy()
    turned[2, 0] = 78  # nose tip moved towards one eye
    assert abs(estimate_pose(turned)[0]) > 30


# ---------------------------------------------------------------- gallery

def test_identify_known_people_and_reject_strangers():
    toan, lan, stranger = person(1), person(2), person(3)
    gallery = FaceGallery(None)
    gallery.set_identity("p-toan", "Toàn", 1, looks_of(toan, 12))
    gallery.set_identity("p-lan", "Lan", 1, looks_of(lan, 12))

    match = gallery.identify(looks_of(toan, 1)[0])
    assert match.profile_id == "p-toan" and match.name == "Toàn"
    assert match.score > match.threshold and match.margin > gallery.min_margin
    assert gallery.identify(looks_of(lan, 1)[0]).profile_id == "p-lan"
    assert gallery.identify(stranger).profile_id is None


def test_lookalikes_get_stricter_personal_thresholds():
    a = person(10)
    twin = normalize(a + 0.25 * person(11))  # very similar person
    gallery = FaceGallery(None, match_threshold=0.40)
    gallery.set_identity("a", "A", 1, looks_of(a, 10))
    alone_threshold = gallery.get("a").threshold
    gallery.set_identity("twin", "Twin", 1, looks_of(twin, 10))
    assert gallery.get("a").threshold > alone_threshold
    assert gallery.get("a").threshold <= gallery.max_threshold


def test_self_learning_adds_only_confident_and_new_looks():
    center = person(20)
    gallery = FaceGallery(None, learn_novelty=0.97, learn_interval_seconds=0)
    gallery.set_identity("p", "P", 1, looks_of(center, 10, noise=0.1))
    identity = gallery.get("p")

    new_look = normalize(center + 0.35 * person(21))  # e.g. glasses / different light
    strong = FaceMatch("p", "P", score=identity.threshold + 0.3, second_score=0.0, threshold=identity.threshold)
    weak = FaceMatch("p", "P", score=identity.threshold + 0.01, second_score=0.0, threshold=identity.threshold)

    assert gallery.learn("p", new_look, weak) is False  # not confident enough
    assert gallery.learn("p", new_look, strong) is True
    assert len(gallery.get("p").adaptive) == 1
    assert gallery.learn("p", new_look, strong, now=1e12) is False  # same look again: nothing new


def test_adaptive_memory_is_capped_and_reset_by_a_new_video():
    center = person(30)
    gallery = FaceGallery(None, learn_novelty=0.999, learn_interval_seconds=0, max_adaptive_samples=3)
    gallery.set_identity("p", "P", 1, looks_of(center, 4, noise=0.05))
    t = 0.0
    for i in range(6):
        t += 100
        look = normalize(center + 0.3 * person(100 + i))
        gallery.learn("p", look, FaceMatch("p", "P", 0.99, 0.0, 0.4), now=t)
    assert len(gallery.get("p").adaptive) == 3
    gallery.set_identity("p", "P", 2, looks_of(center, 4))
    assert len(gallery.get("p").adaptive) == 0


def test_gallery_persists_embeddings_only(tmp_path: Path):
    gallery = FaceGallery(tmp_path)
    gallery.set_identity("p-1", "Toàn", 3, looks_of(person(40), 6), quality=0.9)
    assert (tmp_path / "p-1.npz").exists()

    reloaded = FaceGallery(tmp_path)
    assert reloaded.load() == 1
    identity = reloaded.get("p-1")
    assert identity.name == "Toàn" and identity.version == 3 and identity.embeddings.shape == (6, DIM)
    reloaded.remove("p-1")
    assert not (tmp_path / "p-1.npz").exists()


# ---------------------------------------------------------------- training selection

def test_selection_drops_another_person_and_keeps_pose_diversity():
    me, other = person(50), person(51)
    observations = [obs(e, yaw=yaw) for e, yaw in zip(looks_of(me, 30), np.linspace(-35, 35, 30))]
    observations += [obs(e) for e in looks_of(other, 3)]  # someone walked behind
    cfg = TrainingConfig(max_samples=20)

    selected, quality = select_samples(observations, cfg)

    assert len(selected) == 20
    centroid = normalize(np.mean([o.embedding for o in selected], axis=0))
    assert all(float(o.embedding @ centroid) > 0.5 for o in selected)
    yaws = [o.yaw for o in selected]
    assert max(yaws) - min(yaws) > 50
    assert 0.5 < quality <= 1.0


def test_evaluation_requires_samples_and_head_turn():
    cfg = TrainingConfig(min_samples=8, min_yaw_range=25)
    frontal_only = [obs(e, yaw=0.0) for e in looks_of(person(60), 12)]
    outcome = evaluate(frontal_only, 0.9, cfg, frames_read=40, faces_found=12, rejected={})
    assert not outcome.ok and "quay" in outcome.message

    too_few = [obs(e, yaw=y) for e, y in zip(looks_of(person(61), 4), (-30, -10, 10, 30))]
    assert not evaluate(too_few, 0.9, cfg, 40, 4, {}).ok

    turned = [obs(e, yaw=y) for e, y in zip(looks_of(person(62), 12), np.linspace(-30, 30, 12))]
    good = evaluate(turned, 0.9, cfg, 40, 12, {})
    assert good.ok and good.embeddings.shape == (12, DIM)

    no_face = evaluate([], 0.0, cfg, 40, 0, {"too_small": 40})
    assert not no_face.ok and "nhỏ" in no_face.message


# ---------------------------------------------------------------- tracker

def _match(pid, score=0.8, thr=0.45):
    return FaceMatch(pid, pid, score, 0.0, thr)


def test_tracker_needs_stable_frames_then_cooldown():
    tracker = RecognitionTracker(TrackerConfig(stable_frames=3, unlock_cooldown_seconds=10, unlock_threshold=0.5))
    assert tracker.update([(_match("p"), 120)], now=0).recognized == []
    assert tracker.update([(_match("p"), 120)], now=0.1).recognized == []
    assert tracker.update([(_match("p"), 120)], now=0.2).recognized == [("p", 0.8)]
    # still standing there: no second unlock
    for t in range(3, 8):
        assert tracker.update([(_match("p"), 120)], now=t / 10).recognized == []
    # leaves, comes back after the cooldown
    tracker.update([], now=5)
    events = [tracker.update([(_match("p"), 120)], now=20 + i).recognized for i in range(3)]
    assert events[-1] == [("p", 0.8)]


def test_tracker_ignores_weak_matches_small_faces_and_interruptions():
    tracker = RecognitionTracker(TrackerConfig(stable_frames=2, unlock_threshold=0.6, min_face_size=60))
    assert tracker.update([(_match("p", score=0.55), 120)], now=0).recognized == []
    assert tracker.update([(_match("p", score=0.55), 120)], now=1).recognized == []  # below unlock threshold
    assert tracker.update([(_match("p"), 30)], now=2).recognized == []  # face too small (far away)
    tracker.update([(_match("p"), 120)], now=3)
    tracker.update([], now=4)  # streak broken
    assert tracker.update([(_match("p"), 120)], now=5).recognized == []


def test_tracker_reports_a_lingering_stranger_once():
    tracker = RecognitionTracker(TrackerConfig(unknown_report_frames=3, unknown_cooldown_seconds=60))
    stranger = FaceMatch(None, None, 0.2, 0.0, 0.4)
    reports = [tracker.update([(stranger, 120)], now=i).unknown for i in range(10)]
    assert [r for r in reports if r is not None] == [0.2]


# ---------------------------------------------------------------- backend sync

class FakeClient:
    def __init__(self, profiles):
        self.profiles = profiles
        self.reports: list[tuple[str, dict]] = []
        self.downloads: list[str] = []

    def get_json(self, path):
        return self.profiles

    def put_json(self, path, body):
        self.reports.append((path, body))
        return {}

    def download(self, path, dest):
        self.downloads.append(path)
        Path(dest).write_bytes(b"video")
        return dest


def _profile(pid, status, version=1, trained=0, name="Toàn"):
    return {"id": pid, "displayName": name, "status": status, "hasSample": True, "unlockEnabled": True,
            "sampleVersion": version, "trainedVersion": trained, "doorName": "Cửa chính"}


def test_sync_trains_pending_profiles_and_reports_back():
    embeddings = looks_of(person(70), 10)
    client = FakeClient([_profile("p1", "PENDING_TRAINING", version=2)])
    gallery = FaceGallery(None)
    sync = FaceProfileSync(client, "home-1", gallery, engine_factory=lambda: object(),
                           training_config=TrainingConfig(),
                           trainer=lambda engine, video, cfg: TrainingOutcome(True, "ok", embeddings, 10, 0.9))

    assert sync.sync_once()

    assert gallery.version_of("p1") == 2
    statuses = [body["status"] for _, body in client.reports]
    assert statuses == ["TRAINING", "TRAINED"]
    assert client.reports[-1][0] == "/api/v1/homes/home-1/face-profiles/p1/training"
    assert client.reports[-1][1]["sampleVersion"] == 2 and client.reports[-1][1]["samplesUsed"] == 10
    # nothing left to do on the next round
    client.profiles = [_profile("p1", "TRAINED", version=2, trained=2)]
    client.reports.clear()
    sync.sync_once()
    assert client.reports == [] and len(client.downloads) == 1


def test_sync_reports_failures_and_forgets_deleted_profiles():
    gallery = FaceGallery(None)
    gallery.set_identity("gone", "Old", 1, looks_of(person(80), 5))
    client = FakeClient([_profile("p2", "PENDING_TRAINING")])
    sync = FaceProfileSync(client, "h", gallery, engine_factory=lambda: object(),
                           training_config=TrainingConfig(),
                           trainer=lambda *a: TrainingOutcome(False, "Chưa quay đủ góc"))

    sync.sync_once()

    assert gallery.profile_ids() == []
    assert client.reports[-1][1] == {"sampleVersion": 1, "status": "FAILED", "message": "Chưa quay đủ góc"}
    # FAILED profiles wait for a new video instead of being retrained in a loop
    client.profiles = [_profile("p2", "FAILED")]
    client.reports.clear()
    sync.sync_once()
    assert client.reports == []


@pytest.mark.parametrize("status,local,expected", [
    ("PENDING_TRAINING", None, True),
    ("TRAINING", None, True),
    ("TRAINED", None, True),  # trained on another machine: learn locally (silently)
    ("TRAINED", 1, False),
    ("FAILED", None, False),
])
def test_needs_training(status, local, expected):
    gallery = FaceGallery(None)
    if local:
        gallery.set_identity("p", "P", local, looks_of(person(90), 3))
    sync = FaceProfileSync(FakeClient([]), "h", gallery, lambda: None, TrainingConfig())
    assert sync._needs_training(_profile("p", status, version=1, trained=1)) is expected
