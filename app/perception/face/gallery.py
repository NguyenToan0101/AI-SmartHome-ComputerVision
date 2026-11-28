"""Face gallery = the "model" of a home: who is registered and what their face looks like.

Training (``set_identity``) keeps the selected embeddings of the enrollment video and calibrates a
personal threshold for every person against everybody else of the home:
    threshold(p) = max(match_threshold, best impostor score against p + impostor_margin)
so two look-alike family members get stricter thresholds automatically.

Self-learning (``learn``): when a person is recognized with a very high score and a clear margin,
a face that looks *different* from what is stored (new lighting, glasses, haircut...) is added to an
"adaptive" memory, so recognition keeps improving with everyday use. Adaptive samples are capped,
never outnumber the enrolled ones and are dropped when the person records a new video.

Embeddings only are stored on disk (``<gallery_dir>/<home_id>/<profile_id>.npz``), never images.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .engine import normalize

log = logging.getLogger("perception.face.gallery")

TOP_K = 3


@dataclass
class FaceIdentity:
    profile_id: str
    name: str
    version: int  # backend sample_version the embeddings were trained from
    embeddings: np.ndarray  # (N, D) enrolled
    adaptive: np.ndarray  # (M, D) learned online
    threshold: float = 0.40
    quality: float = 0.0
    trained_at: float = field(default_factory=time.time)
    last_learned_at: float = 0.0

    def all_embeddings(self) -> np.ndarray:
        if self.adaptive.size == 0:
            return self.embeddings
        return np.vstack([self.embeddings, self.adaptive])


@dataclass(frozen=True)
class FaceMatch:
    profile_id: str | None  # None = nobody reaches their threshold
    name: str | None
    score: float  # score of the best identity
    second_score: float  # score of the runner-up identity (0 when alone)
    threshold: float  # personal threshold of the best identity

    @property
    def margin(self) -> float:
        return self.score - self.second_score


def score_against(embedding: np.ndarray, samples: np.ndarray, k: int = TOP_K) -> float:
    """Mean of the k best cosine similarities (robust to one lucky / one bad sample)."""
    if samples.size == 0:
        return 0.0
    sims = samples @ embedding
    k = min(k, sims.shape[0])
    return float(np.mean(np.partition(sims, -k)[-k:]))


class FaceGallery:
    def __init__(
        self,
        directory: Path | None,
        match_threshold: float = 0.40,
        impostor_margin: float = 0.05,
        max_threshold: float = 0.62,
        min_margin: float = 0.06,
        learn_threshold_bonus: float = 0.12,
        learn_novelty: float = 0.88,
        max_adaptive_samples: int = 30,
        learn_interval_seconds: float = 10.0,
    ):
        self.directory = Path(directory) if directory else None
        self.match_threshold = match_threshold
        self.impostor_margin = impostor_margin
        self.max_threshold = max_threshold
        self.min_margin = min_margin
        self.learn_threshold_bonus = learn_threshold_bonus
        self.learn_novelty = learn_novelty
        self.max_adaptive_samples = max_adaptive_samples
        self.learn_interval_seconds = learn_interval_seconds
        self._identities: dict[str, FaceIdentity] = {}
        self._dirty: set[str] = set()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ queries

    def __len__(self) -> int:
        return len(self._identities)

    def profile_ids(self) -> list[str]:
        with self._lock:
            return list(self._identities)

    def get(self, profile_id: str) -> FaceIdentity | None:
        with self._lock:
            return self._identities.get(profile_id)

    def version_of(self, profile_id: str) -> int | None:
        identity = self.get(profile_id)
        return identity.version if identity else None

    def identify(self, embedding: np.ndarray) -> FaceMatch:
        embedding = normalize(embedding)
        with self._lock:
            scored = [
                (score_against(embedding, identity.all_embeddings()), identity)
                for identity in self._identities.values()
            ]
        if not scored:
            return FaceMatch(None, None, 0.0, 0.0, self.match_threshold)
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best = scored[0]
        second = scored[1][0] if len(scored) > 1 else 0.0
        if best_score < best.threshold or best_score - second < self.min_margin:
            return FaceMatch(None, None, best_score, second, best.threshold)
        return FaceMatch(best.profile_id, best.name, best_score, second, best.threshold)

    # ------------------------------------------------------------------ training

    def set_identity(self, profile_id: str, name: str, version: int, embeddings: np.ndarray,
                     quality: float = 0.0) -> FaceIdentity:
        """Store a freshly trained person and re-calibrate the thresholds of the whole home."""
        embeddings = np.vstack([normalize(e) for e in embeddings]).astype(np.float32)
        with self._lock:
            previous = self._identities.get(profile_id)
            keep_adaptive = previous is not None and previous.version == version
            identity = FaceIdentity(
                profile_id=profile_id,
                name=name,
                version=version,
                embeddings=embeddings,
                adaptive=previous.adaptive if keep_adaptive else np.zeros((0, embeddings.shape[1]), np.float32),
                quality=quality,
            )
            self._identities[profile_id] = identity
            self.calibrate()
            self._dirty.update(self._identities)  # thresholds of everybody may have changed
        self.flush()
        return identity

    def rename(self, profile_id: str, name: str) -> None:
        with self._lock:
            identity = self._identities.get(profile_id)
            if identity and identity.name != name:
                identity.name = name
                self._dirty.add(profile_id)

    def remove(self, profile_id: str) -> None:
        with self._lock:
            if self._identities.pop(profile_id, None) is None:
                return
            self._dirty.discard(profile_id)
            self.calibrate()
            self._dirty.update(self._identities)
        if self.directory:
            (self.directory / f"{profile_id}.npz").unlink(missing_ok=True)
        self.flush()

    def calibrate(self) -> None:
        """Personal thresholds from the impostor scores between the people of the home."""
        with self._lock:
            for identity in self._identities.values():
                samples = identity.all_embeddings()
                worst_impostor = 0.0
                for other in self._identities.values():
                    if other.profile_id == identity.profile_id:
                        continue
                    for emb in other.embeddings:
                        worst_impostor = max(worst_impostor, score_against(emb, samples))
                identity.threshold = float(min(self.max_threshold,
                                               max(self.match_threshold, worst_impostor + self.impostor_margin)))

    # ------------------------------------------------------------------ self-learning

    def learn(self, profile_id: str, embedding: np.ndarray, match: FaceMatch, now: float | None = None) -> bool:
        """Add a confidently recognized but *new-looking* face to the person's adaptive memory."""
        now = time.time() if now is None else now
        embedding = normalize(embedding)
        with self._lock:
            identity = self._identities.get(profile_id)
            if identity is None or match.profile_id != profile_id:
                return False
            if match.score < identity.threshold + self.learn_threshold_bonus:
                return False
            if match.margin < 2 * self.min_margin:
                return False
            if now - identity.last_learned_at < self.learn_interval_seconds:
                return False
            samples = identity.all_embeddings()
            if samples.size and float(np.max(samples @ embedding)) >= self.learn_novelty:
                return False  # nothing new to learn
            capacity = min(self.max_adaptive_samples, len(identity.embeddings))
            adaptive = identity.adaptive
            if capacity <= 0:
                return False
            if len(adaptive) >= capacity:
                # Replace the most redundant adaptive sample (closest to the rest of the memory)
                redundancy = [float(np.max(np.delete(samples, len(identity.embeddings) + i, axis=0) @ a))
                              for i, a in enumerate(adaptive)]
                adaptive = np.delete(adaptive, int(np.argmax(redundancy)), axis=0)
            identity.adaptive = np.vstack([adaptive, embedding[None, :]]).astype(np.float32)
            identity.last_learned_at = now
            self._dirty.add(profile_id)
            log.info("Self-learning: added a new look of %s (score %.2f, %d adaptive samples)",
                     identity.name, match.score, len(identity.adaptive))
            return True

    # ------------------------------------------------------------------ persistence

    def load(self) -> int:
        if not self.directory or not self.directory.exists():
            return 0
        loaded = 0
        with self._lock:
            for path in self.directory.glob("*.npz"):
                try:
                    with np.load(path, allow_pickle=False) as data:
                        meta = json.loads(str(data["meta"]))
                        self._identities[meta["profile_id"]] = FaceIdentity(
                            profile_id=meta["profile_id"],
                            name=meta.get("name", ""),
                            version=int(meta.get("version", 0)),
                            embeddings=data["embeddings"].astype(np.float32),
                            adaptive=data["adaptive"].astype(np.float32),
                            threshold=float(meta.get("threshold", self.match_threshold)),
                            quality=float(meta.get("quality", 0.0)),
                            trained_at=float(meta.get("trained_at", 0.0)),
                        )
                        loaded += 1
                except Exception as exc:  # corrupted file: retrained on next sync
                    log.warning("Cannot load face gallery file %s: %s", path, exc)
            if loaded:
                self.calibrate()
        return loaded

    def flush(self) -> None:
        """Write changed identities to disk."""
        if not self.directory:
            with self._lock:
                self._dirty.clear()
            return
        with self._lock:
            dirty = [self._identities[pid] for pid in self._dirty if pid in self._identities]
            self._dirty.clear()
        if not dirty:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        for identity in dirty:
            meta = json.dumps({
                "profile_id": identity.profile_id,
                "name": identity.name,
                "version": identity.version,
                "threshold": identity.threshold,
                "quality": identity.quality,
                "trained_at": identity.trained_at,
            })
            tmp = self.directory / f"{identity.profile_id}.tmp.npz"
            np.savez_compressed(tmp, embeddings=identity.embeddings, adaptive=identity.adaptive, meta=np.array(meta))
            tmp.replace(self.directory / f"{identity.profile_id}.npz")
