"""Đăng ký + nhận diện khuôn mặt trực tiếp trên máy (webcam hoặc Intel RealSense D455).

    python -m app.main --mode face-local [--name "Tên"] [--camera auto|realsense|webcam] [--recognize-only]

Luồng:
    ĐĂNG KÝ (có hướng dẫn: nhìn thẳng -> quay trái -> quay phải -> ngẩng lên -> cúi xuống)
      ├─ thất bại -> hiện lý do, tự đăng ký lại sau vài giây (R: ngay, Q: thoát)
      └─ thành công -> lưu đặc trưng (data/faces/local) -> NHẬN DIỆN
    Trong lúc nhận diện: N = đăng ký thêm người, D = xem ảnh độ sâu / hồng ngoại, Q = thoát.

Với RealSense, mỗi khung hình (cả lúc đăng ký lẫn nhận diện) phải qua kiểm tra chống giả mạo
(``anti_spoof.py``): ảnh in, ảnh / video trên màn hình không đăng ký được và không được nhận diện.

Phần logic (``EnrollmentSession``, ``finish_enrollment``, ``find_duplicate``) không đụng tới camera
nên kiểm thử được bằng dữ liệu giả (tests/test_face_local.py). Dùng lại engine / trainer / gallery /
RecognitionTracker của Face AI, không sửa các file đó. Gallery cục bộ tách riêng thư mục với gallery
đồng bộ từ app (``--mode face`` xoá hồ sơ không có trên backend).

Mở rộng sau này: ``on_recognized`` là chỗ nối vào mở cửa / gửi backend; muốn đăng ký bằng app thì dùng
chung gallery với ``FaceProfileSync`` (sync.py) đã có sẵn.
"""

from __future__ import annotations

import logging
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import cv2
import numpy as np

from ...config import Settings
from ...live_frames import app_ui, publish_toggles
from ..overlay import put_text as _put_text  # chữ tiếng Việt có dấu
from . import service as face_service
from .anti_spoof import IrFaceDetector, LivenessChecker, LivenessConfig, LivenessResult, LivenessVoter
from .camera_source import Frame, FrameSource, open_source
from .engine import DetectedFace, FaceEngine, FaceObservation, normalize
from .gallery import FaceGallery, FaceIdentity, FaceMatch, score_against
from .recognizer import RecognitionTracker
from .trainer import TrainingConfig, evaluate, select_samples

log = logging.getLogger("perception.face.local")

LOCAL_GALLERY = "local"  # -> data/faces/local
WINDOW = "SYNA Face AI - Dang ky & nhan dien (Q thoat)"
# Lý do giả mạo rõ ràng -> huỷ lượt đăng ký ngay. NO_DEPTH / TOO_CLOSE / TOO_FAR chỉ nhắc người dùng.
SPOOF_REASONS = {"BAD_SIZE", "FLAT", "NO_NOSE", "NO_IR_FACE"}

GREEN, ORANGE, RED, MAGENTA, WHITE, YELLOW = (0, 200, 0), (0, 165, 255), (0, 0, 255), (255, 0, 255), (255, 255, 255), (0, 255, 255)


# ====================================================================== cấu hình

@dataclass(frozen=True)
class EnrollConfig:
    samples_per_step: int = 6  # số khung hình tốt cần gom ở mỗi bước
    step_timeout_seconds: float = 15.0
    yaw_degrees: float = 15.0  # quay trái / phải tối thiểu so với lúc nhìn thẳng
    pitch_degrees: float = 8.0  # ngẩng / cúi tối thiểu
    front_max_yaw: float = 15.0  # bước "nhìn thẳng": |yaw| tối đa
    max_abs_yaw: float = 60.0  # quay quá góc này thì mẫu không còn tốt
    require_pitch: bool = False  # bước ngẩng / cúi: hết giờ thì bỏ qua (False) hay tính là thất bại (True)
    min_face_size: int = 80
    min_sharpness: float = 35.0
    sample_interval_seconds: float = 0.15  # khoảng cách giữa 2 mẫu (tránh 2 khung giống hệt nhau)
    spoof_fail_frames: int = 30  # số khung liên tiếp bị phát hiện giả mạo -> huỷ lượt đăng ký
    duplicate_threshold: float = 0.50  # giống người đã đăng ký (tên khác) từ mức này -> từ chối
    min_quality: float = 0.40  # độ đồng nhất tối thiểu của các mẫu (cosine trung vị tới tâm)
    consistency_threshold: float = 0.30  # mẫu có cosine tới tâm các mẫu "nhìn thẳng" thấp hơn = người khác
    max_outlier_ratio: float = 0.25
    retry_delay_seconds: float = 3.0
    max_attempts: int = 0  # 0 = đăng ký lại không giới hạn

    @classmethod
    def from_dict(cls, cfg: dict[str, Any] | None) -> "EnrollConfig":
        cfg = cfg or {}
        kwargs: dict[str, Any] = {}
        for name, f in cls.__dataclass_fields__.items():
            if cfg.get(name) is None:
                continue
            base = type(f.default)
            value = cfg[name]
            if base is bool:
                kwargs[name] = value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
            else:
                kwargs[name] = base(value)
        return cls(**kwargs)


@dataclass(frozen=True)
class EnrollStep:
    key: str  # front | left | right | up | down
    instruction: str
    required: bool


def build_steps(cfg: EnrollConfig) -> list[EnrollStep]:
    return [
        EnrollStep("front", "Nhìn thẳng vào camera", True),
        EnrollStep("left", "Từ từ quay mặt sang TRÁI", True),
        EnrollStep("right", "Từ từ quay mặt sang PHẢI", True),
        EnrollStep("up", "Ngẩng mặt lên một chút", cfg.require_pitch),
        EnrollStep("down", "Cúi mặt xuống một chút", cfg.require_pitch),
    ]


REJECT_MESSAGES = {
    "no_face": "Không thấy khuôn mặt. Nhìn vào camera, đủ ánh sáng.",
    "several_faces": "Có nhiều người trong khung hình. Chỉ người đăng ký đứng trước camera.",
    "too_small": "Khuôn mặt quá nhỏ. Lại gần camera hơn.",
    "blurry": "Ảnh bị mờ. Giữ yên đầu, chuyển động chậm, thêm ánh sáng.",
}


# ====================================================================== logic đăng ký (không cần camera)

class EnrollmentSession:
    """Máy trạng thái của một lượt đăng ký: RUNNING -> DONE | FAILED."""

    def __init__(self, cfg: EnrollConfig, steps: list[EnrollStep] | None = None, now: float = 0.0):
        self.cfg = cfg
        self.steps = list(steps or build_steps(cfg))
        self.state = "RUNNING"
        self.index = 0
        self.samples: list[FaceObservation] = []
        self.step_samples: list[FaceObservation] = []
        self.skipped: list[str] = []
        self.step_started = now
        self.last_sample_at = float("-inf")
        self.base_yaw = 0.0
        self.base_pitch = 0.0
        self.rejected: dict[str, int] = {}
        self._step_rejected: dict[str, int] = {}
        self.frames_seen = 0
        self.hint = ""
        self.failure: str | None = None
        self.last_liveness: LivenessResult | None = None
        self._spoof_streak = 0
        self.sides: dict[str, int] = {}  # phía (+1 / -1) đã dùng ở mỗi bước quay đầu
        self.last_pose: tuple[float, float] | None = None  # (ngang, dọc) so với lúc nhìn thẳng, độ
        self._step_range = [float("inf"), float("-inf")]  # góc nhỏ / lớn nhất đo được ở bước hiện tại

    @property
    def current_step(self) -> EnrollStep | None:
        return self.steps[self.index] if self.state == "RUNNING" and self.index < len(self.steps) else None

    def time_left(self, now: float) -> float:
        return max(0.0, self.cfg.step_timeout_seconds - (now - self.step_started))

    def _reject(self, code: str, hint: str) -> None:
        self.rejected[code] = self.rejected.get(code, 0) + 1
        self._step_rejected[code] = self._step_rejected.get(code, 0) + 1
        self.hint = hint

    def _fail(self, message: str) -> None:
        self.state = "FAILED"
        self.failure = message

    # Bước quay đầu: trục đo, bước đi cặp và dấu "dự kiến" (ảnh lật gương: trái / ngẩng = âm).
    # Dấu dự kiến CHỈ dùng để vẽ mũi tên: ước lượng góc từ 5 điểm mốc có thể ngược dấu tuỳ camera /
    # khuôn mặt, nên bước đầu tiên của mỗi cặp nhận cả hai phía, bước sau chỉ cần quay phía NGƯỢC LẠI.
    _AXIS = {"left": "yaw", "right": "yaw", "up": "pitch", "down": "pitch"}
    _PAIR = {"left": "right", "right": "left", "up": "down", "down": "up"}
    _EXPECTED_SIGN = {"left": -1, "right": 1, "up": -1, "down": 1}

    def _delta(self, key: str, obs: FaceObservation) -> float:
        return obs.yaw - self.base_yaw if self._AXIS[key] == "yaw" else obs.pitch - self.base_pitch

    def _need(self, key: str) -> float:
        return self.cfg.yaw_degrees if self._AXIS[key] == "yaw" else self.cfg.pitch_degrees

    def _swapped(self, key: str) -> bool:
        """Bước cặp trước đó đã quay về phía ngược với dấu dự kiến (ước lượng góc bị ngược)?"""
        pair = self._PAIR.get(key)
        return pair in self.sides and self.sides[pair] != self._EXPECTED_SIGN[pair]

    def instruction(self, step: EnrollStep) -> str:
        if step.key in self._AXIS and self._swapped(step.key):
            return "Quay mặt sang phía NGƯỢC LẠI với lúc nãy" if self._AXIS[step.key] == "yaw" \
                else "Ngẩng / cúi theo phía NGƯỢC LẠI với lúc nãy"
        return step.instruction

    def arrow(self, step: EnrollStep) -> str | None:
        if step.key not in self._AXIS or self._swapped(step.key):
            return None  # không chắc hướng trên màn hình -> chỉ hiện chữ
        return step.key

    def _pose_check(self, step: EnrollStep, obs: FaceObservation) -> tuple[bool, str]:
        cfg = self.cfg
        if step.key == "front":
            if abs(obs.yaw) <= cfg.front_max_yaw:
                return True, ""
            return False, f"Nhìn thẳng vào camera (đang lệch {abs(obs.yaw):.0f}°, cần ≤ {cfg.front_max_yaw:.0f}°)"
        if step.key not in self._AXIS:
            return True, ""
        if abs(obs.yaw) > cfg.max_abs_yaw:
            return False, "Quay quá nhiều, quay lại một chút"
        d, need = self._delta(step.key, obs), self._need(step.key)
        text = self.instruction(step)
        if abs(d) < need:
            return False, f"{text} thêm chút nữa (đang {abs(d):.0f}°, cần {need:.0f}°)"
        sign = 1 if d > 0 else -1
        locked = self.sides.get(step.key)
        if locked is not None and sign != locked:
            return False, f"{text} (cùng phía như vừa rồi)"
        pair_sign = self.sides.get(self._PAIR[step.key])
        if pair_sign is not None and sign == pair_sign:
            return False, "Quay sang phía NGƯỢC LẠI với bước trước"
        return True, ""

    def _timeout(self, step: EnrollStep) -> None:
        if step.key in self._AXIS:
            lo, hi = self._step_range
            log.info("Bước '%s' hết giờ: góc %s đo được từ %+.0f° đến %+.0f° so với lúc nhìn thẳng (cần ±%.0f°), "
                     "bị loại: %s", step.key, "ngang" if self._AXIS[step.key] == "yaw" else "dọc",
                     lo if lo != float("inf") else 0, hi if hi != float("-inf") else 0,
                     self._need(step.key), self._step_rejected)
        else:
            log.info("Bước '%s' hết giờ, bị loại: %s", step.key, self._step_rejected)
        if not step.required:
            log.info("Bỏ qua bước không bắt buộc '%s' (hết giờ)", step.key)
            self.skipped.append(step.key)
            self._next_step(self.step_started + self.cfg.step_timeout_seconds)
            return
        top = max(self._step_rejected, key=self._step_rejected.get) if self._step_rejected else None
        if top == "spoof" and self.last_liveness is not None:
            reason = f"Không qua kiểm tra chống giả mạo: {self.last_liveness.message}."
        elif top == "wrong_pose" or top is None:
            reason = f"Hết {self.cfg.step_timeout_seconds:.0f} giây mà chưa làm được: {self.instruction(step).lower()}."
            if step.key in self._AXIS and self._step_range[0] != float("inf"):
                most = max(abs(self._step_range[0]), abs(self._step_range[1]))
                reason += f" (quay được tối đa {most:.0f}°, cần {self._need(step.key):.0f}°)"
        else:
            reason = REJECT_MESSAGES.get(top, top)
        self._fail(f"Bước '{step.instruction}': {reason}")

    def _next_step(self, now: float) -> None:
        if self.steps[self.index].key == "front" and self.step_samples:
            self.base_yaw = float(np.median([o.yaw for o in self.step_samples]))
            self.base_pitch = float(np.median([o.pitch for o in self.step_samples]))
        self.index += 1
        self.step_samples = []
        self._step_rejected = {}
        self._step_range = [float("inf"), float("-inf")]
        self.step_started = now
        self.hint = ""
        if self.index >= len(self.steps):
            self.state = "DONE"

    def feed(self, obs: FaceObservation | None, face_count: int, face_size: int,
             liveness: LivenessResult | None, now: float) -> None:
        """Một khung hình. face_count = số khuôn mặt lớn (>= 50% mặt chính), liveness None = không kiểm tra."""
        step = self.current_step
        if step is None:
            return
        self.frames_seen += 1
        if now - self.step_started > self.cfg.step_timeout_seconds:
            self._timeout(step)
            return
        if face_count > 1:
            self._reject("several_faces", REJECT_MESSAGES["several_faces"])
            return
        if face_count == 0 or obs is None:
            self._reject("no_face", REJECT_MESSAGES["no_face"])
            self._spoof_streak = 0
            return
        if liveness is not None:
            self.last_liveness = liveness
            if not liveness.live:
                self._spoof_streak = self._spoof_streak + 1 if liveness.reason in SPOOF_REASONS else 0
                if self._spoof_streak >= self.cfg.spoof_fail_frames:
                    self._fail(f"Phát hiện giả mạo: {liveness.message}. Người thật phải đứng trước camera.")
                    return
                self._reject("spoof", liveness.message)
                return
            self._spoof_streak = 0
        if face_size < self.cfg.min_face_size:
            self._reject("too_small", REJECT_MESSAGES["too_small"])
            return
        if obs.sharpness < self.cfg.min_sharpness:
            self._reject("blurry", REJECT_MESSAGES["blurry"])
            return
        self.last_pose = (obs.yaw - self.base_yaw, obs.pitch - self.base_pitch)
        if step.key in self._AXIS:
            d = self._delta(step.key, obs)
            self._step_range = [min(self._step_range[0], d), max(self._step_range[1], d)]
        ok, pose_hint = self._pose_check(step, obs)
        if not ok:
            self._reject("wrong_pose", pose_hint)
            return
        if now - self.last_sample_at < self.cfg.sample_interval_seconds:
            return
        self.last_sample_at = now
        if step.key in self._AXIS and step.key not in self.sides:
            self.sides[step.key] = 1 if self._delta(step.key, obs) > 0 else -1
            if self.sides[step.key] != self._EXPECTED_SIGN[step.key]:
                log.info("Bước '%s': góc đo được ngược dấu dự kiến -> bước '%s' sẽ yêu cầu quay phía ngược lại",
                         step.key, self._PAIR[step.key])
        self.samples.append(obs)
        self.step_samples.append(obs)
        self.hint = "Tốt, giữ nguyên..."
        if len(self.step_samples) >= self.cfg.samples_per_step:
            self._next_step(now)


@dataclass
class EnrollmentResult:
    ok: bool
    message: str
    embeddings: np.ndarray | None = None
    quality: float = 0.0
    samples_used: int = 0
    yaw_range: float = 0.0
    duplicate_of: str | None = None


def find_duplicate(gallery: FaceGallery, embeddings: np.ndarray, threshold: float,
                   exclude_profile_id: str | None = None) -> tuple[FaceIdentity, float] | None:
    """Người đã đăng ký giống nhất nếu điểm trung vị >= threshold."""
    best: tuple[FaceIdentity, float] | None = None
    for pid in gallery.profile_ids():
        if pid == exclude_profile_id:
            continue
        identity = gallery.get(pid)
        if identity is None:
            continue
        samples = identity.all_embeddings()
        score = float(np.median([score_against(normalize(e), samples) for e in embeddings]))
        if score >= threshold and (best is None or score > best[1]):
            best = (identity, score)
    return best


def finish_enrollment(samples: list[FaceObservation], cfg: EnrollConfig, gallery: FaceGallery,
                      rejected: dict[str, int] | None = None, frames_seen: int = 0,
                      exclude_profile_id: str | None = None) -> EnrollmentResult:
    """Kiểm tra các mẫu đã gom: đồng nhất, đủ góc, đủ chất lượng, không trùng người khác."""
    if not samples:
        return EnrollmentResult(False, "Không gom được mẫu khuôn mặt nào. Hãy đăng ký lại.")
    emb = np.vstack([o.embedding for o in samples])
    # Bước đầu tiên luôn là "nhìn thẳng": mọi mẫu sau phải cùng người với các mẫu đó.
    # (Tâm của tất cả mẫu không dùng được: 2 người chia đôi số mẫu thì tâm nằm giữa, ai cũng "giống".)
    reference = normalize(emb[: max(1, cfg.samples_per_step)].mean(axis=0))
    outlier_ratio = float(np.mean(emb @ reference < cfg.consistency_threshold))
    if outlier_ratio > cfg.max_outlier_ratio:
        return EnrollmentResult(False, "Khuôn mặt không nhất quán giữa các bước (có người khác lẫn vào?). "
                                       "Chỉ một người đứng trước camera rồi đăng ký lại.")

    tcfg = TrainingConfig(min_face_size=cfg.min_face_size, min_sharpness=cfg.min_sharpness,
                          min_samples=max(4, 2 * cfg.samples_per_step), max_samples=48,
                          min_yaw_range=2 * cfg.yaw_degrees)
    selected, quality = select_samples(samples, tcfg)
    outcome = evaluate(selected, quality, tcfg, frames_seen or len(samples), len(samples), dict(rejected or {}))
    if not outcome.ok or outcome.embeddings is None:
        return EnrollmentResult(False, outcome.message, quality=quality, samples_used=outcome.samples_used,
                                yaw_range=outcome.yaw_range)
    if quality < cfg.min_quality:
        return EnrollmentResult(False, f"Chất lượng mẫu thấp ({quality:.2f} < {cfg.min_quality:.2f}): "
                                       "thêm ánh sáng, đứng gần hơn và đăng ký lại.", quality=quality)
    duplicate = find_duplicate(gallery, outcome.embeddings, cfg.duplicate_threshold, exclude_profile_id)
    if duplicate is not None:
        identity, score = duplicate
        return EnrollmentResult(False, f"Khuôn mặt này đã được đăng ký với tên '{identity.name}' "
                                       f"(độ giống {score:.2f}).", quality=quality, duplicate_of=identity.profile_id)
    return EnrollmentResult(True, outcome.message, outcome.embeddings, quality, outcome.samples_used,
                            outcome.yaw_range)


# ====================================================================== giao diện camera

def _next_frame(source: FrameSource, mirror: bool, max_failures: int = 5) -> Frame:
    for _ in range(max_failures):
        frame = source.read()  # mỗi lần chờ tối đa ~2.5 s
        if frame is not None:
            return frame.flipped() if mirror else frame
    raise RuntimeError(f"Mất tín hiệu camera {source.name} (kiểm tra cáp USB)")


DETECT_MAX_WIDTH = 0  # >0: tìm mặt trên ảnh thu nhỏ còn N px (nhanh ~40% nhưng điểm mốc lệch hơn) - mặc định tắt


def detect_faces(engine: FaceEngine, image: np.ndarray, max_width: int | None = None) -> list[DetectedFace]:
    """YuNet trên ảnh thu nhỏ, toạ độ trả về theo ảnh gốc (để SFace căn mặt trên ảnh nét đầy đủ)."""
    max_width = DETECT_MAX_WIDTH if max_width is None else max_width
    h, w = image.shape[:2]
    if max_width <= 0 or w <= max_width:  # 0 = tắt: tìm trên ảnh đầy đủ
        return engine.detect(image)
    k = max_width / float(w)
    small = cv2.resize(image, (max_width, int(round(h * k))), interpolation=cv2.INTER_AREA)
    faces = []
    for f in engine.detect(small):
        raw = f.raw.copy()
        raw[:14] /= k
        faces.append(DetectedFace(tuple(int(round(v)) for v in raw[:4]), raw[4:14].reshape(5, 2), f.score, raw))
    return faces


def show_waiting(text: str, size: tuple[int, int] = (848, 480)) -> None:
    """Hiện cửa sổ ngay khi bấm nút (mở RealSense mất vài giây) để người dùng biết đang khởi động."""
    img = np.zeros((size[1], size[0], 3), np.uint8)
    _put_text(img, text, (24, size[1] // 2), WHITE, 0.8)
    _put_text(img, "Lần đầu mở RealSense D455 có thể mất 2-5 giây...", (24, size[1] // 2 + 36), (180, 180, 180), 0.55)
    cv2.imshow(WINDOW, img)
    cv2.waitKey(1)


def _key() -> int:
    return cv2.waitKey(1) & 0xFF


def _draw_preview(view: np.ndarray, frame: Frame) -> None:
    """Ảnh độ sâu (màu) và hồng ngoại thu nhỏ ở góc phải trên."""
    h, w = view.shape[:2]
    tw, th = w // 4, h // 4
    tiles = []
    if frame.depth is not None:
        d = np.clip(frame.depth, 0.0, 2.0) / 2.0
        d8 = (255 - d * 255).astype(np.uint8)
        d8[frame.depth <= 0] = 0
        tiles.append(cv2.applyColorMap(d8, cv2.COLORMAP_JET))
    if frame.ir is not None:
        tiles.append(cv2.cvtColor(frame.ir, cv2.COLOR_GRAY2BGR))
    for i, tile in enumerate(tiles):
        tile = cv2.resize(tile, (tw, th))
        y0 = 8 + i * (th + 6)
        if y0 + th <= h:
            view[y0:y0 + th, w - tw - 8:w - 8] = tile


def _draw_arrow(view: np.ndarray, key: str, color: tuple[int, int, int]) -> None:
    h, w = view.shape[:2]
    c = (w // 2, h // 2)
    d = int(min(w, h) * 0.28)
    target = {"left": (c[0] - d, c[1]), "right": (c[0] + d, c[1]),
              "up": (c[0], c[1] - d), "down": (c[0], c[1] + d)}.get(key)
    if target:
        start = (c[0] + (target[0] - c[0]) // 2, c[1] + (target[1] - c[1]) // 2)
        cv2.arrowedLine(view, start, target, color, 5, cv2.LINE_AA, tipLength=0.35)


def _draw_enrollment(view: np.ndarray, session: EnrollmentSession, name: str, attempt: int,
                     face_box: tuple[int, int, int, int] | None, now: float, anti_spoof: bool) -> None:
    h, w = view.shape[:2]
    step = session.current_step
    ok = session.hint.startswith("Tốt")
    color = GREEN if ok else ORANGE
    cv2.ellipse(view, (w // 2, h // 2), (int(w * 0.16), int(h * 0.30)), 0, 0, 360, color, 2, cv2.LINE_AA)
    if face_box:
        x, y, bw, bh = face_box
        cv2.rectangle(view, (x, y), (x + bw, y + bh), color, 2)
    if step is not None:
        arrow = session.arrow(step)
        if arrow:
            _draw_arrow(view, arrow, YELLOW)
        _put_text(view, f"Bước {session.index + 1}/{len(session.steps)}: {session.instruction(step)}",
                  (10, 54), YELLOW, 0.75)
        if session.last_pose is not None and step.key != "front":
            dyaw, dpitch = session.last_pose
            _put_text(view, f"Góc mặt so với lúc nhìn thẳng: ngang {dyaw:+.0f}°  dọc {dpitch:+.0f}°  "
                            f"(cần ±{session.cfg.yaw_degrees:.0f}° ngang / ±{session.cfg.pitch_degrees:.0f}° dọc)",
                      (10, 102), WHITE, 0.45)
        need = session.cfg.samples_per_step
        got = len(session.step_samples)
        bar_w = int(w * 0.5)
        x0, y0 = (w - bar_w) // 2, h - 60
        cv2.rectangle(view, (x0, y0), (x0 + bar_w, y0 + 14), WHITE, 1)
        cv2.rectangle(view, (x0, y0), (x0 + int(bar_w * got / need), y0 + 14), GREEN, -1)
        _put_text(view, f"{got}/{need}  còn {session.time_left(now):.0f}s", (x0 + bar_w + 10, y0 + 12), WHITE, 0.5)
    for i, s in enumerate(session.steps):  # chấm trạng thái các bước
        done = i < session.index
        dot = GREEN if done else (YELLOW if i == session.index else (120, 120, 120))
        cv2.circle(view, (w // 2 - 40 + i * 20, h - 25), 6, dot, -1 if done or i == session.index else 1)
    tag = "chống giả mạo BẬT" if anti_spoof else "KHÔNG chống giả mạo"
    _put_text(view, f"ĐĂNG KÝ: {name} | lần {attempt} | {tag}", (10, 26), WHITE, 0.6)
    if session.hint:
        _put_text(view, session.hint, (10, h - 90), GREEN if ok else RED, 0.6)
    if session.last_liveness is not None:
        _put_text(view, session.last_liveness.debug_text(), (10, 80), WHITE, 0.45)


def run_enrollment(source: FrameSource, engine: FaceEngine, checker: LivenessChecker | None,
                   session: EnrollmentSession, name: str, attempt: int, mirror: bool = True) -> str:
    """Chạy một lượt đăng ký trên camera. Trả về 'done' | 'failed' | 'quit'."""
    preview = False
    while session.state == "RUNNING":
        frame = _next_frame(source, mirror)
        now = time.monotonic()
        faces = detect_faces(engine, frame.color)
        obs, liveness, count, size, box = None, None, 0, 0, None
        if faces:
            main = faces[0]
            count = 1 + sum(1 for f in faces[1:] if f.area > 0.5 * main.area)
            size, box = main.size, main.box
            if count == 1:
                obs = engine.observe(frame.color, main)
                if checker is not None:
                    liveness = checker.check(frame, main, checker.ir_faces(frame))
        session.feed(obs, count, size, liveness, now)

        view = frame.color.copy()
        _draw_enrollment(view, session, name, attempt, box, now, checker is not None)
        if preview:
            _draw_preview(view, frame)
        cv2.imshow(WINDOW, view)
        key = _key()
        if key == ord("q"):
            return "quit"
        if key == ord("d"):
            preview = not preview
    return "done" if session.state == "DONE" else "failed"


def show_message(source: FrameSource, lines: list[str], color: tuple[int, int, int], seconds: float,
                 mirror: bool = True, footer: str = "") -> str:
    """Hiện thông báo trên hình camera trong `seconds` giây. Trả về 'timeout' | 'retry' (R) | 'quit' (Q)."""
    end = time.monotonic() + seconds
    while True:
        left = end - time.monotonic()
        if left <= 0:
            return "timeout"
        view = _next_frame(source, mirror).color.copy()
        h, w = view.shape[:2]
        overlay = view.copy()
        cv2.rectangle(overlay, (0, h // 2 - 70), (w, h // 2 + 30 + 26 * len(lines)), (0, 0, 0), -1)
        view = cv2.addWeighted(overlay, 0.6, view, 0.4, 0)
        for i, line in enumerate(lines):
            _put_text(view, line, (16, h // 2 - 35 + 30 * i), color, 0.75 if i == 0 else 0.55)
        if footer:
            _put_text(view, footer.format(left=left), (16, h // 2 + 10 + 26 * len(lines)), WHITE, 0.55)
        cv2.imshow(WINDOW, view)
        key = _key()
        if key == ord("q"):
            return "quit"
        if key == ord("r"):
            return "retry"


def _wrap(text: str, width: int = 60) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for word in words:
        if len(cur) + len(word) + 1 > width and cur:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        lines.append(cur)
    return lines


@dataclass(frozen=True)
class EnrollTarget:
    name: str
    profile_id: str
    version: int


def enroll_until_success(source: FrameSource, engine: FaceEngine, checker: LivenessChecker | None,
                         gallery: FaceGallery, cfg: EnrollConfig, target: EnrollTarget,
                         mirror: bool = True) -> bool:
    """Đăng ký; thất bại thì đăng ký lại cho tới khi thành công (True) hoặc người dùng thoát (False)."""
    attempt = 0
    while True:
        attempt += 1
        session = EnrollmentSession(cfg, now=time.monotonic())
        status = run_enrollment(source, engine, checker, session, target.name, attempt, mirror)
        if status == "quit":
            return False
        if status == "done":
            result = finish_enrollment(session.samples, cfg, gallery, session.rejected, session.frames_seen,
                                       exclude_profile_id=target.profile_id)
        else:
            result = EnrollmentResult(False, session.failure or "Đăng ký thất bại.")

        if result.ok and result.embeddings is not None:
            gallery.set_identity(target.profile_id, target.name, target.version, result.embeddings,
                                 quality=result.quality)
            log.info("Đăng ký thành công %s (%s): %s chất lượng %.2f", target.name, target.profile_id,
                     result.message, result.quality)
            choice = show_message(source, [f"ĐĂNG KÝ THÀNH CÔNG: {target.name}", *_wrap(result.message),
                                           "Bắt đầu nhận diện..."], GREEN, 2.5, mirror)
            return choice != "quit"

        log.info("Đăng ký %s thất bại (lần %d): %s", target.name, attempt, result.message)
        if cfg.max_attempts and attempt >= cfg.max_attempts:
            show_message(source, [f"ĐĂNG KÝ THẤT BẠI {attempt} lần", *_wrap(result.message),
                                  "Đã hết số lần thử."], RED, cfg.retry_delay_seconds, mirror)
            return False
        choice = show_message(source, [f"ĐĂNG KÝ THẤT BẠI (lần {attempt})", *_wrap(result.message)], RED,
                              cfg.retry_delay_seconds, mirror,
                              footer="Tự đăng ký lại sau {left:.0f}s"
                              + ("" if app_ui() else "  |  R: làm lại ngay  |  Q: thoát"))
        if choice == "quit":
            return False


# ====================================================================== nhận diện

@dataclass
class RecognitionCallbacks:
    on_recognized: Callable[[str, str, float], None]  # (profile_id, tên, điểm) -> sau này: mở cửa / gửi backend
    on_unknown: Callable[[float], None] | None = None
    on_spoof: Callable[[str, LivenessResult], None] | None = None  # (khoá người / 'unknown', kết quả)
    # Mỗi khung hình: các khuôn mặt ĐÃ qua chống giả mạo (vd: phòng con đếm thời gian học)
    on_frame: Callable[[list[FaceMatch], float], None] | None = None
    status_lines: Callable[[], list[str]] | None = None  # dòng thông tin thêm trên màn hình
    # Mỗi khung hình, đủ thông tin hơn on_frame: khung hình (màu + độ sâu), từng mặt (khớp ai, vị trí, hướng mặt)
    # và ảnh hiển thị để vẽ thêm (vd Camera TV: khung TV, ai đang nhìn TV)
    on_scene: Callable[[Frame, list["SeenFace"], np.ndarray, float], None] | None = None


@dataclass(frozen=True)
class SeenFace:
    match: FaceMatch
    face: DetectedFace
    obs: FaceObservation


@dataclass
class _Feedback:
    text: str = ""
    color: tuple[int, int, int] = WHITE
    at: float = 0.0
    spoof_at: dict[str, float] = field(default_factory=dict)


def run_recognition(source: FrameSource, engine: FaceEngine, gallery: FaceGallery, tracker: RecognitionTracker,
                    checker: LivenessChecker | None, voter: LivenessVoter, callbacks: RecognitionCallbacks,
                    mirror: bool = True, self_learning: bool = True, spoof_cooldown_seconds: float = 10.0,
                    allow_enroll: bool = True) -> str:
    """Nhận diện liên tục. Trả về 'quit' (Q) hoặc 'enroll' (N = đăng ký thêm người, khi allow_enroll)."""
    fb = _Feedback()
    last_seen: dict[str, float] = {}
    fps_t0, fps_n, fps = time.monotonic(), 0, 0.0
    last_flush = time.monotonic()
    preview = False
    publish_toggles({"d": preview})  # lần chạy trước có thể để BẬT
    while True:
        frame = _next_frame(source, mirror)
        now = time.monotonic()
        view = frame.color.copy()
        faces = detect_faces(engine, frame.color)[:3]
        ir_faces = checker.ir_faces(frame) if checker is not None and faces else None
        matches: list[tuple[FaceMatch, int]] = []
        seen: list[SeenFace] = []
        for face in faces:
            obs = engine.observe(frame.color, face)
            match = gallery.identify(obs.embedding)
            key = match.profile_id or "unknown"
            last_seen[key] = now
            live_ok, liveness = True, None
            if checker is not None:
                liveness = checker.check(frame, face, ir_faces)
                live_ok = voter.vote(key, liveness.live)
            x, y, w, h = face.box
            if live_ok:
                matches.append((match, face.size))
                seen.append(SeenFace(match, face, obs))
                if self_learning and match.profile_id:
                    gallery.learn(match.profile_id, obs.embedding, match)
                known = match.profile_id is not None
                unlock_grade = known and match.score >= max(tracker.cfg.unlock_threshold, match.threshold)
                color = GREEN if unlock_grade else ORANGE if known else RED
                label = f"{match.name} {match.score:.2f}" if known else f"Người lạ {match.score:.2f}"
                if known:
                    label += f" [{min(tracker.streak_of(match.profile_id), tracker.cfg.stable_frames)}/{tracker.cfg.stable_frames}]"
            else:
                spoof = voter.spoof_ratio(key) >= 0.5
                color = MAGENTA if spoof else ORANGE
                label = f"GIẢ MẠO? {liveness.message}" if spoof else "Đang kiểm tra người thật..."
                if (spoof and liveness.reason not in ("NO_DEPTH", "TOO_CLOSE", "TOO_FAR")
                        and now - fb.spoof_at.get(key, -1e9) >= spoof_cooldown_seconds):
                    fb.spoof_at[key] = now
                    log.warning("Phát hiện giả mạo (%s, giống %s %.2f): %s | %s", liveness.reason,
                                match.name or "người lạ", match.score, liveness.message, liveness.debug_text())
                    fb.text, fb.color, fb.at = f"CẢNH BÁO GIẢ MẠO: {liveness.message}", MAGENTA, now
                    if callbacks.on_spoof:
                        callbacks.on_spoof(key, liveness)
            cv2.rectangle(view, (x, y), (x + w, y + h), color, 2)
            _put_text(view, label, (x, max(18, y - 8)), color)
            if liveness is not None and preview:  # số đo độ sâu chỉ hiện khi bấm D
                _put_text(view, liveness.debug_text(), (x, min(view.shape[0] - 8, y + h + 18)), WHITE, 0.42)
        voter.forget_except({k for k, t in last_seen.items() if now - t < 1.5})

        events = tracker.update(matches, now)
        for pid, score in events.recognized:
            identity = gallery.get(pid)
            name = identity.name if identity else pid
            fb.text, fb.color, fb.at = f"Xin chào {name}! ({score:.2f})", GREEN, now
            callbacks.on_recognized(pid, name, score)
        if events.unknown is not None and callbacks.on_unknown:
            callbacks.on_unknown(events.unknown)
        if callbacks.on_frame:
            callbacks.on_frame([m for m, _ in matches], now)
        if callbacks.on_scene:
            callbacks.on_scene(frame, seen, view, now)

        fps_n += 1
        if now - fps_t0 >= 1.0:
            fps, fps_t0, fps_n = fps_n / (now - fps_t0), now, 0
        if now - last_flush > 30:
            gallery.flush()  # lưu mẫu tự học
            last_flush = now
        lines = [f"Nhận diện | {len(gallery)} người | {fps:.0f} FPS | {source.name}"]
        # Chạy từ app: chỉ giữ dòng trên cùng + khung khuôn mặt (trạng thái / các phím đã là nút trong app).
        if not app_ui():
            lines.append(f"Chống giả mạo: {'TẮT' if checker is None else 'BẬT'}")
            lines.append(("N: đăng ký người mới | " if allow_enroll else "") + "D: độ sâu/IR | Q: thoát")
            if callbacks.status_lines:
                lines.extend(callbacks.status_lines())
        for i, line in enumerate(lines):
            _put_text(view, line, (10, 24 + 22 * i), WHITE, 0.55)
        if fb.text and now - fb.at < 4.0 and not app_ui():
            _put_text(view, fb.text, (10, view.shape[0] - 16), fb.color, 0.75)
        if preview:
            _draw_preview(view, frame)
        cv2.imshow(WINDOW, view)
        key = _key()
        if key == ord("q"):
            return "quit"
        if key == ord("n") and allow_enroll:
            return "enroll"
        if key == ord("d"):
            preview = not preview
            publish_toggles({"d": preview})  # app tô màu nút "Độ sâu / hồng ngoại"


# ====================================================================== điều phối

def _safe_console() -> None:
    """Console Windows không phải UTF-8 (cp1252...) thì in tiếng Việt bị lỗi -> thay ký tự thay vì crash."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass


def _input(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def find_by_name(gallery: FaceGallery, name: str) -> FaceIdentity | None:
    wanted = name.strip().casefold()
    for pid in gallery.profile_ids():
        identity = gallery.get(pid)
        if identity and identity.name.strip().casefold() == wanted:
            return identity
    return None


def target_for(gallery: FaceGallery, name: str, confirm: Callable[[str], str] = _input) -> EnrollTarget | None:
    """Người mới -> id mới; tên đã có -> hỏi có ghi đè khuôn mặt cũ không."""
    name = name.strip()[:50]
    if not name:
        return None
    existing = find_by_name(gallery, name)
    if existing is None:
        return EnrollTarget(name, f"local-{uuid.uuid4().hex[:12]}", 1)
    answer = confirm(f"'{existing.name}' đã đăng ký. Đăng ký lại (ghi đè khuôn mặt cũ)? [y/N]: ").lower()
    if answer in ("y", "yes", "c", "co", "có"):
        return EnrollTarget(existing.name, existing.profile_id, existing.version + 1)
    return None


def _ask_target(gallery: FaceGallery, allow_skip: bool) -> EnrollTarget | None:
    if len(gallery):
        print("Đã đăng ký: " + ", ".join(gallery.get(pid).name for pid in gallery.profile_ids()))
    while True:
        prompt = ("Gõ tên người cần đăng ký (Enter = bỏ qua, vào nhận diện): " if allow_skip
                  else "Chưa có ai đăng ký. Gõ tên người cần đăng ký: ")
        name = _input(prompt)
        if not name:
            if allow_skip:
                return None
            raise SystemExit("Chưa có tên -> thoát.")
        target = target_for(gallery, name)
        if target is not None:
            return target


def _build_checker(cfg: LivenessConfig, source: FrameSource, settings: Settings) -> LivenessChecker | None:
    if cfg.mode == "off":
        log.warning("Chống giả mạo đang TẮT (anti_spoof.mode = off)")
        return None
    if not source.has_depth:
        if cfg.mode == "on":
            raise SystemExit("anti_spoof.mode = on nhưng camera không có độ sâu. Cắm RealSense D455 "
                             "(hoặc chạy với --camera realsense).")
        log.warning("Camera %s không có độ sâu -> KHÔNG chống giả mạo được (ảnh / video vẫn qua)", source.name)
        return None
    ir = None
    if cfg.use_ir and source.has_ir:
        ir = IrFaceDetector(face_service.model_paths(settings)[0], cfg.ir_detect_score)
    log.info("Chống giả mạo BẬT: độ sâu%s", " + hồng ngoại" if ir else "")
    return LivenessChecker(cfg, ir)


def _default_on_recognized(profile_id: str, name: str, score: float) -> None:
    log.info("Nhận diện: %s (%s) điểm %.2f", name, profile_id, score)


def run_local_face(settings: Settings, name: str | None = None, camera: str | None = None,
                   recognize_only: bool = False,
                   on_recognized: Callable[[str, str, float], None] = _default_on_recognized,
                   enroll_only: bool = False, interactive: bool = True, assume_yes: bool = False,
                   on_frame: Callable[[list[FaceMatch], float], None] | None = None,
                   status_lines: Callable[[], list[str]] | None = None,
                   title: str | None = None, camera_index: int | None = None,
                   on_scene: Callable[[Frame, list[SeenFace], np.ndarray, float], None] | None = None,
                   on_unknown: Callable[[float], None] | None = None) -> None:
    """interactive=False: chạy từ cửa sổ trung tâm (không có console) -> không hỏi gì ở console,
    tên đã có thì ghi đè khi assume_yes. enroll_only: đăng ký xong thì thoát (không nhận diện)."""
    global WINDOW
    _safe_console()
    if title:
        WINDOW = title
    local: dict[str, Any] = settings.face.get("local") or {}
    enroll_cfg = EnrollConfig.from_dict(local.get("enroll"))
    live_cfg = LivenessConfig.from_dict(local.get("anti_spoof"))
    mirror = bool(local.get("mirror", True))
    for path in face_service.model_paths(settings):
        if not path.exists():
            raise SystemExit(f"Thiếu model Face AI: {path} -> chạy: python scripts/download_models.py")

    gallery = face_service.build_gallery(settings, LOCAL_GALLERY)
    log.info("Gallery cục bộ %s: %d người", gallery.directory, len(gallery))

    # Hỏi tên trước khi mở camera (cửa sổ camera sẽ treo nếu chờ nhập ở console)
    pending: EnrollTarget | None = None
    confirm = _input if interactive else (lambda _prompt: "y" if assume_yes else "")
    if recognize_only:
        if not len(gallery):
            raise SystemExit("Chưa có ai đăng ký khuôn mặt -> bấm 'Đăng ký khuôn mặt' "
                             "(hoặc chạy: python -m app.main --mode face-local --name \"Tên\").")
    elif name:
        pending = target_for(gallery, name, confirm)
        if pending is None:
            if not interactive:
                raise SystemExit(f"'{name}' đã đăng ký. Chọn ghi đè (--yes) để đăng ký lại.")
            if not len(gallery):
                pending = _ask_target(gallery, allow_skip=False)
    elif not interactive:
        raise SystemExit("Thiếu tên người cần đăng ký (--name).")
    else:
        pending = _ask_target(gallery, allow_skip=len(gallery) > 0)

    global DETECT_MAX_WIDTH
    DETECT_MAX_WIDTH = int(local.get("detect_max_width", DETECT_MAX_WIDTH))
    t0 = time.monotonic()
    show_waiting("Đang mở camera...")
    engine = face_service.build_engine(settings)
    t_models = time.monotonic() - t0
    try:
        index = face_service.camera_index(settings) if camera_index is None else camera_index
        source = open_source(camera or str(local.get("camera", "auto")), index, local.get("realsense"))
    except RuntimeError as exc:
        cv2.destroyAllWindows()
        raise SystemExit(f"{exc}\n-> Kiểm tra cáp USB 3 của RealSense (mở thử bằng Intel RealSense Viewer) "
                         "hoặc chạy với --camera webcam.") from exc
    log.info("Camera: %s (nạp model %.1fs, mở camera %.1fs)", source.name, t_models,
             time.monotonic() - t0 - t_models)
    try:
        checker = _build_checker(live_cfg, source, settings)
        tracker = RecognitionTracker(face_service.tracker_config(settings))
        voter = LivenessVoter(live_cfg.window, live_cfg.min_live_votes)
        callbacks = RecognitionCallbacks(
            on_recognized=on_recognized,
            on_unknown=on_unknown or (lambda score: log.info("Người lạ trước camera (điểm cao nhất %.2f)", score)),
            on_frame=on_frame,
            status_lines=status_lines,
            on_scene=on_scene,
        )
        while True:
            if pending is not None:
                if not enroll_until_success(source, engine, checker, gallery, enroll_cfg, pending, mirror):
                    return
                pending = None
                if enroll_only:
                    return
            if not len(gallery):
                return
            action = run_recognition(source, engine, gallery, tracker, checker, voter, callbacks, mirror,
                                     self_learning=bool(settings.face.get("self_learning", True)),
                                     allow_enroll=interactive)
            if action != "enroll":
                return
            cv2.destroyAllWindows()
            pending = _ask_target(gallery, allow_skip=True)
    finally:
        source.close()
        gallery.flush()
        cv2.destroyAllWindows()
