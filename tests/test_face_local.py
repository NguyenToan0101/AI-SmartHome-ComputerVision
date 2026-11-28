"""Face AI chạy trên máy: chống giả mạo bằng độ sâu / hồng ngoại, máy trạng thái đăng ký,
kiểm tra kết quả đăng ký (đồng nhất, trùng người). Dữ liệu giả lập: không cần camera / model."""

from __future__ import annotations

import numpy as np
import pytest

from app.perception.face.anti_spoof import (
    LivenessChecker,
    LivenessConfig,
    LivenessResult,
    LivenessVoter,
    check_depth,
    ir_face_matches,
)
from app.perception.face.camera_source import Frame
from app.perception.face.engine import DetectedFace, FaceObservation, normalize
from app.perception.face.gallery import FaceGallery
from app.perception.face.local_face import (
    EnrollConfig,
    EnrollmentSession,
    find_by_name,
    find_duplicate,
    finish_enrollment,
    target_for,
)

DIM = 128
FX = 420.0  # tiêu cự ~ D455 ở 848x480
H, W = 480, 848
BOX = (370, 160, 110, 135)  # x, y, w, h
NOSE = (425.0, 235.0)


def landmarks(nose=NOSE) -> np.ndarray:
    x, y, w, h = BOX
    return np.array([[x + 0.3 * w, y + 0.4 * h], [x + 0.7 * w, y + 0.4 * h], nose,
                     [x + 0.35 * w, y + 0.78 * h], [x + 0.65 * w, y + 0.78 * h]], dtype=np.float32)


def grid():
    return np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))


def real_face_depth(distance: float = 0.6, noise_mm: float = 1.5, seed: int = 0) -> np.ndarray:
    """Nền ở 2 m + khuôn mặt dạng vòm (sâu 6 cm tới mép) + mũi nhô 2 cm."""
    u, v = grid()
    x, y, w, h = BOX
    cx, cy = x + w / 2, y + h / 2
    r2 = ((u - cx) / (w / 2)) ** 2 + ((v - cy) / (h / 2)) ** 2
    depth = np.full((H, W), 2.0, np.float32)
    inside = r2 <= 1.0
    depth[inside] = distance + 0.06 * (1 - np.sqrt(1 - r2[inside]))
    sigma = 0.07 * w
    depth -= 0.02 * np.exp(-((u - NOSE[0]) ** 2 + (v - NOSE[1]) ** 2) / (2 * sigma ** 2)) * inside
    depth += np.random.default_rng(seed).normal(scale=noise_mm / 1000, size=depth.shape).astype(np.float32)
    return depth


def flat_depth(distance: float = 0.6, tilt_u: float = 0.0, tilt_v: float = 0.0, bend_mm: float = 0.0,
               noise_mm: float = 1.5) -> np.ndarray:
    """Ảnh in / màn hình: mặt phẳng (có thể nghiêng hoặc uốn cong theo trục dọc)."""
    u, v = grid()
    x, _, w, _ = BOX
    cx = x + w / 2
    depth = distance + tilt_u * (u - cx) + tilt_v * (v - 240)
    if bend_mm:
        depth += bend_mm / 1000 * ((u - cx) / (w / 2)) ** 2  # giữa gần hơn, hai mép xa hơn
    depth += np.random.default_rng(1).normal(scale=noise_mm / 1000, size=depth.shape)
    return depth.astype(np.float32)


CFG = LivenessConfig()


# ---------------------------------------------------------------- độ sâu

def test_real_face_is_live():
    result = check_depth(real_face_depth(), BOX, landmarks(), FX, CFG)
    assert result.live, result
    assert 0.55 < result.distance < 0.65
    assert 0.12 < result.face_width_m < 0.20
    assert result.relief_mm > CFG.min_relief_mm and result.nose_mm > CFG.min_nose_mm


def test_real_face_live_at_one_meter_with_more_noise():
    result = check_depth(real_face_depth(distance=1.0, noise_mm=3.0), (370, 160, 66, 81),
                         landmarks(), FX, CFG)
    # khung nhỏ hơn ở 1 m: chỉ cần không bị coi là phẳng
    assert result.reason != "FLAT"


@pytest.mark.parametrize("depth", [
    flat_depth(),  # ảnh in thẳng
    flat_depth(tilt_u=0.002),  # nghiêng ngang ~40 độ
    flat_depth(tilt_v=0.0015),  # nghiêng dọc
])
def test_flat_photo_or_screen_is_spoof(depth):
    result = check_depth(depth, BOX, landmarks(), FX, CFG)
    assert not result.live
    assert result.reason == "FLAT"


def test_turned_face_with_one_cheek_off_the_face_is_still_live():
    depth = real_face_depth()
    u, _ = grid()
    depth[u < NOSE[0] - 0.15 * BOX[2]] = 2.0  # má bên trái lọt ra nền (mặt quay nghiêng)
    result = check_depth(depth, BOX, landmarks(), FX, CFG)
    assert result.nose_mm > CFG.min_nose_mm
    assert result.reason != "NO_NOSE"


def test_bent_photo_has_relief_but_no_nose():
    result = check_depth(flat_depth(bend_mm=25), BOX, landmarks(), FX, CFG)
    assert not result.live
    assert result.reason in ("FLAT", "NO_NOSE")
    assert result.nose_mm < CFG.min_nose_mm


def test_phone_screen_close_to_camera_has_wrong_physical_size():
    # mặt trên điện thoại cầm cách 35 cm: khung 110 px -> 0.09 m
    result = check_depth(real_face_depth(distance=0.33), BOX, landmarks(), FX, CFG)
    assert not result.live and result.reason == "BAD_SIZE"


def test_no_depth_and_distance_limits():
    assert check_depth(np.zeros((H, W), np.float32), BOX, landmarks(), FX, CFG).reason == "NO_DEPTH"
    assert check_depth(real_face_depth(distance=1.6), BOX, landmarks(), FX, CFG).reason == "TOO_FAR"
    assert check_depth(real_face_depth(distance=0.2), BOX, landmarks(), FX, CFG).reason == "TOO_CLOSE"


# ---------------------------------------------------------------- hồng ngoại + bỏ phiếu

def face_at(box, score=0.9) -> DetectedFace:
    return DetectedFace(box, landmarks(), score, np.zeros(15, np.float32))


def test_ir_face_must_be_near_and_same_size():
    assert ir_face_matches(BOX, [face_at((395, 165, 100, 125))], CFG)  # lệch vài chục px (khác camera)
    assert not ir_face_matches(BOX, [], CFG)  # màn hình: không thấy mặt trên IR
    assert not ir_face_matches(BOX, [face_at((20, 20, 110, 135))], CFG)  # mặt của người khác ở xa
    assert not ir_face_matches(BOX, [face_at((395, 165, 30, 35))], CFG)  # quá nhỏ
    assert not ir_face_matches(BOX, [face_at((395, 165, 100, 125), score=0.3)], CFG)


class FakeIr:
    def __init__(self, faces):
        self.faces = faces

    def detect(self, ir):
        return self.faces


def test_checker_combines_depth_and_ir():
    frame = Frame(np.zeros((H, W, 3), np.uint8), real_face_depth(), np.zeros((H, W), np.uint8), FX)
    face = face_at(BOX)
    with_ir = LivenessChecker(CFG, FakeIr([face_at((380, 162, 105, 130))]))
    assert with_ir.check(frame, face, with_ir.ir_faces(frame)).live
    screen = LivenessChecker(CFG, FakeIr([]))
    result = screen.check(frame, face, screen.ir_faces(frame))
    assert not result.live and result.reason == "NO_IR_FACE" and result.ir_face is False
    no_ir_cfg = LivenessChecker(LivenessConfig(use_ir=False), FakeIr([]))
    assert no_ir_cfg.ir_faces(frame) is None
    assert no_ir_cfg.check(frame, face, None).live


def test_voter_needs_majority_of_recent_frames():
    voter = LivenessVoter(window=8, min_live_votes=5)
    results = [voter.vote("p", True) for _ in range(5)]
    assert results == [False, False, False, False, True]
    for _ in range(4):
        voter.vote("p", False)
    assert not voter.vote("p", False)  # ảnh giả đưa vào thay người thật
    assert voter.spoof_ratio("p") > 0.5
    voter.forget_except(set())
    assert voter.spoof_ratio("p") == 0.0


def test_liveness_config_from_yaml_dict():
    cfg = LivenessConfig.from_dict({"mode": "ON", "use_ir": "false", "min_relief_mm": "5", "window": 10})
    assert cfg.mode == "on" and cfg.use_ir is False and cfg.min_relief_mm == 5.0 and cfg.window == 10


# ---------------------------------------------------------------- máy trạng thái đăng ký

def person(seed: int) -> np.ndarray:
    return normalize(np.random.default_rng(seed).normal(size=DIM))


_rng = np.random.default_rng(7)


def look(center: np.ndarray, noise: float = 0.035) -> np.ndarray:
    return normalize(center + _rng.normal(scale=noise, size=DIM))


def obs(embedding, yaw=0.0, pitch=0.0, sharpness=100.0) -> FaceObservation:
    return FaceObservation(face=None, embedding=normalize(embedding), sharpness=sharpness, yaw=yaw, pitch=pitch)


POSES = {"front": (0, 0), "left": (-25, 0), "right": (25, 0), "up": (0, -14), "down": (0, 14)}
LIVE = LivenessResult(True, "LIVE")
ECFG = EnrollConfig(samples_per_step=4, step_timeout_seconds=10, sample_interval_seconds=0.1)


def run_steps(session: EnrollmentSession, center: np.ndarray, t: float = 0.0, keys=None, liveness=LIVE) -> float:
    for key in keys or [s.key for s in session.steps]:
        yaw, pitch = POSES[key]
        for _ in range(session.cfg.samples_per_step):
            t += 0.2
            session.feed(obs(look(center), yaw + _rng.normal(), pitch + _rng.normal()), 1, 120, liveness, t)
    return t


def test_full_enrollment_succeeds():
    center = person(1)
    session = EnrollmentSession(ECFG)
    run_steps(session, center)
    assert session.state == "DONE"
    assert len(session.samples) == 5 * ECFG.samples_per_step
    result = finish_enrollment(session.samples, ECFG, FaceGallery(None), session.rejected, session.frames_seen)
    assert result.ok, result.message
    assert result.embeddings.shape[1] == DIM and result.yaw_range >= 40


def test_first_turn_accepts_either_side_then_opposite_side_is_required():
    """Ước lượng góc có thể ngược dấu trên camera thật: quay 'trái' đo ra dương vẫn phải được nhận."""
    center = person(2)
    session = EnrollmentSession(ECFG)
    t = run_steps(session, center, keys=["front"])
    left, right = session.steps[1], session.steps[2]
    assert session.arrow(left) == "left"
    for _ in range(ECFG.samples_per_step):  # bước "quay trái" nhưng góc đo được là +25
        t += 0.2
        session.feed(obs(look(center), yaw=25), 1, 120, LIVE, t)
    assert session.current_step.key == "right"
    assert session.sides["left"] == 1
    assert "NGƯỢC LẠI" in session.instruction(right) and session.arrow(right) is None
    t += 0.2
    session.feed(obs(look(center), yaw=25), 1, 120, LIVE, t)  # cùng phía lần nữa: không tính
    assert session.step_samples == [] and "NGƯỢC LẠI" in session.hint
    for _ in range(ECFG.samples_per_step):
        t += 0.2
        session.feed(obs(look(center), yaw=-25), 1, 120, LIVE, t)
    assert session.current_step.key == "up"


def test_turn_too_small_shows_angle_and_times_out_with_reason():
    center = person(2)
    session = EnrollmentSession(ECFG)
    t = run_steps(session, center, keys=["front"])
    t += 0.2
    session.feed(obs(look(center), yaw=-8), 1, 120, LIVE, t)
    assert "đang 8°" in session.hint and "cần 15°" in session.hint
    assert session.last_pose[0] == pytest.approx(-8, abs=3)
    for _ in range(80):
        t += 0.2
        session.feed(obs(look(center), yaw=-8), 1, 120, LIVE, t)
    assert session.state == "FAILED"
    assert "TRÁI" in session.failure and "tối đa" in session.failure


def test_expected_direction_keeps_arrows():
    session = EnrollmentSession(ECFG)
    run_steps(session, person(9), keys=["front", "left"])
    right = session.current_step
    assert session.sides["left"] == -1
    assert session.instruction(right) == right.instruction and session.arrow(right) == "right"


def test_optional_pitch_steps_are_skipped_on_timeout():
    center = person(3)
    session = EnrollmentSession(ECFG)
    t = run_steps(session, center, keys=["front", "left", "right"])
    assert session.current_step.key == "up"
    for _ in range(120):
        t += 0.2
        session.feed(obs(look(center)), 1, 120, LIVE, t)  # không ngẩng / cúi
    assert session.state == "DONE"
    assert session.skipped == ["up", "down"]
    assert finish_enrollment(session.samples, ECFG, FaceGallery(None)).ok


def test_pitch_required_makes_timeout_a_failure():
    cfg = EnrollConfig(samples_per_step=4, step_timeout_seconds=10, require_pitch=True)
    session = EnrollmentSession(cfg)
    t = run_steps(session, person(4), keys=["front", "left", "right"])
    for _ in range(80):
        t += 0.2
        session.feed(obs(look(person(4))), 1, 120, LIVE, t)
    assert session.state == "FAILED"


def test_bad_frames_are_rejected_with_reasons():
    center = person(5)
    session = EnrollmentSession(ECFG)
    session.feed(None, 0, 0, None, 0.1)
    session.feed(obs(look(center)), 2, 120, None, 0.2)
    session.feed(obs(look(center)), 1, 40, None, 0.3)
    session.feed(obs(look(center), sharpness=5), 1, 120, None, 0.4)
    assert session.rejected == {"no_face": 1, "several_faces": 1, "too_small": 1, "blurry": 1}
    assert session.samples == []
    session.feed(obs(look(center)), 1, 120, None, 0.5)  # liveness None = webcam, không kiểm tra
    assert len(session.samples) == 1


def test_photo_spoof_cancels_enrollment():
    session = EnrollmentSession(ECFG)
    flat = LivenessResult(False, "FLAT", relief_mm=1.0)
    t = 0.0
    for _ in range(ECFG.spoof_fail_frames):
        t += 0.05
        session.feed(obs(look(person(6))), 1, 120, flat, t)
    assert session.state == "FAILED"
    assert "giả mạo" in session.failure
    assert session.samples == []


def test_standing_too_far_only_asks_to_come_closer():
    session = EnrollmentSession(ECFG)
    far = LivenessResult(False, "TOO_FAR", distance=1.5)
    for i in range(ECFG.spoof_fail_frames + 5):
        session.feed(obs(look(person(7))), 1, 120, far, 0.05 * (i + 1))
    assert session.state == "RUNNING"
    assert "xa" in session.hint


def test_samples_are_spaced_in_time():
    session = EnrollmentSession(ECFG)
    for i in range(10):  # 10 khung trong 0.05 s
        session.feed(obs(look(person(8))), 1, 120, LIVE, 0.005 * i)
    assert len(session.samples) == 1


# ---------------------------------------------------------------- kiểm tra kết quả

def test_mixed_people_are_rejected():
    a, b = person(10), person(11)
    session = EnrollmentSession(ECFG)
    t = run_steps(session, a, keys=["front", "left"])
    run_steps(session, b, t, keys=["right", "up", "down"])  # người khác thế chỗ giữa chừng
    assert session.state == "DONE"
    result = finish_enrollment(session.samples, ECFG, FaceGallery(None))
    assert not result.ok and "nhất quán" in result.message


def test_already_registered_face_under_another_name_is_rejected():
    toan = person(12)
    gallery = FaceGallery(None)
    gallery.set_identity("local-toan", "Toàn", 1, np.vstack([look(toan) for _ in range(12)]))
    session = EnrollmentSession(ECFG)
    run_steps(session, toan)
    result = finish_enrollment(session.samples, ECFG, gallery)
    assert not result.ok and result.duplicate_of == "local-toan" and "Toàn" in result.message
    # đăng ký lại chính mình (ghi đè) thì không bị coi là trùng
    assert finish_enrollment(session.samples, ECFG, gallery, exclude_profile_id="local-toan").ok
    # người khác thì không trùng
    other = EnrollmentSession(ECFG)
    run_steps(other, person(13))
    assert finish_enrollment(other.samples, ECFG, gallery).ok


def test_find_duplicate_returns_best_match():
    a, b = person(14), person(15)
    gallery = FaceGallery(None)
    gallery.set_identity("a", "A", 1, np.vstack([look(a) for _ in range(8)]))
    gallery.set_identity("b", "B", 1, np.vstack([look(b) for _ in range(8)]))
    identity, score = find_duplicate(gallery, np.vstack([look(b) for _ in range(5)]), 0.5)
    assert identity.profile_id == "b" and score > 0.5
    assert find_duplicate(gallery, np.vstack([look(person(16)) for _ in range(5)]), 0.5) is None


def test_target_for_new_name_and_overwrite(tmp_path):
    gallery = FaceGallery(tmp_path)
    new = target_for(gallery, "  Lan  ")
    assert new.name == "Lan" and new.profile_id.startswith("local-") and new.version == 1
    gallery.set_identity(new.profile_id, "Lan", 1, np.vstack([look(person(17)) for _ in range(6)]))
    assert find_by_name(gallery, "lan").profile_id == new.profile_id
    again = target_for(gallery, "LAN", confirm=lambda _: "y")
    assert again.profile_id == new.profile_id and again.version == 2
    assert target_for(gallery, "Lan", confirm=lambda _: "") is None
    assert target_for(gallery, "   ") is None


# ---------------------------------------------------------------- hiệu năng: camera, chữ, phát hiện thu nhỏ

def test_grabber_returns_only_newest_frames():
    import threading
    import time as _time

    from app.perception.face.camera_source import LatestFrameGrabber

    counter = {"n": 0}

    def grab():
        _time.sleep(0.005)
        counter["n"] += 1
        return Frame(np.full((2, 2, 3), counter["n"] % 255, np.uint8))

    g = LatestFrameGrabber(grab)
    try:
        first = g.read(timeout=1)
        _time.sleep(0.1)  # xử lý chậm: camera đã gửi thêm nhiều khung
        second = g.read(timeout=1)
        assert first is not None and second is not None
        assert int(second.color[0, 0, 0]) - int(first.color[0, 0, 0]) > 5  # nhảy tới khung mới nhất, không xếp hàng
    finally:
        g.stop()
    stalled = LatestFrameGrabber(lambda: (_time.sleep(0.01), None)[1])
    try:
        assert stalled.read(timeout=0.2) is None  # camera không gửi khung -> không treo mãi
    finally:
        stalled.stop()


def test_realsense_profile_falls_back_on_usb2():
    from app.perception.face.camera_source import realsense_profiles

    assert realsense_profiles(848, 480, 30, "3.2")[0] == (848, 480, 30)
    assert realsense_profiles(848, 480, 30, "2.1")[0] == (640, 480, 15)
    assert (848, 480, 30) not in realsense_profiles(848, 480, 30, "2.1")


def test_put_text_sprite_cache_and_clipping():
    from app.perception.overlay import _sprite, put_text

    img = np.zeros((60, 200, 3), np.uint8)
    put_text(img, "Xin chào Toàn", (10, 40), (0, 255, 0), 0.6)
    assert img[:, :, 1].max() > 200  # chữ xanh đã được vẽ
    hits = _sprite.cache_info().hits
    put_text(img, "Xin chào Toàn", (10, 40), (0, 255, 0), 0.6)
    assert _sprite.cache_info().hits == hits + 1  # lần sau dùng lại
    put_text(img, "Mép ảnh", (-20, 5), (255, 255, 255), 0.6)  # lệch ra ngoài ảnh: không lỗi
    put_text(img, "Ngoài ảnh", (500, 500), (255, 255, 255), 0.6)
    put_text(img, "", (10, 10), (255, 255, 255), 0.6)


MODEL_DIR = __import__("app.config", fromlist=["PROJECT_ROOT"]).PROJECT_ROOT / "models"


@pytest.mark.skipif(not (MODEL_DIR / "face_detection_yunet_2023mar.onnx").exists(), reason="chưa tải model")
def test_downscaled_detection_maps_back_to_full_frame():
    import cv2

    from app.config import load_settings
    from app.perception.face import service as fs
    from app.perception.face.anti_spoof import IrFaceDetector
    from app.perception.face.local_face import detect_faces

    sample = __import__("pathlib").Path(__file__).parent / "data" / "face.jpg"
    if not sample.exists():
        pytest.skip("không có ảnh khuôn mặt mẫu tests/data/face.jpg")
    frame = np.zeros((480, 848, 3), np.uint8)
    frame[30:450, 214:634] = cv2.resize(cv2.imread(str(sample)), (420, 420))
    engine = fs.build_engine(load_settings())
    full = engine.detect(frame)[0]
    assert detect_faces(engine, frame, max_width=0)[0].box == full.box  # 0 = tắt (mặc định)
    small = detect_faces(engine, frame, max_width=640)[0]

    def iou(a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
        iy = max(0, min(ay + ah, by + bh) - max(ay, by))
        return ix * iy / float(aw * ah + bw * bh - ix * iy)

    assert iou(full.box, small.box) > 0.7  # toạ độ được nhân lại đúng về ảnh gốc
    ir = IrFaceDetector(fs.model_paths(load_settings())[0], 0.5, scale=0.5).detect(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    assert ir and iou(ir[0].box, full.box) > 0.6  # IR ở nửa kích thước, toạ độ theo ảnh gốc
