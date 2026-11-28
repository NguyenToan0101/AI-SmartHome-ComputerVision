import numpy as np

from app.perception.plate.anti_spoof import AntiSpoofSwitch, PlaneCheckConfig, check_plate_plane
from app.perception.plate.models import PlateBox

W, H, FX, CX, CY = 1280, 720, 640.0, 640.0, 360.0
BOX = PlateBox(580, 400, 700, 490, 0.9)  # biển ~120x90 px giữa khung
CFG = PlaneCheckConfig()


def plane_depth(dist: float = 1.5, tilt_x: float = 0.0, tilt_y: float = 0.0) -> np.ndarray:
    """Độ sâu (m) của một mặt phẳng qua điểm (0, 0, dist) với pháp tuyến (tilt_x, tilt_y, 1), camera lỗ kim."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    rx, ry = (u - CX) / FX, (v - CY) / FX
    return (dist / (tilt_x * rx + tilt_y * ry + 1.0)).astype(np.float32)


def real_bike(dist: float = 1.5) -> np.ndarray:
    """Biển phẳng gắn trên xe: đèn hậu nhô ra phía trên, bánh xe lùi vào phía dưới / hai bên."""
    d = np.full((H, W), 6.0, np.float32)  # tường ở xa
    d[BOX.y1:BOX.y2, BOX.x1:BOX.x2] = dist  # tấm biển
    d[BOX.y1 - 150:BOX.y1, BOX.x1 - 60:BOX.x2 + 60] = dist - 0.12  # đuôi xe / đèn hậu nhô ra 12 cm
    d[BOX.y1 - 40:BOX.y1, BOX.x1:BOX.x2] = dist - 0.01  # bát biển sát biển (gần như cùng mặt phẳng)
    d[BOX.y2:BOX.y2 + 60, BOX.x1 + 30:BOX.x2 - 30] = dist + 0.25  # bánh xe phía sau biển
    return d


def test_flat_photo_is_rejected():
    res = check_plate_plane(plane_depth(), BOX, CFG)
    assert not res.real and res.reason == "FLAT"
    assert res.offplane_ratio < 0.05


def test_tilted_photo_is_still_flat():
    # Ảnh / điện thoại cầm nghiêng mạnh: 1/z tuyến tính theo (u, v) nên vẫn khớp đúng mặt phẳng
    res = check_plate_plane(plane_depth(1.2, tilt_x=0.6, tilt_y=-0.4), BOX, CFG)
    assert res.reason == "FLAT", res


def test_real_bike_passes():
    res = check_plate_plane(real_bike(), BOX, CFG)
    assert res.real and res.reason == "REAL", res
    assert abs(res.distance - 1.5) < 0.01


def test_photo_in_front_of_far_wall_is_flat():
    # Ảnh (A4) cầm trước tường ở xa: tường bị bỏ (ngoài dải độ sâu), phần ảnh quanh biển vẫn phẳng
    d = np.full((H, W), 4.0, np.float32)
    d[BOX.y1 - 200:BOX.y2 + 80, BOX.x1 - 150:BOX.x2 + 150] = 1.0
    res = check_plate_plane(d, BOX, CFG)
    assert res.reason == "FLAT"


def test_no_depth_on_plate():
    d = real_bike()
    d[BOX.y1:BOX.y2, BOX.x1:BOX.x2] = 0.0  # màn hình bóng / quá gần: không đo được
    assert check_plate_plane(d, BOX, CFG).reason == "NO_DEPTH"


def test_plate_floating_with_nothing_around_has_no_context():
    d = np.zeros((H, W), np.float32)
    d[BOX.y1:BOX.y2, BOX.x1:BOX.x2] = 1.5
    res = check_plate_plane(d, BOX, CFG)
    assert not res.real and res.reason == "NO_CONTEXT"


def test_switch_persists_and_reloads(tmp_path):
    path = tmp_path / "settings.json"
    a = AntiSpoofSwitch(path, default=True)
    assert a.enabled
    b = AntiSpoofSwitch(path, default=True)
    a.set(False)
    assert not a.enabled
    assert b.reload() and not b.enabled  # cửa sổ kia thấy thay đổi
    assert not b.reload()  # không đổi nữa -> False
    assert not AntiSpoofSwitch(path, default=True).enabled  # file thắng giá trị mặc định


def test_garage_camera_follows_switch_in_auto():
    from app.perception.plate.garage import garage_camera_kind

    assert garage_camera_kind("auto", True) == "realsense"
    assert garage_camera_kind("auto", False) == "webcam"
    assert garage_camera_kind("webcam", True) == "webcam"  # cấu hình cố định: không đổi theo nút
    assert garage_camera_kind("realsense", False) == "realsense"


def test_launcher_device_lock_follows_switch():
    from app.launcher import source_key

    garage = {"mode": "garage", "camera": "auto", "index": 0}
    assert source_key(garage, True, garage_spoof_on=True) == "realsense"
    assert source_key(garage, True, garage_spoof_on=False) == "webcam:0"
    door = {"mode": "door", "camera": "auto", "index": 0}
    assert source_key(door, True, garage_spoof_on=False) == "realsense"  # camera khác không bị ảnh hưởng
