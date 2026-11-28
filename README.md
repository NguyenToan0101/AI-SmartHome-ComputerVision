# SYNA SmartHome OS — Perception Service (Gesture AI)

Dịch vụ nhận diện thị giác máy tính (**Computer Vision Gesture AI**) cho hệ sinh thái **SYNA SmartHome OS**. Dịch vụ thu nhận hình ảnh từ webcam/camera trên laptop Windows, nhận diện cử chỉ tĩnh (tay), cử chỉ động (chuỗi chuyển động thời gian) và cử chỉ toàn thân (tư thế cơ thể), sau đó ánh xạ thành lệnh điều khiển thiết bị thông qua backend Spring Boot `backend_hesta`, MQTT Broker trên Orange Pi 5 Plus và node điều khiển phần cứng ESP32.

Chức năng nhận diện giọng nói đã được **loại bỏ hoàn toàn** khỏi service này. Toàn bộ luồng điều khiển xuất phát từ camera/video.

---

## 1. Kiến trúc luồng điều khiển & tích hợp Backend

```
Camera (Laptop / USB Webcam)
   │
   ▼
### 1.1. Quy ước điều khiển 2 tay (Two-Hand Gesture AI)
Hệ thống tuân thủ nghiêm ngặt theo đặc tả tài liệu `Getsure AI.docx` và danh mục `SYNA_Gesture_AI_Catalog.docx`:

#### Bàn tay trái (Left Hand) — Chọn danh mục thiết bị điều khiển:
| Số ngón giơ lên | Thiết bị tương ứng | DeviceType | Ghi chú |
|---|---|---|---|
| **1 ngón** | Đèn chiếu sáng / LED RGB | `LIGHT` | Chọn đèn để chỉnh bật/tắt, độ sáng, đổi màu RGB |
| **2 ngón** | Điều hòa nhiệt độ | `AC` | Chọn AC để chỉnh nhiệt độ, tốc độ quạt, mode, swing, hẹn giờ |
| **3 ngón** | Quạt điện | `FAN` | Chọn quạt để bật / tắt |
| **4 ngón** | Cửa cuốn | `ROLLING_DOOR` | Chọn cửa cuốn để mở / đóng / dừng |
| **5 ngón** | Rèm | `CURTAIN` | Chọn rèm để mở / đóng / dừng (thay cho cổng trước đây) |

Máy bơm nước (`WATER_PUMP`) không còn cử chỉ chọn mặc định: gán cho nó một cử chỉ riêng trong app (mục "Chọn thiết bị cụ thể"), sau đó tay phải bật / tắt như bình thường.

#### Bàn tay phải (Right Hand) — Thực thi hành động theo thiết bị:
> [!IMPORTANT]
> - Đây là **cử chỉ mặc định, cố định** (không đổi được). Ngoài ra chủ nhà có thể thêm **phím tắt** riêng trong app SYNA (xem mục "Phím tắt cử chỉ").
> - **Bàn tay trái**: chỉ chọn thiết bị (1 ngón: Đèn, 2 ngón: Điều hòa, 3 ngón: Quạt, 4 ngón: Cửa cuốn, 5 ngón: Rèm). Nếu chỉ giơ tay trái, hệ thống chỉ đổi thiết bị đang chọn, không gửi lệnh.
> - **Bàn tay phải**: thực thi lệnh trên **thiết bị đang chọn**.
> - **Nhiều đèn**: khi đang chọn Đèn, tay phải `FINGER_GUN` (hình chữ L: ngón cái + ngón trỏ) chuyển sang đèn tiếp theo (hết danh sách thì quay về đèn đầu). Giữ nguyên cử chỉ thì cứ khoảng 2 giây chuyển thêm một đèn. Màn hình camera hiện danh sách đèn, đèn đang chọn nằm trong `[...]`. Hệ thống nhớ đèn vừa chọn cho lần giơ 1 ngón sau.
> - **Nhiều thiết bị cùng loại khác** (điều hòa, quạt, cửa cuốn, rèm): 2–5 ngón chọn **thiết bị mặc định** của loại đó (thiết bị được thêm vào nhà sớm nhất). Các thiết bị còn lại điều khiển qua phím tắt.
> - Các cử chỉ cánh tay (`RAISE_BOTH_ARMS`, `RAISE_LEFT_ARM`, `RAISE_RIGHT_ARM`) đã được **vô hiệu hóa** hoàn toàn để tránh nhận nhầm khi người dùng đưa 2 bàn tay lên điều khiển.

1. **Bật / Tắt chung**:
   - `OPEN_PALM` (Xòe bàn tay) hoặc `FOUR_FINGERS` (4 ngón tay): **Bật** thiết bị đã chọn (`TURN_ON` / `POWER_ON` / `SET_POWER: true`).
   - `FIST`, `THUMBS_UP`, hoặc `PINCH`: **Tắt** thiết bị đã chọn (`TURN_OFF` / `POWER_OFF` / `SET_POWER: false`).

2. **Khi chọn Đèn (Tay trái: 1 ngón)**:
   - Tay phải `FINGER_GUN` (hình chữ L): **Chuyển sang đèn tiếp theo**.
   - Tay phải `OPEN_PALM` hoặc `FOUR_FINGERS`: **Bật đèn**.
   - Tay phải `FIST` / `THUMBS_UP` / `PINCH`: **Tắt đèn**.
   - Tay phải `TWO_FINGERS` (giơ 2 ngón tay): **Kích hoạt chế độ tăng giảm độ sáng**.
   - Sau đó, `DRAW_LINE_UP_DOWN` (kéo ngón tay/ngón trỏ lên / xuống theo trục `y` hoặc vuốt `MOVE_UP`/`MOVE_DOWN`): **Tăng / giảm độ sáng theo thời gian thực (realtime)** (`y` từ 0.85 lên 0.15 tương ứng 0%..100%). Khi đưa dấu `OK_SIGN` thì **thoát ra khỏi chế độ chỉnh độ sáng**.
   - Tay phải `POINTING` (giơ 1 ngón trỏ): **Kích hoạt chế độ chỉnh màu (RGB)**.
   - Sau đó, `DRAW_LINE_LEFT_RIGHT` (kéo ngón trỏ sang trái / phải theo trục `x`): **Điều chỉnh màu RGB theo thời gian thực (realtime)**, gửi lệnh `SET_RGB` liên tục mượt mà. Khi đưa dấu `OK_SIGN` thì **thoát ra khỏi chế độ chọn màu**.

3. **Khi chọn Điều hòa (Tay trái: 2 ngón)**:
   - Tay phải `OPEN_PALM` hoặc `FOUR_FINGERS`: **Bật điều hòa**.
   - Tay phải `FIST` / `THUMBS_UP` / `PINCH`: **Tắt điều hòa**.
   - Tay phải `POINTING` hoặc `ONE_FINGER`: **Tăng nhiệt độ 1°C** (`TEMPERATURE_PLUS` / `SET_TEMPERATURE`, tối đa 30°C).
   - Tay phải `TWO_FINGERS` (giơ 2 ngón tay / `VICTORY`): **Giảm nhiệt độ 1°C** (`TEMPERATURE_MINUS` / `SET_TEMPERATURE`, tối thiểu 16°C).
   - Tay phải `THREE_FINGERS` (giơ 3 ngón tay): **Vào chế độ hẹn giờ tắt** (`TIMER_SETUP`). Đếm số ngón tay giơ lên (1, 2, ... 10h), sau đó xác nhận `OK_SIGN` để đặt giờ (`SET_TIMER`).
   - Tay phải `THUMBS_DOWN`: **Hủy chế độ hẹn giờ** (`CANCEL_TIMER`).
   - Tay phải `SHAKA` (cử chỉ ngón cái và ngón út giơ ra 🤙): **Bật / Tắt chế độ cánh vẫy gió (Swing toggle)** (`SET_SWING`).
   - Tay phải `SWIPE_RIGHT` / `SWIPE_LEFT`: Chỉnh tốc độ quạt gió AC (`SET_FAN`: `AUTO` → `LOW` → `MID` → `HIGH`).
   - Tay phải `CIRCLE_CW` (vẽ vòng tròn theo chiều kim đồng hồ): **Đổi chế độ tiếp theo** (`SET_MODE`: `AUTO` → `COOL` → `DRY` → `HEAT` → `AUTO`).
   - Tay phải `CIRCLE_CCW` (vẽ vòng tròn ngược chiều kim đồng hồ): **Đổi chế độ trước đó** (`SET_MODE`: `HEAT` → `DRY` → `COOL` → `AUTO`).

4. **Khi chọn Quạt (Tay trái: 3 ngón)**:
   - Tay phải `OPEN_PALM` hoặc `FOUR_FINGERS`: **Bật quạt** (`TURN_ON`).
   - Tay phải `FIST` / `THUMBS_UP` / `PINCH`: **Tắt quạt** (`TURN_OFF`).

5. **Khi chọn Rèm (Tay trái: 5 ngón)**:
   - Tay phải `OPEN_PALM` hoặc `FOUR_FINGERS`: **Mở rèm** (`OPEN`).
   - Tay phải `FIST` / `THUMBS_UP` / `PINCH`: **Đóng rèm** (`CLOSE`).
   - Tay phải `POINTING`: **Dừng rèm** (`STOP`).

6. **Khi chọn Cửa cuốn (Tay trái: 4 ngón)**:
   - Tay phải `OPEN_PALM` hoặc `FOUR_FINGERS`: **Mở cửa cuốn** (`OPEN`).
   - Tay phải `FIST` / `THUMBS_UP` / `PINCH`: **Đóng cửa cuốn** (`CLOSE`).
   - Tay phải `POINTING`: **Dừng cửa cuốn** (`STOP`).

7. **Khi chọn Máy bơm nước (bằng cử chỉ riêng gán trong app)**:
   - Tay phải `OPEN_PALM` hoặc `FOUR_FINGERS`: **Bật máy bơm nước** (`TURN_ON`).
   - Tay phải `FIST` / `THUMBS_UP` / `PINCH`: **Tắt máy bơm nước** (`TURN_OFF`).

---

## 2. Cấu trúc thư mục

```
smarthome-perception-service/
├── app/
│   ├── command/
│   │   ├── auth_client.py       # Xác thực JWT Bearer & login backend_hesta
│   │   ├── device_client.py     # Gọi API POST /api/v1/devices/{deviceId}/command & GET detail
│   │   └── dispatcher.py        # Điều phối Intent sang DeviceClient với vòng đời trạng thái
│   ├── intent/
│   │   ├── gesture_intent.py    # Ánh xạ GestureResult -> Intent theo DEVICE_MAP
│   │   └── models.py            # GestureResult, Intent, ExecutionResult, CommandStatus
│   ├── perception/
│   │   └── gesture/
│   │       ├── debounce.py          # Chống rung frame, temporal smoothing, cooldown
│   │       ├── dynamic_detector.py  # Nhận diện chuỗi frame: SWIPE_LEFT, SWIPE_RIGHT, WAVE
│   │       ├── pose_detector.py     # Tư thế cơ thể: hiện không có cử chỉ nào được bật (không chạy trong pipeline)
│   │       └── recognizer.py        # Pipeline hợp nhất + giao diện webcam OpenCV overlay
│   ├── api.py                   # FastAPI GET /health (metadata models, mappings)
│   ├── config.py                # Nạp .env, config.yaml và chuẩn hóa nhãn cử chỉ
│   └── main.py                  # Entrypoint: --mode gesture|camera|api|devices [--dry-run]
├── config/
│   └── config.yaml              # Cấu hình DEVICE_MAP, ngưỡng cử chỉ, tham số động & pose
├── models/
│   ├── gesture_recognizer.task  # MediaPipe Hand Gesture bundle
│   └── pose_landmarker.task     # MediaPipe Pose Landmarker bundle
├── scripts/
│   └── download_models.py       # Script tải model MediaPipe tự động
├── tests/
│   ├── test_api.py                  # Test FastAPI /health endpoint
│   ├── test_backend_integration.py  # Test HTTP client, 401/403, 404, timeout, auth
│   ├── test_gesture_recognition.py  # Test static, dynamic, pose gestures & debounce
│   ├── test_state_synchronization.py# Test vòng đời trạng thái thiết bị thực tế
│   └── test_end_to_end.py           # Test luồng tích hợp E2E
├── .env.example                 # Mẫu biến môi trường cho Windows
├── requirements.txt             # Danh sách dependencies đã dọn sạch voice
└── README.md
```

---

## 3. Cài đặt trên Windows (Python 3.12+)

### Bước 1: Tạo môi trường ảo và cài đặt thư viện
```powershell
cd smarthome-perception-service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Bước 2: Tải các model AI (MediaPipe)
```powershell
python scripts/download_models.py
```
Lệnh này sẽ tải 2 bundle chính vào thư mục `models/`:
- `models/gesture_recognizer.task` (~8.4 MB)
- `models/pose_landmarker.task` (~5.8 MB)

### Bước 3: Cấu hình môi trường (.env)
Sao chép `.env.example` thành `.env`:
```powershell
copy .env.example .env
```
Nội dung `.env`:
```ini
# Backend API URL (backend_hesta)
SYNA_BACKEND_BASE_URL=http://localhost:8080

# Xác thực: Token JWT hoặc tài khoản đăng nhập (để trống nếu backend permitAll / test)
SYNA_BACKEND_TOKEN=
BACKEND_EMAIL=
BACKEND_PASSWORD=

# UUID thiết bị mặc định (ví dụ LED Strip / Relay ESP32)
SYNA_DEFAULT_DEVICE_ID=f803473e-8f7f-4dcd-8001-5ce1fc2f4dc4

# Ngưỡng tin cậy nhận diện (0.0 - 1.0)
SYNA_GESTURE_CONFIDENCE_THRESHOLD=0.60

# Camera index (0: webcam laptop, 1/2: webcam USB ngoài)
CAMERA_INDEX=0

# Config file
CONFIG_FILE=config/config.yaml

# FastAPI bind
API_HOST=127.0.0.1
API_PORT=8090
```

---

## 4. Hướng dẫn khởi chạy các chế độ

### 4.1. Chế độ kiểm tra Camera
Kiểm tra webcam hoạt động, độ phân giải và quyền camera:
```powershell
python -m app.main --mode camera
```
*(Nhấn `q` trên cửa sổ camera để thoát).*

### 4.2. Chế độ nhận diện thử nghiệm không gửi lệnh (`--dry-run`)
Nhận diện cử chỉ trực tiếp từ webcam, hiển thị bounding box / landmarks và log ra console mà **không** gọi backend. An toàn tuyệt đối để demo và test cử chỉ:
```powershell
python -m app.main --mode gesture --dry-run
```

### 4.3. Chế độ hoạt động thực tế (Gesture AI -> backend_hesta)
Nhận diện cử chỉ và điều khiển thiết bị thật qua backend:
```powershell
python -m app.main --mode gesture
```
Khi giơ cử chỉ trước camera:
1. MediaPipe nhận diện cử chỉ (Static Hand, Dynamic Motion hoặc Body Pose).
2. Thanh đo ổn định (progress bar) hiển thị trên màn hình.
3. Khi đạt đủ `stable_frames`, lệnh được kích hoạt 1 lần duy nhất.
4. Cooldown timer đếm lùi để chống nhận diện lặp.
5. Lệnh điều khiển gửi tới `POST /api/v1/devices/{deviceId}/command`.
6. Trạng thái thực thi (`SUCCEEDED`, `ACKNOWLEDGED`, `TIMEOUT`) hiển thị trên cửa sổ camera và log console.

### 4.4. Chế độ kiểm tra thông tin thiết bị (`--mode devices`)
Truy vấn thông tin chi tiết và trạng thái hiện tại của thiết bị mục tiêu từ backend:
```powershell
python -m app.main --mode devices
```

### 4.5. Chế độ FastAPI Health Server
Chạy HTTP API phục vụ giám sát và kiểm tra trạng thái:
```powershell
python -m app.main --mode api
```
Kiểm tra tại: `http://127.0.0.1:8090/health`

---

## 5. Bảng ánh xạ cử chỉ mục tiêu (DEVICE_MAP)

Được cấu hình trong `config/config.yaml`:

| Cử chỉ (Gesture) | Loại cử chỉ | Hành động mặc định | Mô tả |
|------------------|-------------|-------------------|-------|
| `OPEN_PALM` | Tĩnh (Bàn tay) | `POWER_ON` | Mở bàn tay để bật đèn/thiết bị |
| `FIST` | Tĩnh (Bàn tay) | `POWER_OFF` | Nắm tay để tắt đèn/thiết bị |
| `THUMBS_UP` | Tĩnh (Bàn tay) | `POWER_ON` | Giơ ngón cái lên |
| `THUMBS_DOWN` | Tĩnh (Bàn tay) | `POWER_OFF` | Hạ ngón cái xuống |
| `POINTING` | Tĩnh (Bàn tay) | `SET_BRIGHTNESS` (75%) | Chỉ ngón trỏ |
| `SWIPE_LEFT` | Động (Chuỗi frame) | `SET_RGB` (Red) | Vuốt tay nhanh sang trái |
| `SWIPE_RIGHT` | Động (Chuỗi frame) | `SET_RGB` (Green) | Vuốt tay nhanh sang phải |
| `WAVE` | Động (Chuỗi frame) | `POWER_ON` | Vẫy tay qua lại (dao động ngang) |
| `RAISE_BOTH_ARMS`| Toàn thân (Pose) | `POWER_ON` | Giơ cả 2 tay lên cao qua vai |
| `RAISE_LEFT_ARM` | Toàn thân (Pose) | `POWER_OFF` | Giơ tay trái qua vai |
| `RAISE_RIGHT_ARM`| Toàn thân (Pose) | `POWER_ON` | Giơ tay phải qua vai |

---

## 6. Chạy bộ kiểm thử (Testing)

Dịch vụ đi kèm 32 automated tests kiểm tra toàn diện:
- Nhận diện cử chỉ tĩnh, động (swipe/wave) và tư thế cơ thể.
- Ngưỡng tin cậy (confidence threshold) và chống rung/lặp (debouncing).
- Tích hợp API `backend_hesta`: format DTO `ApiResponse<CommandResult>`, xử lý 401/403, 404, 500, timeout.
- Vòng đời đồng bộ trạng thái thực tế.
- Tích hợp End-to-end.

Chạy toàn bộ test suite:
```powershell
pytest -v
```

---

## 7. Giới hạn và lưu ý vận hành

1. **Điều kiện ánh sáng:** MediaPipe Hand hoạt động tối ưu trong điều kiện ánh sáng phòng thông thường. Thiếu sáng mạnh có thể làm giảm confidence.
2. **Khoảng cách camera:**
   - Cử chỉ tay: Khoảng cách lý tưởng từ 0.5m đến 2.0m từ webcam.
   - Không còn cử chỉ tư thế cơ thể nào (model pose không chạy).
3. **Độ ổn định nhận diện** (`config/config.yaml`, mục `gesture`):
   - Đếm ngón tay dùng ngưỡng **tương đối theo kích thước bàn tay** (cổ tay → khớp ngón giữa), nên tay ở xa camera vẫn nhận đúng 5 ngón / 4 ngón.
     Ngón cái được tính là "mở" khi không gập ngang lòng bàn tay (4 ngón = ngón cái gập vào lòng bàn tay).
   - Tay trái / tay phải lấy theo **handedness của MediaPipe** (`handedness: mediapipe`), không theo vị trí trên màn hình,
     nên tay phải vuốt qua giữa khung hình vẫn là tay phải. Đặt `handedness: position` để dùng cách cũ (nửa trái / nửa phải khung hình).
     Trên khung hình đã lật gương, nhãn "Left"/"Right" của MediaPipe ngược với tay thật của người dùng, nên mặc định được đảo lại
     (`swap_handedness: true`). Nếu tay trái/phải vẫn bị ngược (ví dụ camera đã tự lật gương), đặt `swap_handedness: false`.
   - Chọn thiết bị bằng tay trái phải thấy cùng một cử chỉ ở `left_hand_votes` trong `left_hand_window` khung hình gần nhất (mặc định 5/7).
   - Cử chỉ tĩnh chịu được 2 khung hình đọc sai liên tiếp mà không bị đếm lại từ đầu.
   - Vuốt: có thể vuốt liên tiếp sau `dynamic_cooldown_seconds` (mặc định 0.8 s); động tác đưa tay về sau khi vuốt không bị tính là vuốt ngược lại.
     Sau một cú vuốt, cử chỉ tĩnh (ví dụ xòe tay) bị chặn trong `cooldown_seconds` để bàn tay đang xòe khi kết thúc cú vuốt không bật đèn.
   - Màn hình camera có dòng chẩn đoán `Tay trai: <đọc được> -> <sau khi lọc> | Tay phai: <đọc được>`.
4. **Phần cứng thật:** Khi điều khiển thiết bị thật, đảm bảo `backend_hesta`, MQTT Broker và node ESP32 đang chạy và kết nối cùng mạng WiFi/LAN. Khi chưa có phần cứng, sử dụng cờ `--dry-run` để test logic nhận diện.

---

## Danh mục cử chỉ & phím tắt cử chỉ (Gesture Shortcuts)

Danh mục đầy đủ nằm ở `app/intent/catalog.py` (nguồn: MediaPipe canned, HaGRID v2, Jester, SYNA catalog).
Cử chỉ mặc định (`DEFAULT_BINDINGS`) là bảng ở mục 1.1 và **không đổi được**.

| Nhóm | Cử chỉ |
|---|---|
| Tĩnh 1 tay (tay phải hoặc tay trái) | `OPEN_PALM`, `FIST`, `THUMBS_UP`, `THUMBS_DOWN`, `THUMB_LEFT`, `THUMB_RIGHT`, `POINTING`, `TWO_FINGERS`, `THREE_FINGERS`, `FOUR_FINGERS`, `PINKY_UP`, `SHAKA`, `ROCK`, `ILOVEYOU`, `FINGER_GUN`, `PINCH` |
| Động 1 tay (tay phải) | `SWIPE_LEFT`, `SWIPE_RIGHT`, `MOVE_UP`, `MOVE_DOWN`, `PUSH_FORWARD`, `PULL_BACK`, `WAVE`, `DOUBLE_WAVE`, `CIRCLE_CW`, `CIRCLE_CCW` |
| Hai tay | `HAND_HEART` (tĩnh), `HANDS_APART`, `HANDS_TOGETHER` (động) |
| Kết hợp hai tay | một cử chỉ tĩnh tay trái + một cử chỉ tĩnh tay phải giữ cùng lúc, ví dụ `FIST+PINKY_UP` |
| Hệ thống (không gán được) | `OK_SIGN` (xác nhận / thoát chế độ chỉnh độ sáng, màu, hẹn giờ) |

### Phím tắt cử chỉ

Chủ nhà gán cử chỉ riêng trong app SYNA (**Hồ sơ → Cài đặt → Cử chỉ điều khiển**):

| Mục trong app | Hành động | Ý nghĩa |
|---|---|---|
| Chọn thiết bị cụ thể | `SELECT_DEVICE` | Chọn một thiết bị **chưa có cử chỉ mặc định** (ví dụ quạt thứ 2), sau đó tay phải điều khiển như bình thường |
| Chạy kịch bản | `RUN_SCENE` | Chạy kịch bản (`POST /homes/{homeId}/scenes/{id}/execute`) |
| Nhóm thiết bị | `GROUP_ON` / `GROUP_OFF` | Bật / tắt nhóm thiết bị (`POST /device-groups/{id}/command`) |

Khóa phím tắt: `RIGHT:<CỬ_CHỈ>`, `LEFT:<CỬ_CHỈ>`, `BOTH:<CỬ_CHỈ_HAI_TAY>`, `COMBO:<TRÁI>+<PHẢI>`.
Quy tắc khi lưu (giống nhau ở backend và service này):
- Không dùng cử chỉ đang có trong cử chỉ mặc định (`DEFAULT_GESTURE_KEYS`: tay trái 1–5 ngón, mọi cử chỉ tay phải của bảng mặc định, `MOVE_UP`/`MOVE_DOWN` của chế độ độ sáng), kể cả khi nằm trong cử chỉ kết hợp, và không dùng cử chỉ hệ thống.
- Tay trái chỉ có cử chỉ tĩnh; cử chỉ động một tay chỉ dùng tay phải; cử chỉ kết hợp chỉ ghép hai cử chỉ tĩnh.
- Mỗi cử chỉ một phím tắt, mỗi đối tượng (thiết bị / kịch bản / bật nhóm / tắt nhóm) một cử chỉ. Cử chỉ của một tay đã nằm trong cử chỉ kết hợp thì không dùng riêng được nữa.

Lệnh "chọn thiết bị" của tay trái có hiệu lực ngay khi giơ tay. Các phím tắt khác (và mọi cử chỉ tay phải, hai tay, kết hợp) phải giữ ổn định vài khung hình và có thời gian chờ (cooldown).

API cục bộ (`python -m app.main --mode api`):

| Method | Endpoint | Mô tả |
|---|---|---|
| GET | `/gestures/catalog` | Cử chỉ, cử chỉ mặc định, `defaultGestureKeys`, hành động dùng cho phím tắt |
| GET | `/gestures/shortcuts` | Phím tắt hiện tại |
| PUT | `/gestures/shortcuts` | Thay toàn bộ, body `{"LEFT:ROCK": {"action": "SELECT_DEVICE", "target": "<id>"}}`; lỗi trả về 422 |
| DELETE | `/gestures/shortcuts` | Xóa mọi phím tắt |

Phím tắt được lưu vào `config/gesture_bindings.user.yaml` (đổi bằng `gesture.bindings_file` hoặc biến môi trường `GESTURE_BINDINGS_FILE`).
Vòng lặp nhận diện tự nạp lại file khoảng mỗi 1 giây, nên không cần khởi động lại.

### Danh sách thiết bị

Khi bật đồng bộ (`GESTURE_HOME_ID`), danh sách thiết bị lấy từ `GET /api/v1/homes/{homeId}/gesture-targets` (loại thiết bị của backend được quy về Đèn/Điều hòa/Quạt/Cửa cuốn/Rèm/Bơm; `GATE` được coi là rèm)
và được lưu đệm ở `config/gesture_devices.cache.json`. Backend đánh dấu `defaultDevice`: mọi đèn, và thiết bị được thêm sớm nhất của điều hòa / quạt / cửa cuốn / rèm (máy bơm không có thiết bị mặc định).
Không bật đồng bộ thì dùng như cũ: mỗi loại một thiết bị từ `.env` (`DEVICE_ID_LIGHT`, …, `DEVICE_ID_ROLLING_DOOR`, `DEVICE_ID_CURTAIN`; `DEVICE_ID_GATE` cũ vẫn được dùng cho rèm).
HUD hiển thị cử chỉ chọn thiết bị của tay trái (kèm phím tắt tay trái), thiết bị đang điều khiển và danh sách đèn.

### Đồng bộ với app SYNA (backend_hesta)

Phím tắt được lưu theo từng nhà ở backend (`GET/PUT/DELETE /api/v1/homes/{homeId}/gesture-shortcuts`, chỉ chủ nhà được sửa).
Đặt `GESTURE_HOME_ID=<homeId>` trong `.env` thì `--mode gesture` sẽ lấy phím tắt và danh sách thiết bị từ backend mỗi `GESTURE_BINDINGS_SYNC_SECONDS` giây (mặc định 10 giây)
và ghi phím tắt vào `config/gesture_bindings.user.yaml`. File này cũng là bộ nhớ đệm khi backend mất kết nối. Khi đã bật đồng bộ, backend là nguồn dữ liệu chính,
nên các thay đổi qua API cục bộ (`PUT /gestures/shortcuts`) sẽ bị ghi đè ở lần đồng bộ tiếp theo.

Danh mục cử chỉ có ở cả 2 nơi: `app/intent/catalog.py` và `backend_hesta/.../service/GestureCatalog.java`. `tests/test_catalog_sync.py` sẽ báo lỗi nếu hai bên lệch nhau.

---

## Face AI — nhận diện khuôn mặt mở cửa chính

Người dùng đăng ký khuôn mặt trong app SYNA (**Hồ sơ → Cài đặt → Vân tay & khuôn mặt → Thêm khuôn mặt**):
app quay video ~12 giây (nhìn thẳng, quay trái, quay phải, ngẩng, cúi) và tải lên `backend_hesta`.
Dịch vụ này tự tải video về, **tự học** khuôn mặt và mở cửa chính khi nhận ra người đó trước camera.

```
App SYNA ──video──> backend_hesta ──(GET face-profiles / sample)──> Face AI (dịch vụ này)
                         ^                                              │ học: YuNet + SFace
                         │   PUT .../training (TRAINED / FAILED)        │
                         └── POST /homes/{id}/face-recognitions <───────┘ nhận diện ở camera
                                   │
                                   └─ MQTT {"action":"OPEN","autoCloseSeconds":5} -> ESP32 cửa chính
```

| Bước | Cách làm |
|---|---|
| Phát hiện mặt | YuNet (`cv2.FaceDetectorYN`) — hộp + 5 điểm mốc |
| Đặc trưng | SFace (`cv2.FaceRecognizerSF`) — vector 128 chiều của mặt đã căn chỉnh |
| Học từ video | Lấy 8 khung/giây, bỏ khung mờ / mặt nhỏ / nhiều người, loại mẫu ngoại lai, chọn mẫu nét nhất theo từng góc mặt (yaw/pitch), kiểm tra đã quay đủ góc |
| Ngưỡng riêng | Mỗi người một ngưỡng, tự hiệu chỉnh theo người giống nhất trong nhà (anh em giống nhau → ngưỡng chặt hơn) |
| Mở cửa | Cùng 1 người, điểm ≥ `unlock_threshold`, liên tục `stable_frames` khung hình, cooldown 15 s |
| Tự học | Khi nhận ra rất chắc chắn mà gương mặt "khác" mẫu cũ (ánh sáng, kính, tóc…) → thêm vào bộ nhớ thích nghi (tối đa 30 mẫu, xóa khi quay video mới) |
| Người lạ | Mặt không khớp ai trong 25 khung → báo backend (`UNKNOWN_PERSON`, ghi lịch sử) — điểm mở rộng cho cảnh báo |

Chạy:
```powershell
python scripts/download_models.py          # tải thêm 2 model ONNX (YuNet 0.2 MB, SFace 37 MB)
# .env: BACKEND_EMAIL/BACKEND_PASSWORD của CHỦ NHÀ, FACE_HOME_ID=<id nhà> (bỏ trống = GESTURE_HOME_ID)
python -m app.main --mode face-train       # chỉ học các khuôn mặt đang chờ rồi thoát (không cần camera)
python -m app.main --mode face             # camera + nhận diện + mở cửa (q để thoát)
python -m app.main --mode face --dry-run   # nhận diện nhưng KHÔNG mở cửa
```
Cấu hình ở mục `face:` của `config/config.yaml`. Đặc trưng đã học lưu ở `data/faces/<homeId>/` (chỉ vector, không lưu ảnh).
Chế độ `face` dùng camera riêng; không chạy đồng thời `gesture` trên cùng một webcam.

Giới hạn hiện tại: chưa có chống giả mạo (ảnh / video trên màn hình có thể đánh lừa camera thường) — nên kết hợp vân tay
hoặc camera hồng ngoại / độ sâu cho cửa chính. Sự kiện `BiometricAccessEvent` ở backend là điểm mở rộng cho:
phát hiện người lạ / bất thường trong nhà, tự bật thiết bị khi một người về, cấu hình theo thói quen từng người.
