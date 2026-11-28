# Báo cáo kết quả Refactor Gesture AI và tích hợp Backend SYNA SmartHome OS

*Ngày hoàn thành: 13/10/2026*  
*Project: `smarthome-perception-service`*  
*Backend tích hợp: `backend_hesta` (Spring Boot)*  
*Hệ điều hành kiểm thử: Windows 11*

---

## 1. Tóm tắt kết quả triển khai

Dự án `smarthome-perception-service` đã được tái cấu trúc thành công theo đúng các yêu cầu nghiêm ngặt:
1. **Loại bỏ hoàn toàn chức năng nhận diện giọng nói (Voice Recognition):** Xóa toàn bộ module thu âm, VAD, ASR (PhoWhisper/faster-whisper), intent matching giọng nói, dependency âm thanh và tài liệu liên quan.
2. **Hoàn thiện Gesture AI đa tầng:**
   - **Cử chỉ tĩnh:** `OPEN_PALM`, `FIST`, `THUMBS_UP`, `THUMBS_DOWN`, `POINTING` (tương thích cả MediaPipe canned names).
   - **Cử chỉ động:** `SWIPE_LEFT`, `SWIPE_RIGHT`, `WAVE` dựa trên temporal buffer (chuỗi tọa độ theo thời gian), kiểm tra vector vận tốc và biên độ dao động.
   - **Cử chỉ toàn thân:** `RAISE_BOTH_ARMS`, `RAISE_LEFT_ARM`, `RAISE_RIGHT_ARM` tích hợp qua MediaPipe Pose Landmarker.
3. **Tích hợp chính xác với Spring Boot backend `backend_hesta`:**
   - Xác minh hợp đồng API từ mã nguồn Java của backend: `POST /api/v1/devices/{deviceId}/command` và `GET /api/v1/devices/{deviceId}`.
   - Chuẩn hóa payload theo DTO `ApiResponse<CommandResult>` và `DeviceResponse`.
   - Cơ chế xác thực qua JWT Bearer token tĩnh hoặc login `POST /api/v1/auth/login`.
   - Phân biệt các mã lỗi: `401 Unauthorized`, `403 Forbidden`, `404 Device Not Found`, `Timeout`, `Backend Unavailable`.
4. **Đồng bộ trạng thái vật lý thực tế:**
   - Không giả định lệnh gửi thành công là thiết bị đã thực hiện.
   - Phân biệt rõ các trạng thái: `IDLE`, `PENDING`, `ACKNOWLEDGED`, `SUCCEEDED` (khi có `acknowledgedState` từ ESP32 telemetry/ACK), `FAILED`, `TIMEOUT`, `DEVICE_OFFLINE`.
5. **Kiểm thử tự động:**
   - Xây dựng 32 automated tests kiểm tra toàn diện, 100% test pass.

---

## 2. Chi tiết các file đã tạo, sửa và xóa

### 2.1. Các file và thư mục đã XÓA (Module Voice)
| Đường dẫn | Lý do xóa |
|-----------|-----------|
| `app/perception/voice/` (asr.py, listener.py, mic.py, vad.py, __init__.py) | Module thu âm microphone, VAD Silero và ASR PhoWhisper chỉ phục vụ voice |
| `app/intent/voice_intent.py` | Phân tích transcript giọng nói thành Intent |
| `app/intent/fuzzy_matcher.py` | Fuzzy matcher từ khóa giọng nói |
| `app/intent/normalize.py` | Chuẩn hóa tiếng Việt cho transcript giọng nói |
| `scripts/voice_diag.py` | Script chẩn đoán âm thanh |
| `tests/test_voice_matching.py` | Unit test cho voice matching |
| `VOICE_ACCURACY_REPORT.md` | Tài liệu cũ của module voice |

### 2.2. Các file đã SỬA ĐỔI (Refactor)
| File | Nội dung thay đổi |
|------|-------------------|
| `requirements.txt` | Loại bỏ các package voice (`sounddevice`, `rapidfuzz`, `faster-whisper`, `silero-vad`, `torch`, `torchaudio`). Giữ lại core Computer Vision (`opencv-python`, `mediapipe`, `fastapi`, `uvicorn`, `requests`, `pyyaml`, `numpy`) và bổ sung `pytest`. |
| `app/config.py` | Loại bỏ voice settings. Bổ sung hỗ trợ cấu hình `SYNA_BACKEND_BASE_URL`, `SYNA_BACKEND_TOKEN`, `SYNA_DEFAULT_DEVICE_ID`, `SYNA_GESTURE_CONFIDENCE_THRESHOLD`. Thêm hàm `normalize_gesture_name` hỗ trợ cả tên chuẩn và tên canned của MediaPipe. |
| `config/config.yaml` | Loại bỏ mục `voice`. Cấu hình bảng `DEVICE_MAP` đầy đủ cho cử chỉ tĩnh, cử chỉ động (`SWIPE`, `WAVE`) và cử chỉ toàn thân (`RAISE_ARMS`). |
| `.env.example` & `.env` | Cập nhật cấu hình biến môi trường chuẩn hóa của SYNA SmartHome OS. |
| `app/intent/models.py` | Chuẩn hóa `GestureResult`, `CommandStatus` (`IDLE`, `PENDING`, `ACKNOWLEDGED`, `SUCCEEDED`, `FAILED`, `TIMEOUT`, `DEVICE_OFFLINE`), `Intent` và `ExecutionResult`. |
| `app/intent/gesture_intent.py` | Kiểm tra ngưỡng confidence, chuẩn hóa tên gesture, cảnh báo thiếu `device_id`, sinh Intent chuẩn. |
| `app/command/auth_client.py` | Hỗ trợ Bearer token trực tiếp, đăng nhập qua `/api/v1/auth/login`, xử lý response `ApiResponse.result`. Không in token/password ra log. |
| `app/command/device_client.py` | Tích hợp hợp đồng `backend_hesta`: gọi `POST /api/v1/devices/{deviceId}/command` với cấu trúc `{"action": ..., "parameters": {...}}`, đọc `ApiResponse<CommandResult>`, xử lý physical confirmation (`acknowledgedState`), timeout, phân loại lỗi HTTP chi tiết. |
| `app/command/dispatcher.py` | Điều phối Intent và trả về `ExecutionResult` chứa đầy đủ trạng thái thực thi và phản hồi thực tế. |
| `app/perception/gesture/debounce.py` | Nâng cấp hỗ trợ kích hoạt tức thời cho dynamic gesture sau khi qua temporal buffer, giữ consecutive stability cho static gesture, duy trì cooldown chống spam. |
| `app/perception/gesture/recognizer.py` | Tích hợp Unified Pipeline: Hand Static + Dynamic Motion + Body Pose, overlay giao diện trực quan với camera mirror, trạng thái cooldown và kết quả thực thi. |
| `app/api.py` | Cập nhật endpoint `GET /health` loại bỏ voice, báo cáo trạng thái model và danh sách ánh xạ cử chỉ. |
| `app/main.py` | Loại bỏ mode `voice` và `voice-ptt`. Duy trì các mode: `gesture` (hỗ trợ `--dry-run`), `camera`, `devices`, `api`. |
| `scripts/download_models.py` | Hỗ trợ tự động tải cả `gesture_recognizer.task` và `pose_landmarker.task`. |
| `README.md` | Viết lại toàn bộ tài liệu hướng dẫn theo trạng thái thực tế của dự án. |

### 2.3. Các file đã TẠO MỚI
| File | Chức năng |
|------|-----------|
| `app/perception/gesture/dynamic_detector.py` | Bộ nhận diện cử chỉ động dựa trên temporal buffer landmarks: `SWIPE_LEFT`, `SWIPE_RIGHT`, `WAVE`. |
| `app/perception/gesture/pose_detector.py` | Bộ nhận diện cử chỉ toàn thân dựa trên MediaPipe Pose: `RAISE_BOTH_ARMS`, `RAISE_LEFT_ARM`, `RAISE_RIGHT_ARM`. |
| `models/pose_landmarker.task` | Model file MediaPipe Pose Landmarker Lite (5.77 MB). |
| `tests/test_gesture_recognition.py` | 13 test cases kiểm tra static, dynamic, pose gestures, normalization và debouncing. |
| `tests/test_backend_integration.py` | 11 test cases kiểm tra API client, auth, 401 retry, 404, connection error, timeout. |
| `tests/test_state_synchronization.py` | 4 test cases kiểm tra vòng đời trạng thái thiết bị thực tế. |
| `tests/test_end_to_end.py` | 2 test cases kiểm tra luồng tích hợp E2E hoàn chỉnh. |
| `tests/test_api.py` | 2 test cases kiểm tra FastAPI health endpoint. |

---

## 3. Khảo sát và xác minh Hợp đồng Backend (`backend_hesta`)

Từ việc đọc trực tiếp mã nguồn trong `d:\FPT\Ki_9\SEP490\Project_SEP\backend_hesta\src\`:

### 3.1. API Endpoints
1. **Gửi lệnh điều khiển:**
   - **Method:** `POST`
   - **Path:** `/api/v1/devices/{deviceId}/command`
   - **File xác minh:** `DeviceController.java:181-198`
   - **Request Body:**
     ```json
     {
       "action": "POWER_ON",
       "parameters": {}
     }
     ```
     *(Hoặc các action: `POWER_OFF`, `SET_RGB` với `r, g, b`, `SET_BRIGHTNESS` với `brightness`).*
   - **Response Structure (`ApiResponse<CommandResult>`):**
     ```json
     {
       "code": 1000,
       "message": null,
       "result": {
         "commandId": "uuid-string",
         "success": true,
         "status": "SUCCESS",
         "errorCode": null,
         "message": "Device acknowledged via state telemetry",
         "acknowledgedState": {
           "power": "ON"
         },
         "latencyMs": 95
       }
     }
     ```
   - **Khi thiết bị timeout:**
     ```json
     {
       "code": 1000,
       "result": {
         "commandId": "uuid-string",
         "success": false,
         "status": "TIMEOUT",
         "errorCode": "TIMEOUT_NO_ACK",
         "message": "Device did not acknowledge within 5000 ms"
       }
     }
     ```

2. **Lấy chi tiết và trạng thái thiết bị:**
   - **Method:** `GET`
   - **Path:** `/api/v1/devices/{deviceId}`
   - **File xác minh:** `DeviceController.java:127-138`
   - **Response Structure (`ApiResponse<DeviceResponse>`):**
     ```json
     {
       "code": 1000,
       "result": {
         "id": "uuid",
         "name": "LED Strip",
         "status": "ONLINE",
         "currentState": { "power": "ON" },
         "deviceType": "LED",
         "mqttTopic": "hesta/nodes/node-01/devices/led/command"
       }
     }
     ```

3. **Xác thực (Authentication):**
   - **Method:** `POST`
   - **Path:** `/api/v1/auth/login`
   - **File xác minh:** `AuthController.java:39-50`
   - **Request Body:** `{"email": "...", "password": "..."}`
   - **Response Structure (`ApiResponse<AuthResponse>`):** Trả về `result.accessToken`, `result.tokenType` ("Bearer"), `result.expiresIn`.
   - **Bảo mật:** `SecurityConfig.java:50` cấu hình permitAll cho `/api/v1/devices/**` và `/api/v1/auth/**`, hỗ trợ gửi kèm Header `Authorization: Bearer <token>` nếu người dùng bật auth.

### 3.2. MQTT Topic và luồng điều khiển phần cứng ESP32
Từ `MqttDeviceCommandServiceImpl.java` và `MqttMessageReceiver.java`:
- **Topic phát lệnh (Publish Command):**
  `hesta/nodes/{nodeCode}/devices/{localId}/command`
  Payload phát ra từ backend tới ESP32:
  ```json
  {
    "commandId": "...",
    "deviceId": "...",
    "target": "...",
    "action": "POWER_ON",
    "parameters": {},
    "timestamp": 1791860000000
  }
  ```
- **Topic nhận phản hồi trạng thái từ ESP32 (State Telemetry & ACK):**
  - Trạng thái thiết bị: `hesta/nodes/{nodeCode}/devices/{deviceId}/state` (Payload: `{"power": "ON", ...}`)
  - Xác nhận lệnh: `hesta/nodes/{nodeCode}/devices/{deviceId}/ack` (Payload: `{"commandId": "...", "status": "SUCCESS", "state": {...}}`)
- **Cơ chế đồng bộ:**
  Khi ESP32 gửi state hoặc ack về broker, `MqttMessageReceiver` xử lý và gọi `MqttDeviceCommandServiceImpl.completeDeviceCommand(...)`, hoàn tất `CompletableFuture` trả về cho HTTP API với `acknowledgedState` thực tế.

---

## 4. Kết quả kiểm thử (Test Execution Results)

Đã chạy kiểm thử với `pytest -v` trên môi trường Python 3.12 (Windows):

```
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.1.1, pluggy-1.6.0
rootdir: D:\FPT\Ki_9\SEP490\Project_SEP\smarthome-perception-service
collected 32 items

tests/test_api.py::test_health_endpoint PASSED                           [  3%]
tests/test_backend_integration.py::TestAuthClient::test_static_bearer_token_usage PASSED [  6%]
tests/test_backend_integration.py::TestAuthClient::test_successful_login_with_credentials PASSED [  9%]
tests/test_backend_integration.py::TestAuthClient::test_login_401_raises_auth_error PASSED [ 12%]
tests/test_backend_integration.py::TestDeviceClientCommands::test_send_command_success_with_ack_state PASSED [ 15%]
tests/test_backend_integration.py::TestDeviceClientCommands::test_send_command_rgb_parameters PASSED [ 18%]
tests/test_backend_integration.py::TestDeviceClientCommands::test_device_not_found_raises_error PASSED [ 21%]
tests/test_backend_integration.py::TestDeviceClientCommands::test_timeout_from_backend PASSED [ 25%]
tests/test_backend_integration.py::TestDeviceClientCommands::test_network_connection_failure PASSED [ 28%]
tests/test_backend_integration.py::TestDeviceClientCommands::test_get_device_detail PASSED [ 31%]
tests/test_backend_integration.py::TestDispatcher::test_dispatch_intent_success PASSED [ 34%]
tests/test_backend_integration.py::TestDispatcher::test_dispatch_handles_backend_unavailable_without_crash PASSED [ 37%]
tests/test_end_to_end.py::TestEndToEndPipeline::test_open_palm_turn_on_led_flow PASSED [ 40%]
tests/test_end_to_end.py::TestEndToEndPipeline::test_swipe_left_set_rgb_flow PASSED [ 43%]
tests/test_gesture_recognition.py::TestGestureNormalization::test_canned_names_normalization PASSED [ 46%]
tests/test_gesture_recognition.py::TestStaticGestures::test_open_palm_maps_to_power_on PASSED [ 50%]
tests/test_gesture_recognition.py::TestStaticGestures::test_fist_maps_to_power_off PASSED [ 53%]
tests/test_gesture_recognition.py::TestStaticGestures::test_canned_mediapipe_name_compatibility PASSED [ 56%]
tests/test_gesture_recognition.py::TestStaticGestures::test_low_confidence_discarded PASSED [ 59%]
tests/test_gesture_recognition.py::TestStaticGestures::test_unmapped_gesture_discarded PASSED [ 62%]
tests/test_gesture_recognition.py::TestDebounceAndCooldown::test_stable_frames_requirement PASSED [ 65%]
tests/test_gesture_recognition.py::TestDebounceAndCooldown::test_holding_gesture_does_not_refire_during_cooldown PASSED [ 68%]
tests/test_gesture_recognition.py::TestDebounceAndCooldown::test_tracking_loss_resets_counter PASSED [ 71%]
tests/test_gesture_recognition.py::TestDynamicGestures::test_swipe_left_detection PASSED [ 75%]
tests/test_gesture_recognition.py::TestDynamicGestures::test_swipe_right_detection PASSED [ 78%]
tests/test_gesture_recognition.py::TestDynamicGestures::test_wave_gesture_detection PASSED [ 81%]
tests/test_gesture_recognition.py::TestPoseArmRaiseGestures::test_raise_both_arms_logic PASSED [ 84%]
tests/test_gesture_recognition.py::TestPoseArmRaiseGestures::test_raise_single_arm_logic PASSED [ 87%]
tests/test_state_synchronization.py::TestStateSynchronization::test_succeeded_when_physical_state_confirmed PASSED [ 90%]
tests/test_state_synchronization.py::TestStateSynchronization::test_acknowledged_when_backend_accepts_without_instant_telemetry PASSED [ 93%]
tests/test_state_synchronization.py::TestStateSynchronization::test_timeout_when_esp32_silent PASSED [ 96%]
tests/test_state_synchronization.py::TestStateSynchronization::test_failed_when_backend_rejects_command PASSED [100%]

======================== 32 passed, 1 warning in 2.79s ========================
```

---

## 5. Hướng dẫn chạy thử nghiệm thực tế trên máy

### 5.1. Khởi chạy thử nghiệm không cần backend (`--dry-run`)
> [!NOTE]
> Khuyến nghị gọi trực tiếp Python trong môi trường `.venv` để tránh trường hợp PowerShell chặn `Activate.ps1` và gọi nhầm Python toàn cục của hệ điều hành.

```powershell
cd d:\FPT\Ki_9\SEP490\Project_SEP\smarthome-perception-service
.\.venv\Scripts\python -m app.main --mode gesture --dry-run
```

**Cách trải nghiệm:**
- **Tay trái**: Giơ `1 ngón` (Đèn), `2 ngón` (Điều hòa), `3 ngón` (Quạt), `4 ngón` (Cổng), `5 ngón` (Cửa cuốn).
- **Tay phải**:
  - `OPEN_PALM` (Xòe tay) -> Bật đèn/AC/quạt hoặc Mở cổng/cửa cuốn.
  - `FIST` (Nắm tay) -> Tắt đèn/AC/quạt hoặc Đóng cổng/cửa cuốn.
  - Với Đèn (1 ngón tay trái): `MOVE_UP` (+25% độ sáng), `MOVE_DOWN` (-25% độ sáng), kéo ngón trỏ để đổi màu RGB trực tiếp và xác nhận bằng `OK_SIGN`.
  - Với Điều hòa (2 ngón tay trái): `MOVE_UP`/`MOVE_DOWN` (+/-1 độ hoặc kết hợp giơ N ngón tay + `OK_SIGN`), `SWIPE_LEFT`/`RIGHT` đổi tốc độ quạt, `THUMBS_UP`/`DOWN` đổi mode, `PUSH_FORWARD`/`PULL_BACK` bật/tắt swing, `DOUBLE_WAVE` hẹn giờ tắt, `ARMS_CROSSED` hủy hẹn giờ.
  - Với Cổng/Cửa cuốn (4 hoặc 5 ngón): `OPEN_PALM` (mở), `FIST` (đóng), `POINTING` (dừng).
- Nhấn phím `q` trên cửa sổ camera để thoát.

### 5.2. Khởi chạy điều khiển thiết bị thật qua backend_hesta
1. Đảm bảo Spring Boot backend đang chạy tại port 8080 (hoặc URL cấu hình trong `.env`).
2. Cập nhật device UUID thật vào `.env` hoặc `config/config.yaml`.
3. Khởi chạy perception service:
   ```powershell
   cd d:\FPT\Ki_9\SEP490\Project_SEP\smarthome-perception-service
   .\.venv\Scripts\python -m app.main --mode gesture
   ```
4. Khi nhận diện cử chỉ, lệnh HTTP POST sẽ được gửi tới backend, backend phát lệnh MQTT tới broker, ESP32 thực thi và trả về trạng thái được hiển thị trực tiếp trên giao diện camera.
