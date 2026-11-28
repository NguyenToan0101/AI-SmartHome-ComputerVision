# Hướng dẫn: Trung tâm camera Hesta và kế hoạch tích hợp vào app

File này ghi lại **toàn bộ những gì đã làm** cho 5 camera:

* phòng khách,
* Garage,
* phòng con,
* cửa chính,
* TV.

Nội dung gồm: cách chạy, code nằm ở đâu, dữ liệu lưu thế nào, và **kế hoạch tích hợp vào app SYNA** (Flutter), backend `backend_hesta` (Spring Boot) và web `frontend_hesta` (React).

> **Cách dùng file này để nhờ Claude tích hợp:** mở một phiên mới, gửi file này kèm một câu lệnh mẫu ở **mục 8**. Ví dụ:
>
> *"Đọc HUONG_DAN_TICH_HOP_APP.md rồi làm Giai đoạn 2 (Garage) — lên plan đợi tôi duyệt."*

---

## 1. Tổng quan

| Nút / camera | Model | Kết quả | Chế độ chạy |
|---|---|---|---|
| **Camera phòng khách** | Nhận diện cử chỉ (MediaPipe Gesture + Pose) | Điều khiển đèn, quạt, điều hoà, rèm… bằng tay | `--mode gesture` (đã có từ trước) |
| **Camera cửa chính** | Nhận diện khuôn mặt (YuNet + SFace), chống giả mạo bằng độ sâu và hồng ngoại của D455 | Nhận ra người nhà thì **mở cửa chính** | `--mode door` |
| **Camera phòng con** | Nhận diện khuôn mặt, như cửa chính + **sách / vở** (RF-DETR, lớp "book") | **Đếm thời gian học**: chỉ tính khi camera thấy mặt con **và** có sách vở trước mặt con (ngồi ở bàn mà chơi điện thoại / ngồi không thì không tính). Phụ huynh **quy đổi** ra giờ xem TV hoặc chơi máy tính. **Hết giờ thì tự tắt** TV hoặc máy tính | `--mode study` + tab "Phòng con" trong cửa sổ trung tâm |
| **Camera Garage** | Nhận diện biển số (YOLOv9 phát hiện biển + OCR đọc ký tự, hỗ trợ biển Việt Nam cả 1 dòng và 2 dòng) | Xe trong danh sách thì **tự mở cửa garage** | `--mode garage` |
| **Camera giám sát** | Nhận diện **TV** + TV đang bật, **laptop / PC** (màn hình + bàn phím / chuột) và **người** (RF-DETR, lớp "tv", "laptop", "keyboard", "mouse", "person", không cần khuôn mặt) | Bật **"Giám sát con chơi game, xem TV"** thì mới đếm: con **xem TV** hoặc **ngồi trước máy tính** liên tục quá số phút phụ huynh đặt thì **báo phụ huynh**; phụ huynh **tắt máy tính / TV từ xa** (cửa sổ trung tâm, sau này qua app; máy tính cần agent - `KE_HOACH_AGENT_WINDOWS.md`) | `--mode tv` + tab "Giám sát con" trong cửa sổ trung tâm, nút / phím G trên cửa sổ camera, API `/monitor/*` |

* Mỗi camera chạy thành **một tiến trình riêng**, các model không gộp với nhau.
* Cửa sổ trung tâm (`launcher.py`) chỉ bật/tắt các tiến trình, quản lý dữ liệu và hẹn giờ tắt thiết bị.
* Một camera vật lý chỉ mở được bởi một tiến trình tại một thời điểm. Nếu hai nút dùng chung một camera, bấm nút này thì nút kia tự dừng.

Ví dụ quy đổi đúng như yêu cầu: con học **10 phút**, phụ huynh đặt tỉ lệ **2 phút học = 1 phút chơi**, con được **5 phút** xem TV. Hết 5 phút, chương trình **gửi lệnh tắt TV**.

---

## 2. Cách chạy (hiện tại, chưa cần app)

### 2.1. Mở cửa sổ trung tâm

Dùng **cmd**:

```bat
cd /d D:\FPT\Ki_9\SEP490\Project_SEP\smarthome-perception-service
.venv\Scripts\python.exe launcher.py
```

Hoặc dùng PowerShell: `.\.venv\Scripts\python.exe launcher.py`

Lần đầu trên máy mới thì cài thư viện và tải model trước. Ở máy hiện tại đã cài và tải sẵn, không cần chạy lại.

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\download_models.py
```

### 2.2. Các bước dùng lần đầu

1. **Tab "Khuôn mặt"**: bấm **Đăng ký khuôn mặt mới** và nhập tên (ví dụ tên của con, của bố mẹ). Cửa sổ camera mở ra và hướng dẫn: nhìn thẳng, quay trái, quay phải. Nếu thất bại, chương trình tự đăng ký lại.
2. **Tab "Garage"**: nhập biển số và tên chủ xe, rồi bấm **Thêm**. Ví dụ `30A-123.45`. Biển 2 dòng thì nhập liền, ví dụ `29B1-123.45`.
3. **Tab "Phòng con"**: chọn con trong ô **Con**. Camera phòng con chỉ đếm giờ của con được chọn ở đây. Đặt camera sao cho thấy **cả mặt con lẫn mặt bàn học**: chỉ khi có sách / vở trên bàn trước mặt con mới tính giờ học (khung sách vở hiện màu xanh; màu xám là sách ở chỗ khác như giá sách, không tính).
4. **Tab "TV"**: chọn người (ví dụ con), đánh dấu **Theo dõi**, đặt **"Xem liên tục quá 30 phút"**, rồi bấm **Lưu cài đặt**.
5. Bấm **nút camera** để bật. Bấm lại nút đó, hoặc bấm `Q` trên cửa sổ camera, để dừng.
6. Đánh dấu **"Chạy thử (không gửi lệnh tới thiết bị)"** khi muốn thử mà không mở cửa hay tắt TV thật.

### 2.3. Quy đổi và giờ chơi (tab "Phòng con")

* Bốn số lớn trên tab: **Hôm nay đã học**, **Tổng đã học**, **Chưa quy đổi**, **Giờ chơi còn**.
* **Quy đổi:** đặt tỉ lệ `X phút học = Y phút chơi`, để trống ô số phút (hoặc nhập số phút muốn đổi), rồi bấm **Quy đổi**.
* **Giờ chơi:** chọn **TV** hoặc **Máy tính** rồi bấm **Bắt đầu giờ chơi**. Nếu có đánh dấu, chương trình gửi lệnh bật thiết bị. Màn hình hiện đồng hồ đếm ngược. Còn 60 giây thì kêu bíp và ghi nhật ký. Hết giờ thì **gửi lệnh tắt**.
* **Dừng sớm:** tắt thiết bị ngay, phần thời gian chưa dùng được trả lại số dư.
* **Mã PIN phụ huynh** (`home.parent_pin` hoặc biến `PARENT_PIN`): nếu đặt, chương trình hỏi PIN khi quy đổi, bắt đầu hoặc dừng giờ chơi.
* **Hẹn giờ tắt nằm trong cửa sổ trung tâm.** Muốn tắt thiết bị đúng giờ thì phải để cửa sổ mở. Nếu đóng cửa sổ rồi mở lại sau khi đã quá giờ, lệnh tắt được gửi ngay. Khi tích hợp vào app, việc hẹn giờ chuyển sang backend (xem mục 6).

### 2.4. Giám sát con chơi game, xem TV (tab "Giám sát con")

* **Chỉ đếm khi bật chế độ "Giám sát con chơi game, xem TV"** (trước đây là "Ra khỏi nhà"), bằng một trong bốn cách (luôn khớp nhau qua `data/tv/monitor.json`; số phút đã đặt ở `data/tv/away.json` cũ được tự chuyển sang):
  1. nút **"Bật giám sát" / "Tắt giám sát"** ở tab "Giám sát con" của cửa sổ trung tâm (Camera giám sát chưa chạy thì tự bật; tắt giám sát có hỏi mã PIN nếu đã đặt);
  2. nút **"BẬT GIÁM SÁT (G)"** ở góc phải trên cửa sổ Camera giám sát (bấm chuột);
  3. **phím G** trên cửa sổ Camera giám sát;
  4. app: `PUT /monitor/settings` với `{"active": true}` (xem mục 6.6).

  Bật chế độ thì đếm từ 0 (đang xem / đang chơi từ trước chỉ tính từ lúc bật). Tắt thì dừng đếm.
* **Đếm riêng 2 hoạt động, mỗi hoạt động một giới hạn:**
  * **Xem TV = có người + TV đang bật** (cách đặt `tv_in_view`, mặc định):
    1. **Thấy TV và TV đang bật.** RF-DETR nano (COCO, lớp "tv") tìm TV; TV bật khi màn hình sáng so với xung quanh **hoặc** hình trên màn hình đang thay đổi (cảnh phim tối vẫn tính là bật).
    2. **Có người trong phòng.** Cùng model, lớp "person", trong cùng một lần chạy (luồng nền khoảng 1 lần/giây). **Không cần nhận diện khuôn mặt**: quay lưng, nằm, ngồi nghiêng vẫn nhận ra. Người nằm trong màn hình TV / máy tính (nhân vật trong phim, game, video call) và hình người quá nhỏ (ảnh treo tường) bị bỏ qua.
  * **Chơi máy tính = có người NGỒI TRƯỚC laptop / PC** (`home.tv.watch_computer: true`):
    1. **Laptop:** lớp "laptop".
    2. **PC:** COCO gộp màn hình máy tính vào lớp "tv", nên hộp "tv" có **bàn phím / chuột** (lớp "keyboard" / "mouse") ngay bên dưới được coi là **màn hình PC**, không phải TV. Đã thấy bàn phím một lần thì vẫn nhớ là PC dù sau đó tay che bàn phím.
    3. **Ngồi trước máy:** hộp người chạm vùng quanh máy tính (`computer_near`). Mỗi người chỉ tính cho một máy (máy gần nhất). Không xét màn hình máy tính bật / tắt vì camera thường chỉ thấy lưng laptop / màn hình. Người ngồi che máy tính dưới `computer_hold_seconds` (10 giây) vẫn coi là còn máy.
* **Báo phụ huynh khi quá số phút đã đặt.** Ví dụ đặt máy tính 30 phút: con ngồi trước máy liên tục 30 phút thì báo. Rời đi / TV tắt dưới **15 giây** (`home.tv.grace_seconds`) vẫn tính là liên tục; dưới 30 giây (đi ngang qua) không tính.

  | Cài đặt | Ví dụ | Ý nghĩa |
  |---|---|---|
  | **Báo khi con xem TV liên tục quá** | 60 phút | Đổi ở tab "Giám sát con" (có hỏi mã PIN nếu đã đặt), phím **+ / -** trên cửa sổ camera, hoặc app |
  | **Báo khi con ngồi máy tính liên tục quá** | 30 phút | Như trên, phím **] / [** trên cửa sổ camera |
  | **Nhắc lại mỗi** | 10 phút | Vẫn tiếp tục thì báo lại sau mỗi 10 phút. 0 = mỗi lượt chỉ báo 1 lần |

* **Phụ huynh tắt máy tính / TV từ xa:** gửi lệnh `POWER_OFF` tới `home.devices.computer` / `home.devices.tv` qua backend (cần điền id thiết bị; chạy thử thì chỉ ghi log; **máy tính cần cài agent** nhận lệnh tắt - `KE_HOACH_AGENT_WINDOWS.md` ở thư mục gốc dự án), bằng:
  1. nút **"Tắt máy tính ngay"** trên cửa sổ cảnh báo (cảnh báo xem TV thì là "Tắt tv ngay");
  2. nút **"Tắt máy tính" / "Tắt TV"** ở khung "Tắt từ xa" của tab "Giám sát con" (lúc nào cũng dùng được);
  3. app: `POST /monitor/devices/computer/power-off` (xem mục 6.6).
* **Đổi cài đặt có hiệu lực ngay**, không cần bật lại camera.
* **Màn hình camera:** khung TV (xanh = bật, xám = tắt), khung laptop / PC (tím = có người ngồi, xám = không ai dùng), khung từng người, trạng thái "ĐANG GIÁM SÁT" / "KHÔNG GIÁM SÁT", 2 thanh tiến độ `TV: 12:30 / 60 phút`, `Máy tính: 25:00 / 30 phút` dưới nút.
* **Báo cáo hiện tại** (chưa có app):
  1. **Thông báo Windows** ở góc phải màn hình, có tiếng (qua PowerShell có sẵn, không cài thêm gì);
  2. **cửa sổ cảnh báo** bật lên trên cùng của cửa sổ trung tâm, kèm tiếng bíp và nút tắt thiết bị, được thêm vào danh sách "Báo cáo đã gửi";
  3. dòng **"ĐÃ BÁO PHỤ HUYNH: …"** trên màn hình camera;
  4. lưu vào `data/tv/alerts.jsonl` (đọc qua `GET /monitor/alerts`). Đây là chỗ nối sang app (mục 6.6).
* **Cách đặt camera** (`home.tv.placement`). Muốn giám sát máy tính thì đặt camera **nhìn chéo từ bên cạnh**, thấy cả người lẫn máy và bàn phím (nhìn thẳng sau lưng thì người che mất màn hình):

  | Giá trị | Cách đặt | Điều kiện tính giờ xem TV |
  |---|---|---|
  | `tv_in_view` (mặc định) | Camera **thấy cả TV và chỗ ngồi xem** (vd góc tường chéo phòng) | Có người + TV bật |
  | `camera_on_tv` | Camera gắn **ngay trên hoặc dưới TV**, không thấy TV | Có người là tính. Chưa biết TV bật hay tắt; sau này có thể lấy trạng thái TV từ backend. Máy tính vẫn nhận diện bình thường |

### 2.5. Chạy từng camera bằng lệnh (không cần cửa sổ)

```bat
.venv\Scripts\python.exe -m app.main --mode gesture                       :: phòng khách
.venv\Scripts\python.exe -m app.main --mode door   --dry-run              :: cửa chính (chạy thử)
.venv\Scripts\python.exe -m app.main --mode study  --child "Bin"          :: phòng con
.venv\Scripts\python.exe -m app.main --mode garage --camera webcam --camera-index 1
.venv\Scripts\python.exe -m app.main --mode tv                            :: Camera giám sát (TV + máy tính)
.venv\Scripts\python.exe -m app.main --mode face-local --name "Bin"       :: đăng ký khuôn mặt
.venv\Scripts\python.exe -m app.main --mode devices                       :: xem id thiết bị trong nhà
```

### 2.6. Cấu hình (`config/config.yaml`, mục `home:`)

| Khoá | Ý nghĩa |
|---|---|
| `home.cameras.<nút>` | `camera: webcam \| realsense \| auto` và `index` (số thứ tự webcam). Có 5 nút: `living_room`, `garage`, `kid_room`, `front_door`, `tv_room`. Mặc định cả 5 dùng camera số 0 (máy chỉ có 1 camera) |
| `home.devices.main_door.id` | Id thiết bị cửa chính (lệnh `OPEN`). Env: `MAIN_DOOR_DEVICE_ID` |
| `home.devices.garage_door.id` | Id cửa garage (lệnh `OPEN`). Env: `GARAGE_DEVICE_ID` |
| `home.devices.tv.id`, `home.devices.computer.id` | Id TV và máy tính (lệnh `POWER_ON` / `POWER_OFF`). Env: `TV_DEVICE_ID`, `COMPUTER_DEVICE_ID` |
| `home.parent_pin` | Mã PIN phụ huynh. Để trống thì không hỏi |
| `home.door.cooldown_seconds` | Cùng một người không mở cửa lại trong N giây |
| `home.study.*` | Các mục sau: `grace_seconds` (mặt khuất ngắn hơn N giây vẫn tính là học), `min_session_seconds` (ngồi ≥ N giây mới tính), tỉ lệ mặc định, `warn_before_seconds`; `require_book` (bắt buộc có sách vở trước mặt, `false` = chỉ cần thấy mặt), `book_detect_conf`, `book_hold_seconds` (tay che sách < N giây vẫn tính), `book_max_dx_faces` / `book_max_below_faces` / `book_min_width_faces` / `book_max_behind_m` (thế nào là "trước mặt con") |
| `home.tv.*` | `placement` (`tv_in_view` / `camera_on_tv`), `default_alert_minutes` (số phút báo cáo trước khi đặt lần đầu, 30), `person_detect_conf` / `person_min_height` / `person_max_in_tv` (nhận diện người, bỏ người trong phim), `screen_on_ratio` / `screen_motion` (ngưỡng nhận biết TV bật), `grace_seconds` (người rời khung hình / TV tắt ngắn hơn N giây vẫn tính là liên tục, mặc định 15), `min_session_seconds` (có người ≥ N giây mới tính), `windows_notification` (bật/tắt thông báo Windows), `default_computer_alert_minutes`, `watch_computer` / `computer_detect_conf` / `keyboard_detect_conf` / `computer_hold_seconds` / `computer_near` (giám sát laptop / PC). Trạng thái giám sát và số phút lưu ở `data/tv/monitor.json` |
| `home.garage.*` | Các mục sau: ngưỡng phát hiện biển, kích thước biển tối thiểu, độ tin cậy ký tự, bỏ phiếu (`window`, `min_votes`), `open_cooldown_seconds`, `max_edit_distance`, `roi` |

> **Id thiết bị để trống thì chương trình chỉ ghi log, không gửi lệnh.** Đây là mặc định an toàn, tránh mở nhầm thiết bị. Lấy id bằng `--mode devices` rồi điền vào. Chưa tự đặt mặc định vì trong `config.yaml` id `GATE` / `ROLLING_DOOR` hiện đang được dùng cho **rèm**.

Lệnh được gửi qua `POST /api/v1/devices/{deviceId}/command` của backend_hesta, dùng `BACKEND_EMAIL` / `BACKEND_PASSWORD` trong `.env`, giống chế độ cử chỉ.

---

## 3. Code nằm ở đâu (`smarthome-perception-service/`)

| File | Nội dung |
|---|---|
| `launcher.py`, `app/launcher.py` | Cửa sổ trung tâm (tkinter). Gồm: 5 nút camera; quản lý tiến trình (dừng nhẹ nhàng bằng CTRL_BREAK, quá thời gian thì kill); các tab Nhật ký / Khuôn mặt / Phòng con / Garage / Giám sát con; hẹn giờ tắt thiết bị; cửa sổ cảnh báo xem TV / chơi máy tính (có nút tắt từ xa); tự dò lại D455 mỗi 5 giây |
| `app/main.py` | Các mode `gesture`, `door`, `study`, `garage`, `tv`, `face-local`, … và các tham số `--child`, `--camera-index`, `--enroll-only`, `--yes`, `--dry-run` |
| `app/command/home_actions.py` | `HomeActions`: mở cửa chính, mở cửa garage, bật/tắt TV hoặc máy tính. Chạy thử hoặc chưa có id thì chỉ ghi log |
| `app/perception/face/local_face.py` | Đăng ký khuôn mặt (có hướng dẫn, đăng ký lại khi thất bại) và nhận diện. Dùng chung cho cửa chính và phòng con |
| `app/perception/face/anti_spoof.py`, `camera_source.py` | Chống giả mạo bằng độ sâu và hồng ngoại của D455; nguồn camera (webcam hoặc RealSense) |
| `app/perception/face/door.py` | Camera cửa chính: nhận ra người nhà thì mở cửa |
| `app/study/tracker.py` | `StudyTracker` (đếm giờ học, chịu được mặt khuất ngắn) và `StudyLog` (`data/study/study_log.json`) |
| `app/study/rewards.py` | `RewardStore`: quy đổi, số dư giờ chơi, lượt chơi, cảnh báo, hết giờ (`data/study/rewards.json`) |
| `app/study/scene.py` | Phòng con: `BookWatcher` (tìm sách vở ở luồng nền, dùng chung model RF-DETR của Camera giám sát với lớp "book"), `book_in_front` (sách vở có nằm trên bàn trước mặt con không: thấp hơn cằm, gần theo chiều ngang, đủ lớn, có độ sâu D455 thì không ở sau lưng con) |
| `app/study/mode.py` | Camera phòng con: nhận diện khuôn mặt + sách vở, đếm giờ học, hiện trạng thái trên màn hình |
| `app/perception/plate/models.py` | `PlateDetector` (YOLOv9-tiny ONNX) và `PlateOCR` (ONNX đa quốc gia có Việt Nam), chạy bằng onnxruntime |
| `app/perception/plate/vn_plate.py` | Biển số Việt Nam: chuẩn hoá, sửa ký tự dễ nhầm theo vị trí (O↔0, B↔8, I↔1…), kiểm tra định dạng, hiển thị `30A-123.45` |
| `app/perception/plate/garage.py` | Camera Garage: bỏ phiếu nhiều khung hình, danh sách được phép (`data/garage/plates.json`), nhật ký xe (`data/garage/events.jsonl`), mở cửa |
| `app/tv/watch.py` | Camera giám sát: `MonitorSettings` / `MonitorMode` (chế độ "Giám sát con chơi game, xem TV" + số phút TV / máy tính, dùng chung giữa cửa sổ trung tâm, camera và API), `WatchAlerter` (khi nào báo, nhắc lại, theo từng hoạt động), đọc/ghi báo cáo và trạng thái |
| `app/tv/scene.py` | Camera giám sát: `TvDetector` (RF-DETR ONNX, `detect_many` tìm TV + máy tính + người trong 1 lần chạy), `TvTracker` (giữ vị trí TV ổn định), `ScreenMonitor` (TV bật/tắt), `split_monitors` (hộp "tv" có bàn phím / chuột = màn hình PC), `ComputerTracker`, `person_at_computer` / `assign_users` (ai ngồi trước máy nào), `filter_people` (bỏ người trong phim / trên màn hình / quá nhỏ), `TvWatcher` (luồng nền) |
| `app/tv/mode.py` | Camera giám sát: vòng lặp camera (nút / phím G, phím + / - và ] / [), `ActivityCounter` (đếm riêng xem TV / ngồi máy tính khi đang giám sát; dùng lại `StudyTracker`), gửi báo cáo |
| `app/notify.py` | Gửi thông báo cho phụ huynh. Hiện là thông báo Windows; sau này thêm kênh gửi lên backend / app |
| `app/perception/overlay.py` | Vẽ chữ tiếng Việt có dấu lên hình camera (vẽ một lần rồi dùng lại) |
| `tests/test_plate.py`, `tests/test_study.py`, `tests/test_face_local.py`, `tests/test_tv.py`, `tests/test_tv_scene.py` | Test, chạy được không cần camera. Toàn bộ dự án có **295 test pass** |

### Model nhận diện biển số

* **Phát hiện biển:** `models/plate_detector_yolov9t_384.onnx`, là YOLOv9-tiny 384×384 của *open-image-models* (MIT).
* **Đọc ký tự:** `models/plate_ocr_cct_s_v2_global.onnx` + `.yaml`, là CCT-S v2 "global" của *fast-plate-ocr* (MIT). Model đọc 10 ô ký tự, tập ký tự gồm 0-9 và A-Z, nhận ra khoảng 65 nước **có Việt Nam**, đọc được cả biển 2 dòng.
* **Cách chạy:** dùng thẳng onnxruntime. **Không** cài gói `fast-alpr`, vì gói đó kéo theo `opencv-python-headless` làm hỏng cửa sổ camera.
* **Đã kiểm tra:** trên ảnh biển số Việt Nam vẽ giả lập, OCR đọc đúng `30A12345`, `29B112345` (2 dòng) và `51G67890` (vuông 2 dòng). Bộ phát hiện tìm đúng biển 1 dòng trong cảnh.
* **Biển vuông ở xa:** bộ phát hiện cần biển đủ lớn. Khi không thấy biển, chương trình thử lần lượt các vùng cắt nhỏ hơn. Ngoài ra có thể đặt `home.garage.roi` để chỉ xét vùng xe đỗ.
* **Chưa thử với camera và xe thật.**

### Chống nhầm và chống giả mạo

* **Cửa chính và phòng con:**
  * phải khớp liên tiếp 5 khung hình;
  * có ngưỡng riêng cho từng người;
  * dùng D455 thì ảnh in, ảnh hoặc video trên màn hình không qua được. Với phòng con, điều này nghĩa là **không thể để ảnh trước camera để "học hộ"**.
* **Garage:**
  * cùng một biển số phải đọc được ≥ 4 trong 12 khung hình gần nhất, mỗi ký tự có độ tin cậy ≥ 0,55, và đúng định dạng biển Việt Nam;
  * mặc định phải **khớp hoàn toàn** với danh sách (`max_edit_distance: 0`);
  * mỗi xe chỉ mở cửa 1 lần trong 60 giây.

---

## 4. Dữ liệu đang lưu (sẽ chuyển lên backend khi tích hợp)

| File | Ai ghi | Nội dung |
|---|---|---|
| `data/faces/local/<id>.npz` | Đăng ký khuôn mặt | Đặc trưng 128 chiều (không lưu ảnh), tên, ngưỡng riêng, mẫu tự học |
| `data/study/study_log.json` | Chỉ camera phòng con | `{children: {<profileId>: {name, total_seconds, days: {"2026-11-23": giây}, updated_at}}}` |
| `data/study/rewards.json` | Chỉ cửa sổ trung tâm | `{children: {<profileId>: {name, converted_study_seconds, reward_seconds, conversions: [...]}}, sessions: [{id, profile_id, device, seconds, start, end, status: running\|done\|stopped, warned, off_ok, off_message}]}` |
| `data/garage/plates.json` | Cửa sổ trung tâm | `{plates: [{plate: "30A12345", owner, note}]}`. Camera Garage tự đọc lại file mỗi 2 giây |
| `data/garage/events.jsonl` | Camera Garage | Mỗi dòng một lần xác nhận biển số: `{time, plate, owner, allowed, opened, message}` |
| `data/tv/monitor.json` | Cửa sổ trung tâm, Camera giám sát (nút / phím G / + - / ] [) và API `/monitor/settings` | `{active, since, alert_minutes, repeat_minutes, computer_alert_minutes}`. Bên kia tự đọc lại khi file đổi. Thay cho `data/tv/away.json` cũ (tự chuyển số phút sang) |
| `data/tv/watch_log.json` | Camera giám sát | Tổng giờ xem TV (khoá `tv_room`) / ngồi máy tính (khoá `computer`) khi đang giám sát, theo ngày, cùng định dạng `study_log.json` |
| `data/tv/live.json` | Camera giám sát (mỗi giây) | `{updated_at, active, since, alert_minutes, computer_alert_minutes, people, tv: ON\|OFF\|NO_TV\|CAMERA_ON_TV, watching, counting, continuous_seconds, today_seconds, computers: [{kind: laptop\|pc, users}], computer_in_use, computer_counting, computer_continuous_seconds, computer_today_seconds}` |
| `data/tv/alerts.jsonl` | Camera giám sát | Mỗi dòng một báo cáo: `{time, type: "TV_WATCH_TIME"\|"COMPUTER_USE_TIME", kind: "MONITOR_CONTINUOUS", device: "tv"\|"computer", actions: ["POWER_OFF"], people, threshold_minutes, watched_seconds, message}` |

* Mỗi file chỉ có **một nơi ghi**, để tránh hai tiến trình cùng ghi đè lên nhau.
* Thư mục `data/study/`, `data/garage/`, `data/tv/` và `data/faces/` đã có trong `.gitignore`.

---

## 5. Hiện trạng backend có thể tận dụng

| Đã có trong backend_hesta | Dùng cho |
|---|---|
| `BiometricController`: `/homes/{homeId}/face-profiles` (đăng ký bằng video từ app, huấn luyện), `POST /homes/{homeId}/face-recognitions` (báo nhận diện, backend quyết định mở cửa và ghi nhật ký) | **Cửa chính.** `--mode face` cũ đã dùng luồng này; `--mode door` mới đang dùng gallery trên máy |
| `DoorController` `/devices/{id}/door/open`, `GateController` `/devices/{id}/gate/open` | Mở cửa chính và cửa garage |
| `ParentalGuardianController` `/homes/{homeId}/guardian-rules`. Entity `ParentalGuardianRule` gồm `targetDevice`, `cameraDevice`, `allowedDurationMinutes`, `warningMinutesBefore`, `sessionStartedAt/ExpiresAt`, `autoLockout`, cùng các API `extend`, `unlock`, `logs` | **Giờ chơi.** Đã có sẵn khái niệm giới hạn thời gian dùng thiết bị và tự khoá, nên mở rộng thành "giờ chơi do học mà có" |
| `GestureShortcutController` | Cử chỉ phòng khách (đã đồng bộ phím tắt từ app) |
| `NotificationController` | Cảnh báo: sắp hết giờ chơi, **xem TV / chơi máy tính quá giờ** (kèm nút tắt máy tính), giả mạo khuôn mặt, biển số lạ |

---

## 6. Kế hoạch tích hợp vào app

### 6.0. Đã làm: app Hesta gọi thẳng perception service (chưa qua backend)

Bước đệm trước khi đưa dữ liệu lên backend: app Hesta (Flutter, thư mục `syna/`) có màn hình **Camera AI**
(tab **Camera** trên sidebar, route `/camera`; các màn quản lý ở `/camera/monitor`, `/camera/study`, `/camera/garage`, `/camera/faces`) gọi thẳng FastAPI của perception service. Dữ liệu vẫn là các file
`data/*` dùng chung với cửa sổ trung tâm.

**Chạy:**

```bat
cd /d D:\FPT\Ki_9\SEP490\Project_SEP\smarthome-perception-service
.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000
adb reverse tcp:8000 tcp:8000        :: tablet / điện thoại cắm USB
```

App mặc định gọi `http://127.0.0.1:8000` (`PERCEPTION_API_BASE_URL` trong `syna/config/development.json`;
đổi được trong app ở nút máy chủ góc phải màn hình Camera AI). Dùng qua Wi-Fi thì chạy uvicorn với
`--host 0.0.0.0` và nhập IP máy tính vào app (API chưa có đăng nhập, chỉ dùng trong mạng nhà).

| Màn hình app | API perception | Việc |
|---|---|---|
| **Camera** (tab trên sidebar) | `GET /cameras`, `POST /cameras/{key}/start` (`{child, dryRun}`), `POST /cameras/{key}/stop`, `POST /cameras/stop-all`, `GET /cameras/{key}?log=80` | 5 camera: bật / tắt từ app, nguồn (webcam số mấy / D455), trạng thái, nhật ký tiến trình. Hai camera dùng chung 1 camera vật lý thì bật cái này tự dừng cái kia. Nút "Chạy thử" = `--dry-run` |
| **Giám sát con** | `/monitor/*` (mục 6.6) | Bật / tắt giám sát (tự bật Camera giám sát), số phút TV / máy tính / nhắc lại, trạng thái trực tiếp, báo cáo, tắt TV / máy tính |
| **Học tập của con** | `GET /study`, `POST /study/children/{id}/convert`, `POST /study/children/{id}/play`, `POST /study/sessions/{id}/stop` | Giờ học hôm nay / tổng / chưa quy đổi / giờ chơi còn, biểu đồ 7 ngày, quy đổi X:Y, bắt đầu giờ chơi (TV / máy tính) có đếm ngược, dừng sớm, lịch sử. Có `parent_pin` thì app hỏi PIN (header `X-Parent-Pin`) |
| **Garage** | `GET /garage`, `POST /garage/plates`, `DELETE /garage/plates/{plate}`, `PUT /garage/settings` (`{antiSpoof}`), `GET /garage/events` | Thêm / xoá biển số, bật / tắt chống giả mạo, lịch sử xe (đã mở cửa / được phép / xe lạ / nghi giả mạo) |
| **Khuôn mặt** | `GET /faces`, `POST /faces/enroll` (`{name, camera, overwrite}`), `DELETE /faces/{id}` | Danh sách người nhà, đăng ký mới / đăng ký lại (cửa sổ camera mở trên máy tính), xoá |

* **Hình camera chạy trong app** (tab Camera của app): `GET /cameras/{key}/stream` (MJPEG) và
  `GET /cameras/{key}/snapshot` (JPEG). Camera đang chạy AI thì phát đúng hình mà chế độ đó vẽ (khung nhận diện,
  chữ trạng thái): `app/live_frames.py` bọc `cv2.imshow` trong tiến trình AI (biến `PERCEPTION_LIVE_KEY` do hub
  đặt) và ghi `data/live/<camera>.jpg` ~10 hình/giây. Chưa bật AI thì API tự mở camera để xem trực tiếp, tự đóng
  khi không ai xem 8 giây và nhường camera ngay khi bật AI. `PERCEPTION_HEADLESS=1` = không mở cửa sổ OpenCV trên
  máy tính (chỉ xem trong app).
* **Nút trong app thay phím trên cửa sổ camera:** `POST /cameras/{key}/key` (`{"key": "a"}`); danh sách nút của
  từng chế độ ở trường `actions` (cửa chính / phòng con: D = độ sâu/IR; garage: A = chống giả mạo; giám sát: G,
  + -, ] [). Tiến trình AI bật từ app có `PERCEPTION_APP_UI=1`: không ghi hướng dẫn phím ("Q: thoát", "A: tắt"...)
  lên hình, `cv2.waitKey` nhận thêm phím từ file `data/live/<camera>.keys`. Q = nút tắt AI của app.
* **Loading khi tải model:** trường `ready` của camera = đã có file `data/live/<camera>.ready` (tiến trình AI phát
  ≥ 5 khung hình trong ≥ 1 giây, tức là đã qua màn hình chờ mở camera). App hiện hiệu ứng loading tới lúc đó.
* **Hẹn giờ tắt giờ chơi chạy trong API** (luồng nền 2 giây/lần, `PERCEPTION_PLAY_SCHEDULER=0` để tắt): giờ chơi bắt
  đầu từ app vẫn tắt đúng giờ khi không mở cửa sổ trung tâm. `RewardStore` tự đọc lại `rewards.json` khi tiến trình
  khác vừa ghi, nên mở cả cửa sổ trung tâm lẫn API không ghi đè nhau.
* **Chỉ dùng một nơi để bật / tắt camera** (app hoặc cửa sổ trung tâm): hai nơi quản lý tiến trình riêng.
* Code: `app/hub.py` (`CameraHub`), `app/api.py`; test `tests/test_api_hub.py`. App: `syna/lib/features/camera_ai/`.
* Cấu hình camera hiện tại: webcam số 0 = phòng khách (cử chỉ), RealSense D455 = cửa chính (và các nút `auto` khác).

### 6.1. Kiến trúc đích

```
 Camera ── perception service (máy tính tại nhà, Python)
              │  REST (JWT tài khoản máy / edge node)
              ▼
         backend_hesta (Spring Boot + DB + MQTT tới thiết bị)
              │  REST + realtime (WebSocket/push)
              ▼
     App SYNA (Flutter)  ·  Web frontend_hesta (React)
```

Hai nguyên tắc:

1. **Backend là nơi quyết định và lưu dữ liệu**, gồm: mở cửa hay không, số dư giờ chơi, hẹn giờ tắt, danh sách biển số. Perception service chỉ **nhận diện rồi báo lên**, và giữ bản sao cục bộ để vẫn chạy được khi mất mạng.
2. **Hẹn giờ tắt TV / máy tính chuyển lên backend** (scheduler). Như vậy không còn phụ thuộc vào việc cửa sổ trung tâm có đang mở hay không.

### 6.2. Giai đoạn 1: Camera và thiết bị cấu hình từ app

* **Bảng mới `home_camera`:**

  | Cột | Kiểu / ý nghĩa |
  |---|---|
  | `id` | |
  | `home_id` | |
  | `name` | |
  | `purpose` | `GESTURE \| DOOR \| STUDY \| GARAGE \| TV` |
  | `source` | `webcam \| realsense` |
  | `source_index` | |
  | `edge_node_id` | |
  | `target_device_id` | Cửa chính / cửa garage |
  | `enabled` | |
  | `status` | `ONLINE \| OFFLINE \| RUNNING` |
  | `last_seen_at` | |

* **API camera:** `GET/POST/PUT/DELETE /api/v1/homes/{homeId}/cameras`, cùng `POST /cameras/{id}/heartbeat` (perception báo đang chạy).
* **Perception service:** đọc danh sách camera và id thiết bị từ API này thay cho `config.yaml home.cameras/devices`, đồng thời cache vào file.
* **App:** màn hình **"Camera"** có 5 thẻ (tên, mục đích, trạng thái) và màn hình chọn thiết bị đích cho từng camera.

### 6.3. Giai đoạn 2: Garage (biển số)

* **Bảng `home_vehicle_plate`:**

  | Cột | Kiểu / ý nghĩa |
  |---|---|
  | `id` | |
  | `home_id` | |
  | `plate_normalized` | Ví dụ `30A12345`, unique theo nhà |
  | `plate_display` | |
  | `owner_member_id` | Có thể null |
  | `label` | |
  | `active` | |
  | `valid_from` / `valid_to` | Cho xe khách |
  | `created_at` | |

* **Bảng `plate_access_log`:**

  | Cột | Kiểu / ý nghĩa |
  |---|---|
  | `id` | |
  | `home_id` | |
  | `camera_id` | |
  | `plate_normalized` | |
  | `confidence` | |
  | `votes` | |
  | `decision` | `ALLOWED \| UNKNOWN \| EXPIRED` |
  | `opened` | |
  | `command_id` | |
  | `snapshot_url` | Tuỳ chọn |
  | `created_at` | |

* **API:**
  * CRUD `/api/v1/homes/{homeId}/vehicle-plates`;
  * `POST /api/v1/homes/{homeId}/plate-recognitions`, body `{plate, confidence, votes, cameraId}`. **Backend** kiểm tra danh sách, gửi lệnh mở cửa garage, ghi log, rồi trả về `{result: OPENED|UNKNOWN|..., message}`. Làm giống `face-recognitions` đã có;
  * `GET /plate-access-logs?from&to`.
* **Perception:**
  * `garage.py` đồng bộ danh sách biển số từ API (giống `FaceProfileSync` trong `sync.py`);
  * khi biển được xác nhận thì gọi `plate-recognitions` thay vì tự gửi lệnh mở;
  * giữ `plates.json` làm bản sao khi mất mạng.
* **App:** màn hình **"Xe được vào garage"** (thêm/sửa/xoá biển, chủ xe, thời hạn cho khách) và **"Lịch sử xe ra vào"**. Thông báo đẩy khi có **biển số lạ**.

### 6.4. Giai đoạn 3: Cửa chính

* **Đăng ký khuôn mặt:** dùng luồng app đã có (`face-profiles`, quay video trong app). Có thể bổ sung đăng ký tại camera: app gửi yêu cầu, perception mở chế độ đăng ký, xong thì tải đặc trưng lên làm `face-profile`.
* **Gộp hai gallery:** hiện `--mode door` dùng gallery trên máy, `--mode face` dùng gallery đồng bộ từ app. `door.py` nên dùng gallery của `FaceProfileSync`, rồi `on_recognized` gọi `POST face-recognitions`; backend quyết định mở cửa và gửi thông báo.
* **Cảnh báo giả mạo:** thêm `POST /homes/{homeId}/face-spoof-alerts`, hoặc thêm trường `spoof: true` vào `face-recognitions`, rồi gửi thông báo cho chủ nhà. Phía perception đã có sẵn callback `on_spoof`.

### 6.5. Giai đoạn 4: Phòng con (học → chơi)

* **Liên kết con với khuôn mặt:** gắn `face_profile` với thành viên nhà có vai trò **CHILD**.
* **Bảng `study_session`:**

  | Cột | Kiểu / ý nghĩa |
  |---|---|
  | `id` | |
  | `home_id` | |
  | `child_member_id` | |
  | `camera_id` | |
  | `started_at` | |
  | `ended_at` | |
  | `seconds` | |
  | `source` | `FACE` |

  Perception gửi từng **lượt ngồi học** sau khi lượt kết thúc. Trong lúc đang học, gửi nhịp `heartbeat` khoảng 30 giây/lần để app xem trực tiếp.
* **Bảng `reward_wallet`:**

  | Cột | Kiểu / ý nghĩa |
  |---|---|
  | `child_member_id` | Khoá chính |
  | `studied_seconds_total` | |
  | `converted_study_seconds` | |
  | `reward_seconds_balance` | |
  | `default_study_minutes` | |
  | `default_play_minutes` | |
  | `updated_at` | |

* **Bảng `reward_conversion`:**

  | Cột | Kiểu / ý nghĩa |
  |---|---|
  | `id` | |
  | `child_member_id` | |
  | `parent_user_id` | |
  | `study_seconds` | |
  | `reward_seconds` | |
  | `study_minutes` | |
  | `play_minutes` | |
  | `created_at` | |

* **Bảng `screen_time_session`** (có thể mở rộng `ParentalGuardianRule` / guardian session sẵn có):

  | Cột | Kiểu / ý nghĩa |
  |---|---|
  | `id` | |
  | `child_member_id` | |
  | `device_id` | TV / máy tính |
  | `seconds` | |
  | `started_at` | |
  | `expires_at` | |
  | `status` | `RUNNING \| DONE \| STOPPED` |
  | `warned` | |
  | `off_command_id` | |
  | `off_ok` | |

* **API:**
  * `POST /api/v1/homes/{homeId}/study-sessions`: perception gửi lượt học;
  * `GET /api/v1/homes/{homeId}/children/{childId}/study-summary?from&to`: theo ngày hoặc tuần, cho biểu đồ;
  * `GET  .../children/{childId}/reward-wallet`;
  * `POST .../children/{childId}/reward-conversions`, body `{studyMinutes, playMinutes, studySeconds?}`. **Chỉ PARENT** được gọi; số dư phải tính trong transaction;
  * `POST .../children/{childId}/screen-time-sessions`, body `{deviceId, seconds?, powerOn: true}`;
  * `POST .../screen-time-sessions/{id}/stop`: dừng sớm, trả lại phần dư;
  * `GET  .../screen-time-sessions?status=RUNNING`.
* **Backend scheduler** (`@Scheduled` khoảng 5 giây/lần, hoặc hẹn giờ chính xác theo `expires_at`):
  * khi `expires_at - warn` đến: gửi thông báo cho con và bố mẹ;
  * khi `expires_at` đến: gửi `POWER_OFF` tới thiết bị, lưu `off_ok`. Nếu tắt thất bại thì thử lại và báo cho phụ huynh;
  * khi khởi động lại, xử lý các lượt đã quá hạn (logic giống `RewardStore.due()`).
* **Quy đổi:** giữ đúng logic của `app/study/rewards.py`. `reward = study_seconds × play_minutes / study_minutes`, ví dụ 600 giây × 1/2 = 300 giây. Mỗi giây học chỉ được đổi một lần.
* **App phụ huynh:**
  * màn hình **"Học tập của con"**: hôm nay, tuần này, biểu đồ, trạng thái "đang học" trực tiếp;
  * nút **Quy đổi** với tỉ lệ X:Y;
  * **Bắt đầu giờ chơi** (chọn TV hoặc máy tính), đếm ngược, **Dừng sớm**;
  * lịch sử.

  Mã PIN được thay bằng **phân quyền tài khoản** (PARENT mới được quy đổi). Có thể giữ thêm PIN cho máy dùng chung.
* **App của con** (tuỳ chọn): xem giờ đã học, giờ chơi còn lại, đồng hồ đếm ngược.

### 6.6. Giai đoạn 5: Giám sát con chơi game, xem TV

* **Đã có sẵn trong perception (FastAPI `app/api.py`, chạy `uvicorn app.api:app`)** - app gọi được ngay, dùng chung file với cửa sổ trung tâm và camera nên camera đang chạy áp dụng trong khoảng 1 giây:

  | Endpoint | Việc |
  |---|---|
  | `GET /monitor/status` | `{mode, settings: {active, since, alert_minutes, computer_alert_minutes, repeat_minutes}, live}`; `live` = nội dung `data/tv/live.json`, `{}` khi camera chưa bật |
  | `PUT /monitor/settings` | Body tuỳ chọn từng trường: `{"active": true, "alert_minutes": 60, "computer_alert_minutes": 30, "repeat_minutes": 10}` (`alert_minutes` là của TV). Số phút cho phép phải > 0 |
  | `GET /monitor/alerts?limit=50` | Báo cáo mới nhất trước; mỗi báo cáo có `device` (`tv` / `computer`) và `actions: ["POWER_OFF"]` để app hiện nút tắt |
  | `POST /monitor/devices/{tv\|computer}/power-off` | Phụ huynh tắt máy tính / TV từ xa (`POWER_OFF` tới `home.devices.<device>` qua backend, nguồn `SCREEN_MONITOR_APP`). 409 = chưa cấu hình id thiết bị, 502 = backend báo lỗi |

* **Chế độ giám sát trên backend (về sau):** thay `data/tv/monitor.json` bằng bảng `home_screen_monitor` (`home_id`, `active`, `since`, `alert_minutes`, `computer_alert_minutes`, `repeat_minutes`, `notify_user_ids`, `updated_by`). Perception đọc trạng thái (hoặc nhận qua WebSocket).
* **Heartbeat từ perception:** khoảng 30 giây/lần gửi đúng nội dung `data/tv/live.json` (`people`, `tv`, `counting`, `continuous_seconds`, `today_seconds`, `computers`, `computer_counting`, `computer_continuous_seconds`, `computer_today_seconds`) để app hiện "con đang chơi máy tính 25:00".
* **Ai quyết định gửi thông báo:** chuyển `WatchAlerter` lên **backend**. Backend nhận heartbeat, so với số phút, rồi tạo thông báo qua **`NotificationController` / push** tới `notify_user_ids`, kèm nút **"Tắt máy tính"** gọi thẳng lệnh `POWER_OFF` của thiết bị máy tính trên backend.
* **Giai đoạn chuyển tiếp:** thêm vào `app/notify.py` một kênh `post_backend_notification()` để gửi từng dòng trong `data/tv/alerts.jsonl` lên backend. File này đã có đủ trường: `type` (`TV_WATCH_TIME` / `COMPUTER_USE_TIME`), `kind`, `device`, `actions`, `people`, `message`.
* **Tắt máy tính thật:** lệnh `POWER_OFF` cần thiết bị phía máy tính thực hiện được: **agent chạy trên máy của con**, kế hoạch chi tiết ở `KE_HOACH_AGENT_WINDOWS.md` (thư mục gốc dự án). Agent nối vào "Chế độ Giám hộ Con trẻ" có sẵn trên backend (`/api/v1/homes/{homeId}/guardian-rules`). Perception chỉ gửi lệnh qua backend như các thiết bị khác.
* **App:**
  * nút **"Bật giám sát" / "Tắt giám sát"** và 2 ô **số phút** (TV, máy tính);
  * trạng thái trực tiếp: có người không, TV bật không, có ai đang ngồi máy tính, đã bao lâu;
  * **lịch sử báo cáo**; thông báo đẩy kiểu *"Có người đang ngồi chơi máy tính liên tục 30:00 (giới hạn 30 phút) - bạn có thể tắt máy tính từ xa"* kèm nút **Tắt máy tính**.
* **Tuỳ chọn:** đính kèm ảnh chụp khung hình lúc báo cáo; hoặc tự gửi `POWER_OFF` khi đã báo mà phụ huynh chưa xử lý sau N phút.

### 6.7. Kênh thông báo chung

* Mọi tính năng (TV, giờ chơi sắp hết, biển số lạ, giả mạo khuôn mặt) gửi thông báo theo cùng một dạng:

  ```
  {type, kind, homeId, memberId?, message, data, createdAt}
  ```

  Backend lưu lại, gửi push (FCM) tới app, và app có màn hình **"Thông báo"** chung.
* Phía perception: hàm `notify_parent()` trong `app/notify.py` là điểm duy nhất cần đổi để chuyển từ "thông báo Windows" sang "gửi lên backend".

### 6.8. Giai đoạn 6: Cử chỉ phòng khách

Đã đồng bộ phím tắt cử chỉ từ app (`GestureShortcutController`). Chỉ cần thêm: trạng thái camera lên màn hình "Camera" của app, và nút bật/tắt từ xa (qua `home_camera.enabled` và heartbeat).

### 6.9. Bảo mật và quyền riêng tư

* Perception đăng nhập bằng **tài khoản riêng của máy** (edge node), có quyền hạn chế: chỉ báo nhận diện và đọc cấu hình, không quản lý thành viên.
* Khuôn mặt: chỉ lưu **đặc trưng**, không lưu ảnh. Biển số và nhật ký cần **thời hạn lưu**, ví dụ 90 ngày.
* **Backend tự kiểm tra lại** mọi quyết định mở cửa: biển số và khuôn mặt có thuộc nhà đó không, còn hiệu lực không. Không tin hoàn toàn vào perception.
* Ghi nhật ký mọi lệnh mở cửa và tắt thiết bị (ai, lúc nào, kết quả).

---

## 7. Việc còn mở và giới hạn hiện tại

* **Chưa thử với phần cứng thật:**
  * D455 thật;
  * xe và biển số thật (OCR mới thử trên ảnh vẽ giả lập);
  * TV / máy tính thật: chưa có id thiết bị nên lệnh chỉ được ghi log.
* **Tắt máy tính:**
  * nếu máy tính cắm qua **ổ cắm thông minh**, gửi `POWER_OFF` tới ổ cắm thì máy bị **mất điện đột ngột**;
  * cách tốt hơn: cài một agent nhỏ trên máy tính của con (nhận lệnh qua MQTT, rồi gọi `shutdown /s /t 60` hoặc khoá màn hình). Cách này cần làm thêm.
* **Hẹn giờ tắt nằm ở cửa sổ trung tâm.** Đóng cửa sổ thì thiết bị không tắt đúng giờ, cho tới khi chuyển lên backend (Giai đoạn 4).
* **Dữ liệu hai luồng khuôn mặt tách riêng.** Gallery trên máy (`data/faces/local`) và gallery đồng bộ từ app đang tách nhau; Giai đoạn 3 sẽ gộp.
* **Cùng lúc tối đa 1 tiến trình cho mỗi camera vật lý.** Muốn chạy song song 5 chức năng thì cần 5 camera, mỗi camera một `index`.
* **Camera giám sát chỉ biết "có người", không biết là ai** (bố mẹ ngồi máy tính cũng bị đếm khi đang bật giám sát). Thú cưng không bị tính (không phải lớp "person"), nhưng người ngồi trong góc khuất camera thì không được đếm. Đặt camera thấy được cả TV, máy tính và chỗ ngồi.
* **TV bật / tắt dựa trên hình ảnh.** TV đang chiếu một hình tĩnh rất tối có thể bị coi là tắt. Nếu TV có id trong backend, sau này nên lấy trạng thái bật/tắt thật của TV để kiểm tra chéo.
* **Báo cáo xem TV hiện chỉ hiện trên máy chạy cửa sổ trung tâm** (thông báo Windows và cửa sổ cảnh báo). Chủ nhà đang ở ngoài nhà chưa nhận được, cho tới khi làm Giai đoạn 5 (mục 6.6). Nếu Windows đang bật **Focus assist / Không làm phiền**, thông báo Windows có thể bị ẩn; cửa sổ cảnh báo trong cửa sổ trung tâm vẫn hiện.
* **D455 nên cắm cổng USB 3.** Cắm USB 2 thì chương trình tự hạ xuống 640×480 ở 15 khung/giây.
* **Mặt nạ 3D** vẫn có thể qua chống giả mạo hình học. **Biển số giả** (in đúng biển của xe nhà) sẽ qua nhận diện biển số; có thể kết hợp thêm nhận diện màu và loại xe, hoặc xác nhận trên app với xe lạ.

---

## 8. Câu lệnh mẫu để nhờ Claude tích hợp

Gửi kèm file này. Mỗi câu là một giai đoạn và **luôn yêu cầu lên plan trước**:

1. *"Đọc smarthome-perception-service/HUONG_DAN_TICH_HOP_APP.md. Làm **Giai đoạn 1 (mục 6.2)**: bảng `home_camera` + API camera trong backend_hesta, perception đọc cấu hình camera / thiết bị từ API (giữ cache file), màn hình Camera trong app SYNA (Flutter). Lên plan đợi tôi duyệt."*
2. *"Đọc HUONG_DAN_TICH_HOP_APP.md. Làm **Giai đoạn 2 – Garage (mục 6.3)**: bảng biển số + nhật ký, API `plate-recognitions` (backend quyết định mở cửa garage), `garage.py` đồng bộ danh sách từ API, màn hình quản lý biển số + lịch sử trong app. Lên plan đợi tôi duyệt."*
3. *"Đọc HUONG_DAN_TICH_HOP_APP.md. Làm **Giai đoạn 3 – Cửa chính (mục 6.4)**: gộp gallery trên máy với face-profiles của app, `door.py` gọi `face-recognitions`, thêm cảnh báo giả mạo. Lên plan đợi tôi duyệt."*
4. *"Đọc HUONG_DAN_TICH_HOP_APP.md. Làm **Giai đoạn 4 – Phòng con (mục 6.5)**: `study_session`, `reward_wallet`, `reward_conversion`, `screen_time_session` (xem có tái dùng `ParentalGuardianRule` được không), scheduler tắt TV / máy tính ở backend, perception gửi lượt học lên API, màn hình Học tập của con trong app. Lên plan đợi tôi duyệt."*
5. *"Đọc HUONG_DAN_TICH_HOP_APP.md. Làm **Giai đoạn 5 – Camera TV (mục 6.6, 6.7)**: bảng `tv_watch_session` + `tv_watch_rule`, API heartbeat / lượt xem, chuyển `WatchAlerter` lên backend, thông báo đẩy qua `NotificationController` (FCM), màn hình Thời gian xem TV + cài đặt ngưỡng + lịch sử thông báo trong app. Lên plan đợi tôi duyệt."*
6. *"Đọc HUONG_DAN_TICH_HOP_APP.md. Làm **agent tắt máy tính** (mục 7): chương trình nhỏ chạy trên máy tính của con, nhận lệnh từ backend qua MQTT để cảnh báo và tắt máy. Lên plan đợi tôi duyệt."*

Thứ tự nên làm: **1 → 5 → 2 → 4 → 3 → 6**.

* Giai đoạn 1 là nền cho các giai đoạn sau.
* Giai đoạn 5 (TV) dựng **kênh thông báo chung** (mục 6.7), và các tính năng sau sẽ dùng lại kênh này.
* Giai đoạn 2 độc lập và dễ kiểm thử.
* Giai đoạn 4 giải quyết vấn đề "phải để cửa sổ mở".
