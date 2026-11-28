# Báo cáo: Đăng ký & nhận diện khuôn mặt trên máy (có chống giả mạo bằng RealSense D455)

Chức năng: người dùng **đăng ký khuôn mặt trực tiếp trước camera**. Nếu đăng ký thất bại, chương trình báo lý do rồi **tự đăng ký lại**. Đăng ký thành công thì **chuyển ngay sang nhận diện**. Khi dùng **Intel RealSense D455**, mọi khung hình (lúc đăng ký và lúc nhận diện) đều phải qua bước **chống giả mạo** bằng camera **độ sâu** và **hồng ngoại**. Nhờ vậy ảnh in hoặc ảnh, video trên màn hình không đăng ký được và cũng không được nhận diện.

> Phần đăng ký qua app (quay video trong app SYNA, backend lưu, `--mode face` học) đã có sẵn và **không bị thay đổi**. Chức năng mới chạy độc lập bằng `--mode face-local`.

---

## 1. Cách chạy

### 1.1. Cài đặt (làm 1 lần)

Mở **PowerShell** (dấu nhắc có chữ `PS` ở đầu, ví dụ `PS D:\...>`):

```powershell
cd D:\FPT\Ki_9\SEP490\Project_SEP\smarthome-perception-service
.\.venv\Scripts\Activate.ps1                 # dùng môi trường ảo có sẵn của dự án
pip install -r requirements.txt              # có thêm pyrealsense2 (thư viện của camera D455)
python scripts/download_models.py            # tải model YuNet + SFace nếu thư mục models/ chưa có
```

> **Nếu dùng Command Prompt (cmd)** (dấu nhắc kiểu `D:\...>`, không có `PS`): đừng chạy `Activate.ps1`. Trong cmd, file này chỉ mở ra bằng Notepad như một file văn bản. Dùng file kích hoạt của cmd thay thế:
>
> ```bat
> cd /d D:\FPT\Ki_9\SEP490\Project_SEP\smarthome-perception-service
> .venv\Scripts\activate.bat
> ```
>
> Cũng có thể bỏ qua bước kích hoạt và gọi thẳng Python của môi trường ảo:
>
> ```bat
> .venv\Scripts\python.exe -m app.main --mode face-local --name "Toàn"
> ```
>
> Nếu PowerShell báo *"running scripts is disabled on this system"*, chạy lệnh sau một lần rồi kích hoạt lại:
>
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

Nếu dùng **RealSense D455**:

1. Cắm camera vào **cổng USB 3** (cổng xanh, hoặc USB-C 3.x). Cắm vào USB 2 thì độ sâu và hồng ngoại không chạy đủ độ phân giải.
2. Trên Windows **không cần cài driver riêng**, vì `pyrealsense2` đã kèm thư viện cần thiết.
3. Nên mở thử bằng [Intel RealSense Viewer](https://github.com/IntelRealSense/librealsense/releases) để chắc chắn camera hiện cả Depth, Infrared và Color, và cập nhật firmware nếu Viewer gợi ý.
4. **Tắt RealSense Viewer trước khi chạy chương trình.** Mỗi lúc chỉ một phần mềm được mở camera.

### 1.2. Các lệnh chạy

```powershell
# Đăng ký người mới rồi nhận diện ngay (tự dùng D455 nếu đang cắm, không thì dùng webcam)
python -m app.main --mode face-local --name "Toàn"

# Không truyền tên: chương trình hỏi tên ở console.
# Nếu đã có người đăng ký: nhấn Enter để vào nhận diện luôn, hoặc gõ tên để đăng ký thêm.
python -m app.main --mode face-local

# Chỉ nhận diện (bỏ qua đăng ký)
python -m app.main --mode face-local --recognize-only

# Bắt buộc dùng RealSense / bắt buộc dùng webcam
python -m app.main --mode face-local --camera realsense
python -m app.main --mode face-local --camera webcam

# Xem log chi tiết
python -m app.main --mode face-local -v
```

Nếu tên đã được đăng ký, chương trình hỏi có **ghi đè** (đăng ký lại khuôn mặt cho người đó) hay không.

### 1.3. Phím tắt trên cửa sổ camera

| Phím | Lúc đăng ký | Lúc nhận diện |
|---|---|---|
| `Q` | Thoát | Thoát |
| `R` | (trên màn hình báo thất bại) đăng ký lại ngay, không chờ đếm ngược | |
| `N` | | Đăng ký thêm người mới (nhập tên ở console) |
| `D` | Bật/tắt ảnh độ sâu và hồng ngoại ở góc màn hình | như bên cạnh |

### 1.4. Chạy kiểm thử

```powershell
python -m pytest tests/test_face_local.py -v     # 24 test của chức năng mới (không cần camera)
python -m pytest tests -q                        # toàn bộ: 191 test
```

---

## 2. Luồng hoạt động

```
python -m app.main --mode face-local --name "Toàn"
         │
         ▼
 ┌─► ĐĂNG KÝ (lần 1, 2, 3...)
 │     Bước 1  Nhìn thẳng vào camera         (bắt buộc)
 │     Bước 2  Từ từ quay mặt sang TRÁI      (bắt buộc)
 │     Bước 3  Từ từ quay mặt sang PHẢI      (bắt buộc)
 │     Bước 4  Ngẩng mặt lên một chút        (hết giờ thì bỏ qua)
 │     Bước 5  Cúi mặt xuống một chút        (hết giờ thì bỏ qua)
 │     Mỗi bước gom 6 khung hình tốt, tối đa 15 giây, có mũi tên và thanh tiến độ.
 │                │
 │        Kiểm tra kết quả: đồng nhất? đủ góc? đủ chất lượng? trùng người khác?
 │        ├─ THẤT BẠI → hiện lý do → tự đăng ký lại sau 3 giây (R: ngay, Q: thoát)
 └────────┘
          └─ THÀNH CÔNG → lưu đặc trưng vào data/faces/local/ → NHẬN DIỆN
                             khung xanh  = đã nhận ra (đủ 5 khung liên tiếp → "Xin chao <tên>")
                             khung cam   = giống nhưng chưa chắc / đang kiểm tra người thật
                             khung đỏ    = người lạ
                             khung tím   = GIẢ MẠO (ảnh, màn hình)
```

Mỗi khung hình được coi là "tốt" khi thoả cả 5 điều kiện:

* chỉ có 1 người;
* mặt đủ lớn (≥ 80 px);
* ảnh đủ nét;
* **qua kiểm tra chống giả mạo**;
* đúng hướng đầu mà bước hiện tại yêu cầu.

Hai mẫu liên tiếp phải cách nhau ít nhất 0,15 giây để không lấy trùng khung hình.

**Các bước quay đầu (trái/phải, ngẩng/cúi):**

* Màn hình hiện góc đang quay so với lúc nhìn thẳng, ví dụ `ngang -7°` khi cần ±15°, để người dùng biết còn thiếu bao nhiêu.
* Góc quay được ước lượng từ 5 điểm mốc trên khuôn mặt. Trên một số camera hoặc khuôn mặt, chiều của góc này có thể bị ngược. Vì vậy bước đầu tiên của mỗi cặp (quay trái, ngẩng lên) **chấp nhận cả hai phía**. Bước sau của cặp chỉ yêu cầu quay **phía ngược lại** với bước trước.
* Nếu góc đo được ngược với dự kiến, hướng dẫn đổi thành "Quay mặt sang phía NGƯỢC LẠI với lúc nãy" và không hiện mũi tên.
* Khi một bước hết giờ, log ghi lại góc nhỏ nhất và lớn nhất đã đo được trong bước đó để tiện chẩn đoán.

### Các lý do đăng ký thất bại

| Lý do hiện trên màn hình | Khi nào |
|---|---|
| Không thấy khuôn mặt / Khuôn mặt quá nhỏ / Ảnh bị mờ | Lý do chính khiến một bước bị hết giờ |
| Có nhiều người trong khung hình | Có hơn một khuôn mặt lớn trước camera |
| Hết 15 giây mà chưa làm được: quay mặt sang trái… (quay được tối đa 9°, cần 15°) | Không quay đủ góc so với lúc nhìn thẳng. Nếu thường xuyên thiếu góc, giảm `yaw_degrees` trong `config.yaml` |
| **Phát hiện giả mạo: Khuôn mặt phẳng (ảnh in / màn hình?)** | 30 khung liên tiếp bị phát hiện giả mạo thì huỷ lượt đăng ký ngay |
| Khuôn mặt không nhất quán giữa các bước | Có người khác thế chỗ giữa chừng |
| Khuôn mặt này đã được đăng ký với tên 'X' | Một người đăng ký dưới hai tên |
| Chất lượng mẫu thấp | Ánh sáng kém, mặt quá xa |

Khi người dùng **đứng quá xa, quá gần, hoặc camera chưa đo được độ sâu**, chương trình chỉ **nhắc** ("Quá xa camera, lại gần hơn"), không tính là giả mạo.

---

## 3. Chống giả mạo bằng Intel RealSense D455

D455 có 3 cảm biến được dùng ở đây:

* camera màu (RGB): dùng để nhận diện;
* cặp camera hồng ngoại stereo: tính ra **độ sâu**;
* máy chiếu laser hồng ngoại (emitter). **Mặc định TẮT** vì đo trên D455 thật ở 0,6 m: khi BẬT, các chấm laser làm độ sâu quanh mũi rất nhiễu (mũi đo được từ -37 đến 27 mm, 33% khung hình của người thật bị chặn nhầm); khi TẮT, mũi đo ổn định từ 11,5 đến 23 mm và 100% khung hình đúng. Chỉ bật lại (`emitter: true`) nếu phòng rất tối làm độ sâu báo "Không đo được độ sâu".

Chương trình lấy **ảnh màu**, **ảnh độ sâu đã căn khớp theo ảnh màu** (đơn vị mét, qua bộ lọc temporal của librealsense; bộ lọc spatial mặc định tắt vì tốn CPU) và **ảnh hồng ngoại trái (IR1)**.

**Tốc độ:**

* Camera được đọc ở luồng riêng, chỉ giữ khung mới nhất, nên hình không bị trễ hay đơ.
* Phần tìm mặt trên ảnh hồng ngoại chạy ở nửa kích thước.
* Chữ trên màn hình được vẽ một lần rồi dùng lại.
* **D455 cắm cổng USB 2** thì chương trình tự hạ xuống 640×480 ở 15 khung/giây và báo trên màn hình. Cắm vào cổng USB 3 thì được 848×480 ở 30 khung/giây.

Với mỗi khuôn mặt, một khung hình chỉ được coi là **người thật** khi qua **cả 5 kiểm tra** (`app/perception/face/anti_spoof.py`):

| # | Kiểm tra | Cách tính | Chặn được |
|---|---|---|---|
| 1 | Đo được độ sâu, khoảng cách hợp lệ | ≥ 45% điểm trên mặt có độ sâu; khoảng cách 0,30 – 1,20 m | Vật thể không đo được, đứng quá xa |
| 2 | **Kích thước thật** | bề ngang mặt (m) = bề ngang (px) × khoảng cách / tiêu cự; phải từ 10 đến 26 cm | Ảnh trên **điện thoại** đưa sát camera (mặt chỉ rộng 5–9 cm) |
| 3 | **Không phẳng** | Khớp một mặt phẳng vào vùng mặt, độ lệch chuẩn phần dư ("độ lồi") phải ≥ 4 mm | **Ảnh in, màn hình** (độ lồi chỉ khoảng 1–2 mm), kể cả khi cầm nghiêng |
| 4 | **Mũi nhô ra** | So độ sâu của mũi với trung bình 2 điểm má cùng hàng; mũi phải gần camera hơn ít nhất 7 mm | **Ảnh in bị uốn cong** (uốn cong thì có độ lồi nhưng mũi không nhô hơn má) |
| 5 | **Có mặt trên ảnh hồng ngoại** | Chạy YuNet trên ảnh IR (lọc chấm laser, tăng tương phản), phải thấy khuôn mặt cùng cỡ ở gần cùng vị trí | **Màn hình điện thoại, laptop, máy tính bảng**: màn hình không phát hồng ngoại nên mặt không hiện trên ảnh IR |

* **Bỏ phiếu nhiều khung:** lúc nhận diện, mỗi người cần ≥ 5 trong 8 khung gần nhất là "người thật". Như vậy một khung nhiễu không mở được cửa, và một khung nhiễu cũng không chặn nhầm người thật.
* **Khi phát hiện giả mạo:** khung tím "GIA MAO?" hiện trên màn hình, ghi log `WARNING Phát hiện giả mạo ...` (tối đa 10 giây một lần), và gọi callback `on_spoof` (để sau này gửi cảnh báo).
* **Dòng số đo dưới mỗi khuôn mặt** dùng để chỉnh ngưỡng, ví dụ:

  ```
  d=0.62m rộng=15cm lồi=9.3mm mũi=16.0mm IR=ok
  ```

  Ý nghĩa: khoảng cách 0,62 m, bề ngang mặt 15 cm, độ lồi 9,3 mm, mũi nhô 16 mm, thấy mặt trên IR.

### Chế độ chống giả mạo (`face.local.anti_spoof.mode`)

| Giá trị | Ý nghĩa |
|---|---|
| `auto` (mặc định) | Bật khi camera có độ sâu (D455). Dùng webcam thì tắt và HUD ghi "Chong gia mao: TAT" |
| `on` | Bắt buộc. Không có camera độ sâu thì chương trình dừng |
| `off` | Tắt hoàn toàn (chỉ dùng để thử) |

### Chỉnh ngưỡng khi chạy thật

Các ngưỡng mặc định được chọn theo thông số D455. **Chúng mới được kiểm thử bằng dữ liệu độ sâu giả lập, chưa thử trên camera thật**, nên lần đầu chạy hãy làm như sau:

1. Đứng trước camera ở khoảng cách sẽ dùng thật (nên từ **0,5 đến 1,0 m**) và đọc dòng số đo. Với mặt thật, thường thấy `lồi` khoảng 6–15 mm và `mũi` khoảng 10–25 mm.
2. Đưa ảnh in hoặc điện thoại vào: `lồi` sẽ chỉ khoảng 1–3 mm, hoặc `IR=KHÔNG`.
3. Nếu người thật hay bị báo "phẳng" hoặc "không thấy mũi", **giảm** `min_relief_mm` hoặc `min_nose_mm` trong `config/config.yaml`. Đặt ngưỡng ở khoảng giữa số đo của mặt thật và của ảnh giả.
4. Nếu `IR=KHÔNG` cả với người thật (phòng quá tối, kính phản quang), giảm `ir_detect_score` hoặc đặt `use_ir: false`.
5. Đứng **xa hơn 1,2 m** thì độ sâu của D455 nhiễu nhiều hơn độ lồi của khuôn mặt, nên chương trình sẽ nhắc lại gần.

### Giới hạn

* **Mặt nạ 3D** (silicon, in 3D) có hình dạng giống mặt thật nên có thể qua các kiểm tra hình học. Muốn chặn loại này cần thêm model học sâu phân tích chất liệu da trên ảnh IR (chưa làm).
* Ảnh in bằng một số loại mực vẫn hiện trên ảnh IR. Loại này vẫn bị chặn nhờ kiểm tra độ sâu 3 và 4.
* Kính mắt phản quang và ánh nắng trực tiếp làm giảm chất lượng độ sâu và ảnh IR.

---

## 4. Các file đã thêm / sửa

| File | Nội dung |
|---|---|
| `app/perception/face/local_face.py` (**mới**) | Toàn bộ luồng đăng ký, đăng ký lại và nhận diện. `EnrollmentSession` là máy trạng thái của các bước đăng ký; `finish_enrollment` kiểm tra kết quả (đồng nhất, đủ góc, chất lượng, trùng người); `find_duplicate`; vòng lặp camera `run_enrollment`, `run_recognition`; điều phối `run_local_face` |
| `app/perception/face/anti_spoof.py` (**mới**) | Chống giả mạo: `check_depth` (kiểm tra 1–4), `ir_face_matches` và `IrFaceDetector` (kiểm tra 5), `LivenessChecker`, `LivenessVoter` |
| `app/perception/face/camera_source.py` (**mới**) | Nguồn khung hình: `WebcamSource`, `RealSenseSource` (màu + độ sâu đã căn khớp + IR, có bộ lọc), `open_source(auto/realsense/webcam)` |
| `tests/test_face_local.py` (**mới**) | 24 test: mặt thật / ảnh phẳng / ảnh nghiêng / ảnh uốn cong / điện thoại sát camera / màn hình (không có IR), bỏ phiếu, các bước đăng ký, bỏ qua bước không bắt buộc, huỷ khi giả mạo, lẫn người, trùng người, ghi đè tên |
| `app/main.py` | Thêm mode `face-local` và các tham số `--name`, `--camera`, `--recognize-only` |
| `config/config.yaml` | Thêm mục `face.local` (camera, realsense, enroll, anti_spoof), có chú thích tiếng Việt |
| `requirements.txt` | Thêm `pyrealsense2==2.59.2.11152` |

Phần dùng lại, **không sửa**:

* `engine.py`: YuNet (phát hiện mặt) và SFace (đặc trưng 128 chiều);
* `trainer.py`: lọc mẫu theo góc mặt, đánh giá độ đủ góc;
* `gallery.py`: ngưỡng riêng cho từng người, tự học, lưu file;
* `recognizer.py`: `RecognitionTracker` (cần 5 khung liên tiếp, có thời gian chờ giữa hai lần nhận diện).

Các ngưỡng nhận diện (`match_threshold`, `unlock_threshold`, `stable_frames`, …) dùng chung với `--mode face` trong mục `face:` của `config.yaml`.

### Dữ liệu lưu trữ

* Chỉ lưu **đặc trưng khuôn mặt** (vector 128 chiều), **không lưu ảnh**. File nằm ở `data/faces/local/local-<id>.npz` (thư mục này đã có trong `.gitignore`).
* Gallery cục bộ **tách riêng** với gallery đồng bộ từ app (`data/faces/<home_id>/`), vì `--mode face` tự xoá các hồ sơ không có trên backend.
* Muốn xoá một người: xoá file `.npz` tương ứng. Muốn xoá tất cả: xoá thư mục `data/faces/local/`.

---

## 5. Kết quả kiểm thử

* `pytest tests/test_face_local.py`: **24/24 pass**. Toàn bộ dự án: **191 pass**.
* Chạy thử đầu cuối với model YuNet + SFace thật trên ảnh khuôn mặt mẫu, camera giả lập, CPU:
  * Ảnh + độ sâu phẳng: lượt đăng ký bị huỷ với lý do "Phát hiện giả mạo: Khuôn mặt phẳng". Lúc nhận diện, ảnh đó **không bao giờ** được nhận ra (đo được `lồi=1.5mm mũi=0.4mm`).
  * Ảnh tĩnh (không quay đầu được): qua bước "nhìn thẳng" (6 mẫu), thất bại ở bước "quay trái", rồi màn hình báo lỗi và tự đăng ký lại.
  * Nhận diện người đã đăng ký: "Xin chao Lena" (điểm 1.00).
  * Tốc độ khoảng 20 FPS ở 848×480.
* **Chưa thử với D455 thật** vì lúc làm chưa cắm camera. `RealSenseSource` được viết theo API của `pyrealsense2` 2.59, đã kiểm tra trường hợp không có thiết bị (báo lỗi rõ ràng). Lần đầu cắm D455, hãy làm theo mục "Chỉnh ngưỡng khi chạy thật" ở phần 3.

---

## 6. Mở rộng sau này

* **Mở cửa hoặc gửi backend khi nhận diện được:** truyền callback `on_recognized(profile_id, name, score)` vào `run_local_face`. Cũng có thể làm như `--mode face`: gọi `POST /api/v1/homes/{homeId}/face-recognitions`.
* **Đăng ký bằng app:** phần học từ video quay trong app đã có trong `sync.py` (`FaceProfileSync`). Có hai cách nối:
  * cho `face-local` dùng chung gallery với luồng đồng bộ app;
  * hoặc thêm API để gửi kết quả đăng ký trên máy lên backend.
* **Cảnh báo giả mạo:** callback `on_spoof` đã có sẵn, có thể nối vào thông báo đẩy trong app.
