import os

# Webcam qua Media Foundation (MSMF, dùng cho độ phân giải cao 1080p / 4K): tắt chuyển đổi định dạng bằng GPU.
# Đo thực tế: mở camera 14 s -> 1.2 s và FPS 29 -> 50. Phải đặt TRƯỚC khi OpenCV mở camera lần đầu.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
