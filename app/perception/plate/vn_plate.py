"""Biển số xe Việt Nam: chuẩn hoá chuỗi OCR, sửa ký tự dễ nhầm, kiểm tra định dạng, hiển thị.

Định dạng (bỏ dấu '-', '.', khoảng trắng):
    Ô tô:   30A12345, 51G1234, 30LD12345    = 2 số tỉnh + 1-2 chữ seri + 4-5 số
    Xe máy: 29B112345, 59X312345            = 2 số tỉnh + 1 chữ + 1 số + 4-5 số
Biển 2 dòng (xe máy, ô tô biển vuông) sau khi đọc ghép lại thành 1 chuỗi như trên.
"""

from __future__ import annotations

import re

VN_PLATE = re.compile(r"^(\d{2})([A-Z]{1,2}|[A-Z]\d)(\d{4,5})$")

# OCR hay nhầm chữ <-> số. Vị trí bắt buộc là số / chữ thì đổi về đúng loại.
TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "U": "0", "I": "1", "L": "1", "J": "1", "Z": "2",
            "S": "5", "B": "8", "G": "6", "T": "7", "A": "4"}
TO_LETTER = {"0": "D", "8": "B", "5": "S", "2": "Z", "6": "G", "4": "A", "7": "T"}
NEVER_SERIES = {"I": "1", "J": "1", "O": "0", "Q": "0"}


def normalize(text: str) -> str:
    """Viết hoa, chỉ giữ chữ và số: '30A-123.45' -> '30A12345'."""
    return "".join(c for c in str(text).upper() if c.isascii() and c.isalnum())


def fix_confusions(text: str) -> str:
    """Sửa theo vị trí: 2 ký tự đầu là số, ký tự thứ 3 là chữ, 4-5 ký tự cuối là số."""
    t = list(normalize(text))
    if not 7 <= len(t) <= 10:
        return "".join(t)
    for i in (0, 1):
        t[i] = TO_DIGIT.get(t[i], t[i])
    t[2] = TO_LETTER.get(t[2], t[2])
    # Ký tự thứ 4 có thể là chữ (seri 2 chữ: LD, KT...) hoặc số (xe máy: B1) -> chỉ sửa các chữ
    # không bao giờ dùng làm seri ở Việt Nam (I, O, Q, J)
    t[3] = NEVER_SERIES.get(t[3], t[3])
    tail = 5 if len(t) >= 9 else 4
    for i in range(len(t) - tail, len(t)):
        t[i] = TO_DIGIT.get(t[i], t[i])
    return "".join(t)


def is_valid(text: str) -> bool:
    return bool(VN_PLATE.match(normalize(text)))


def canonical(text: str) -> str:
    """Chuỗi dùng để so sánh: chuẩn hoá + sửa ký tự nhầm (nếu sửa xong thành biển hợp lệ)."""
    norm = normalize(text)
    fixed = fix_confusions(norm)
    return fixed if is_valid(fixed) else norm


def display(text: str) -> str:
    """'30A12345' -> '30A-123.45', '29B112345' -> '29B1-123.45', '51G1234' -> '51G-1234'."""
    norm = normalize(text)
    m = VN_PLATE.match(norm)
    if not m:
        return norm
    prefix = m.group(1) + m.group(2)
    num = m.group(3)
    return f"{prefix}-{num[:3]}.{num[3:]}" if len(num) == 5 else f"{prefix}-{num}"


def edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]
