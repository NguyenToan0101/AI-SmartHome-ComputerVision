"""Gửi thông báo cho phụ huynh.

Hiện tại: thông báo Windows (góc phải màn hình, có tiếng) qua PowerShell có sẵn -> không cần cài thêm gì.
Sau này: thay / thêm kênh gửi lên backend_hesta (NotificationController) -> thông báo đẩy trong app SYNA.
Mọi thông báo vẫn được ghi vào file .jsonl của từng tính năng (vd data/tv/alerts.jsonl) làm lịch sử.
"""

from __future__ import annotations

import base64
import logging
import os
import subprocess
import threading
from xml.sax.saxutils import escape

log = logging.getLogger("perception.notify")

# AppID của Windows PowerShell: được phép hiện thông báo mà không cần đăng ký ứng dụng riêng
_APP_ID = r"{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"


def toast_script(title: str, message: str) -> str:
    xml = ('<toast scenario="reminder"><visual><binding template="ToastGeneric">'
           f"<text>{escape(title)}</text><text>{escape(message)}</text>"
           '</binding></visual><actions><action content="Đã biết" arguments="dismiss" activationType="system"/>'
           '</actions><audio src="ms-winsoundevent:Notification.Reminder"/></toast>')
    # Chuỗi ngoặc đơn của PowerShell: không diễn giải $ hay `, chỉ cần nhân đôi dấu '
    literal = "'" + xml.replace("'", "''") + "'"
    return (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null;"
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null;"
        "$x = New-Object Windows.Data.Xml.Dom.XmlDocument;"
        f"$x.LoadXml({literal});"
        "$t = New-Object Windows.UI.Notifications.ToastNotification $x;"
        f"[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('{_APP_ID}').Show($t)"
    )


def windows_toast(title: str, message: str, wait: bool = False) -> bool:
    """Hiện thông báo Windows. Không chặn (chạy nền) trừ khi wait=True. False nếu không phải Windows / lỗi."""
    if os.name != "nt":
        return False
    encoded = base64.b64encode(toast_script(title, message).encode("utf-16-le")).decode("ascii")
    cmd = ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded]

    def _run() -> bool:
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=20,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except (OSError, subprocess.TimeoutExpired) as exc:
            log.warning("Không hiện được thông báo Windows: %s", exc)
            return False
        if res.returncode != 0:
            log.warning("Thông báo Windows lỗi: %s", res.stderr.decode("utf-8", "replace")[:300])
            return False
        return True

    if wait:
        return _run()
    threading.Thread(target=_run, daemon=True).start()
    return True


def notify_parent(title: str, message: str, toast: bool = True) -> None:
    log.warning("THÔNG BÁO: %s - %s", title, message)
    if toast:
        windows_toast(title, message)
