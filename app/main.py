"""Entry point for SYNA SmartHome OS Perception Service.

Run modes:
  python -m app.main --mode gesture    # Gesture AI -> Action Mapping -> backend_hesta
  python -m app.main --mode camera     # Live camera check & resolution verification
  python -m app.main --mode api        # FastAPI health check & perception status
  python -m app.main --mode devices    # List homes (GESTURE_HOME_ID) and gesture-controllable devices
  python -m app.main --mode face       # Face AI: learn faces registered in the app, open the main door
  python -m app.main --mode face-train # Face AI: learn pending faces once (no camera) and exit
  python -m app.main --mode face-local # Face AI on this machine: register by camera, then recognize
                                       # (webcam or Intel RealSense D455 with depth/IR anti-spoofing)
  python -m app.main --mode door       # Camera cửa chính: nhận ra người nhà -> mở cửa chính
  python -m app.main --mode study      # Camera phòng con: đếm thời gian học (--child "Tên")
  python -m app.main --mode garage     # Camera Garage: nhận diện biển số -> mở cửa garage
  python -m app.main --mode tv         # Camera giám sát: con xem TV / ngồi laptop, PC quá N phút thì báo phụ huynh
  python launcher.py                   # Cửa sổ trung tâm có nút bấm cho cả 4 camera

Options:
  --dry-run   Recognize and log gestures only; do NOT dispatch commands to backend.
  -v, --verbose   Enable debug level logs.
  --name NAME             (face-local) person to register
  --camera auto|realsense|webcam   (face-local) camera to use (default: config.yaml face.local.camera)
  --recognize-only        (face-local) skip registration, recognize right away
  --enroll-only           (face-local) register then exit, no console questions (used by the launcher)
  --yes                   (face-local) overwrite an already registered name without asking
  --child NAME            (study) child whose study time is counted
  --camera-index N        (face-local / door / study / garage) webcam index
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any

from .config import Settings, load_settings
from .intent.models import GestureResult, Intent


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _build_dispatcher(settings: Settings):
    from .command.auth_client import AuthClient
    from .command.device_client import DeviceClient
    from .command.dispatcher import Dispatcher

    auth = AuthClient(
        base_url=settings.backend_base_url,
        token=settings.backend_token,
        email=settings.backend_email,
        password=settings.backend_password,
    )
    device_client = DeviceClient(base_url=settings.backend_base_url, auth=auth)
    return Dispatcher(device_client, home_id=settings.gesture_home_id)


def _mode_api(settings: Settings) -> None:
    import uvicorn

    uvicorn.run("app.api:app", host=settings.api_host, port=settings.api_port)


def _mode_camera(settings: Settings) -> None:
    import cv2

    cap = cv2.VideoCapture(settings.camera_index)
    if not cap.isOpened():
        sys.exit(
            f"Cannot open webcam at index {settings.camera_index}. "
            "Please check CAMERA_INDEX in .env or device permissions."
        )
    print(f"Webcam live feed opened (index={settings.camera_index}) — press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imshow("SYNA Perception - Camera Test (q to quit)", cv2.flip(frame, 1))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def _mode_gesture(settings: Settings, dry_run: bool, camera: str | None = None,
                  camera_index: int | None = None) -> None:
    import concurrent.futures
    import time
    from .intent.gesture_intent import gesture_to_intent
    from .perception.gesture.recognizer import run_gesture_loop

    if not settings.gesture_model_path.exists():
        sys.exit(
            f"Gesture model not found: {settings.gesture_model_path}\n"
            "Please run: python scripts/download_models.py"
        )

    dispatcher = None if dry_run else _build_dispatcher(settings)
    log = logging.getLogger("perception.main")
    binding_sync = _start_binding_sync(settings, log)
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=3)

    feedback_state: dict[str, Any] = {
        "text": "",
        "color": (0, 255, 255),
        "timestamp": 0.0,
    }

    def _get_feedback() -> tuple[str, tuple[int, int, int]] | None:
        if feedback_state["text"] and (time.monotonic() - feedback_state["timestamp"] < 3.0):
            return feedback_state["text"], feedback_state["color"]
        return None

    def _async_dispatch(target_intent: Intent) -> None:
        try:
            exec_res = dispatcher.dispatch(target_intent)
            log.info(
                "Execution Result: status=%s, success=%s, acknowledgedState=%s",
                exec_res.status,
                exec_res.success,
                exec_res.acknowledged_state,
            )
            if exec_res.success:
                state_str = f" ({exec_res.status})" if exec_res.status else ""
                feedback_state["text"] = f"SUCCESS: {target_intent.action}{state_str}"
                feedback_state["color"] = (0, 255, 0)
            else:
                feedback_state["text"] = f"FAILED: {target_intent.action} ({exec_res.error_code or exec_res.status})"
                feedback_state["color"] = (0, 0, 255)
        except Exception as exc:
            log.error("Dispatch error: %s", exc)
            feedback_state["text"] = f"ERROR: {exc}"
            feedback_state["color"] = (0, 0, 255)
        finally:
            feedback_state["timestamp"] = time.monotonic()

    import threading

    realtime_lock = threading.Lock()
    pending_realtime_intent: Intent | None = None
    realtime_worker_running: bool = False

    def _realtime_worker():
        nonlocal realtime_worker_running, pending_realtime_intent
        while True:
            with realtime_lock:
                target = pending_realtime_intent
                pending_realtime_intent = None
                if target is None:
                    realtime_worker_running = False
                    break
            try:
                dispatcher.dispatch(target)
            except Exception as exc:
                log.debug("Realtime stream dispatch: %s", exc)

    def _dispatch_realtime(target_intent: Intent) -> None:
        nonlocal realtime_worker_running, pending_realtime_intent
        with realtime_lock:
            pending_realtime_intent = target_intent
            if not realtime_worker_running:
                realtime_worker_running = True
                executor.submit(_realtime_worker)

    def on_intent_event(intent: Intent | None) -> None:
        if intent is None:
            return
        if dispatcher is None:
            log.info(
                "[DRY-RUN] Action %s -> params=%s device=%s (device_type=%s)",
                intent.action,
                intent.parameters,
                intent.device_id,
                intent.target_device_type,
            )
            feedback_state["text"] = f"[DRY-RUN] {intent.action} -> {intent.device_id[:8]}"
            feedback_state["color"] = (0, 255, 255)
            feedback_state["timestamp"] = time.monotonic()
            return

        is_realtime = intent.action in ("SET_RGB", "SET_BRIGHTNESS") or (intent.parameters.get("realtime") is True)
        if is_realtime:
            _dispatch_realtime(intent)
            return

        feedback_state["text"] = f"SENDING: {intent.action}..."
        feedback_state["color"] = (0, 165, 255)
        feedback_state["timestamp"] = time.monotonic()
        executor.submit(_async_dispatch, intent)

    def on_gesture_event(gesture_res: GestureResult) -> None:
        intent = gesture_to_intent(gesture_res, settings)
        if intent is not None:
            on_intent_event(intent)

    try:
        run_gesture_loop(
            camera_index=settings.camera_index if camera_index is None else camera_index,
            camera=camera or "webcam",
            model_path=settings.gesture_model_path,
            min_confidence=settings.min_confidence,
            stable_frames=int(settings.gesture.get("stable_frames", 8)),
            cooldown_seconds=float(settings.gesture.get("cooldown_seconds", 2.0)),
            on_gesture=on_gesture_event,
            on_intent=on_intent_event,
            settings=settings,
            feedback_provider=_get_feedback,
        )
    finally:
        executor.shutdown(wait=False)
        if binding_sync:
            binding_sync.stop()


def _start_binding_sync(settings: Settings, log: logging.Logger):
    """Pull the home's gesture shortcuts (edited in the SYNA app) and devices from backend_hesta."""
    if not settings.gesture_home_id:
        log.warning(
            "GESTURE_HOME_ID chưa đặt: dùng DEVICE_ID_* tĩnh trong .env/config.yaml (mỗi loại 1 thiết bị, không đổi đèn được). "
            "Chạy `python -m app.main --mode devices` để xem id nhà."
        )
        return None
    from .command.auth_client import AuthClient
    from .command.binding_sync import BackendBindingSync
    from .intent.gesture_intent import get_default_state_manager

    auth = AuthClient(
        base_url=settings.backend_base_url,
        token=settings.backend_token,
        email=settings.backend_email,
        password=settings.backend_password,
    )
    sync = BackendBindingSync(
        base_url=settings.backend_base_url,
        auth=auth,
        home_id=settings.gesture_home_id,
        # Share the gesture loop's store/registry so changes apply without waiting for a file reload
        store=get_default_state_manager(settings).bindings,
        devices=get_default_state_manager(settings).devices,
        interval_seconds=settings.bindings_sync_seconds,
    )
    sync.sync_once()  # apply the latest shortcuts before the camera starts
    sync.start()
    log.info("Gesture sync started for home %s (every %.0fs)", settings.gesture_home_id, settings.bindings_sync_seconds)
    return sync


def _mode_devices(settings: Settings) -> None:
    """List the account's homes and the devices gestures can control, to fill GESTURE_HOME_ID."""
    from .command.auth_client import AuthClient
    from .command.device_client import DeviceClient
    from .intent.catalog import DEVICE_TYPE_NAMES_VI, DEVICE_TYPES

    auth = AuthClient(
        base_url=settings.backend_base_url,
        token=settings.backend_token,
        email=settings.backend_email,
        password=settings.backend_password,
    )
    client = DeviceClient(base_url=settings.backend_base_url, auth=auth)
    print(f"Backend: {settings.backend_base_url}")
    print(f"GESTURE_HOME_ID hiện tại: {settings.gesture_home_id or '(chưa đặt -> dùng DEVICE_ID_* tĩnh, mỗi loại 1 thiết bị)'}")

    try:
        result = client.get_json("/api/v1/homes/my-homes")
    except Exception as exc:
        print(f"Không lấy được danh sách nhà (kiểm tra backend và BACKEND_EMAIL/BACKEND_PASSWORD): {exc}")
        return
    homes = result.get("data", result) if isinstance(result, dict) else result
    if isinstance(homes, dict):
        homes = homes.get("homes") or homes.get("content") or [homes]
    if not homes:
        print("Tài khoản này chưa thuộc nhà nào.")
        return

    for home in homes:
        home_id = home.get("id") or home.get("homeId")
        print(f"\n=== Nhà: {home.get('name') or home.get('homeName')}  ->  GESTURE_HOME_ID={home_id}")
        try:
            targets = client.get_json(f"/api/v1/homes/{home_id}/gesture-targets")
        except Exception as exc:
            print(f"  Không lấy được thiết bị cử chỉ (backend đã chạy bản mới có /gesture-targets chưa?): {exc}")
            continue
        devices = targets.get("devices") or []
        for dtype in DEVICE_TYPES:
            of_type = [d for d in devices if d.get("gestureType") == dtype]
            if not of_type:
                continue
            print(f"  {DEVICE_TYPE_NAMES_VI[dtype]}:")
            for d in of_type:
                flag = "mặc định" if d.get("defaultDevice") else "cần gán cử chỉ trong app"
                print(f"    - {d.get('name')} [{d.get('roomName') or 'chưa có phòng'}] id={d.get('id')} ({flag})")
        if not devices:
            print("  (không có thiết bị nào điều khiển được bằng cử chỉ)")
        scenes = targets.get("scenes") or []
        if scenes:
            print("  Kịch bản: " + ", ".join(str(sc.get("name")) for sc in scenes))
    print("\nĐặt GESTURE_HOME_ID=<id nhà> trong .env rồi chạy lại --mode gesture để dùng danh sách thiết bị này.")


def _face_components(settings: Settings, log: logging.Logger):
    """Backend client + gallery + profile sync of the Face AI (None when FACE_HOME_ID is missing)."""
    from .command.auth_client import AuthClient
    from .perception.face import service as face_service
    from .perception.face.sync import FaceBackendClient, FaceProfileSync

    home_id = face_service.face_home_id(settings)
    if not home_id:
        sys.exit("FACE_HOME_ID (hoặc GESTURE_HOME_ID) chưa đặt trong .env. Chạy `python -m app.main --mode devices` để xem id nhà.")
    for path in face_service.model_paths(settings):
        if not path.exists():
            sys.exit(f"Thiếu model Face AI: {path} -> chạy: python scripts/download_models.py")
    auth = AuthClient(
        base_url=settings.backend_base_url,
        token=settings.backend_token,
        email=settings.backend_email,
        password=settings.backend_password,
    )
    client = FaceBackendClient(settings.backend_base_url, auth)
    gallery = face_service.build_gallery(settings, home_id)
    sync = FaceProfileSync(
        client=client,
        home_id=home_id,
        gallery=gallery,
        engine_factory=lambda: face_service.build_engine(settings),
        training_config=face_service.training_config(settings),
        interval_seconds=float(settings.face.get("sync_seconds", 10)),
    )
    log.info("Face AI home %s: %d people in the local gallery", home_id, len(gallery))
    return home_id, client, gallery, sync


def _mode_face_train(settings: Settings) -> None:
    log = logging.getLogger("perception.face")
    _, _, gallery, sync = _face_components(settings, log)
    ok = sync.sync_once()
    print(f"Đồng bộ {'thành công' if ok else 'thất bại: ' + str(sync.last_error)}. "
          f"Gallery hiện có {len(gallery)} người:")
    for pid in gallery.profile_ids():
        ident = gallery.get(pid)
        print(f"  - {ident.name}: {len(ident.embeddings)} mẫu + {len(ident.adaptive)} mẫu tự học, "
              f"ngưỡng {ident.threshold:.2f}, chất lượng {ident.quality:.2f}")


def _mode_face(settings: Settings, dry_run: bool) -> None:
    import concurrent.futures
    import time

    from .perception.face import service as face_service
    from .perception.face.recognizer import RecognitionTracker, run_face_loop
    from .perception.face.sync import FaceBackendError

    log = logging.getLogger("perception.face")
    home_id, client, gallery, sync = _face_components(settings, log)
    camera_id = str(settings.face.get("camera_id") or "front-door")
    sync.sync_once()  # learn faces registered while the service was stopped before opening the camera
    sync.start()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    feedback: dict = {"text": "", "color": (0, 255, 255), "at": 0.0}

    def _set_feedback(text: str, color: tuple[int, int, int]) -> None:
        feedback.update(text=text, color=color, at=time.monotonic())

    def _report(profile_id: str | None, score: float) -> None:
        body = {"profileId": profile_id, "confidence": round(float(score), 4), "cameraId": camera_id}
        try:
            result = client.post_json(f"/api/v1/homes/{home_id}/face-recognitions", body) or {}
        except FaceBackendError as exc:
            log.warning("Face recognition report failed: %s", exc)
            _set_feedback(f"LOI BACKEND: {exc}", (0, 0, 255))
            return
        status = result.get("result")
        name = result.get("displayName") or ""
        log.info("Face report -> %s (%s): %s", status, name, result.get("message"))
        if status == "UNLOCKED":
            _set_feedback(f"DA MO CUA cho {name}", (0, 255, 0))
        elif profile_id:
            _set_feedback(f"{name}: {result.get('message') or status}", (0, 200, 255))

    def on_recognized(profile_id: str, score: float) -> None:
        name = (gallery.get(profile_id).name if gallery.get(profile_id) else profile_id[:8])
        if dry_run:
            log.info("[DRY-RUN] Recognized %s (score %.2f) -> would open the door", name, score)
            _set_feedback(f"[DRY-RUN] {name} {score:.2f}", (0, 255, 255))
            return
        _set_feedback(f"Nhan dien {name} -> dang mo cua...", (0, 165, 255))
        executor.submit(_report, profile_id, score)

    def on_unknown(score: float) -> None:
        log.info("Unknown person in front of the camera (best score %.2f)", score)
        if not dry_run:
            executor.submit(_report, None, score)

    def status_lines() -> list[str]:
        lines = []
        for info in sync.profiles.values():
            if info.status != "TRAINED":
                lines.append(f"{info.name}: {info.status}")
        if sync.last_error:
            lines.append("Backend: mat ket noi")
        return lines[:4]

    def feedback_provider():
        if feedback["text"] and time.monotonic() - feedback["at"] < 4.0:
            return feedback["text"], feedback["color"]
        return None

    try:
        run_face_loop(
            camera_index=face_service.camera_index(settings),
            engine=face_service.build_engine(settings),
            gallery=gallery,
            tracker=RecognitionTracker(face_service.tracker_config(settings)),
            on_recognized=on_recognized,
            on_unknown=on_unknown,
            self_learning=bool(settings.face.get("self_learning", True)),
            status_provider=status_lines,
            feedback_provider=feedback_provider,
        )
    finally:
        sync.stop()
        executor.shutdown(wait=False)


def _mode_face_local(settings: Settings, args: argparse.Namespace) -> None:
    from .perception.face.local_face import run_local_face

    run_local_face(settings, name=args.name, camera=args.camera, recognize_only=args.recognize_only,
                   enroll_only=args.enroll_only, interactive=not args.enroll_only, assume_yes=args.yes,
                   camera_index=args.camera_index)


def _mode_door(settings: Settings, args: argparse.Namespace) -> None:
    from .perception.face.door import run_door

    run_door(settings, camera=args.camera, camera_index=args.camera_index, dry_run=args.dry_run)


def _mode_study(settings: Settings, args: argparse.Namespace) -> None:
    from .study.mode import run_study

    run_study(settings, child=args.child, camera=args.camera, camera_index=args.camera_index)


def _mode_tv(settings: Settings, args: argparse.Namespace) -> None:
    from .tv.mode import run_tv

    run_tv(settings, camera=args.camera, camera_index=args.camera_index)


def _mode_garage(settings: Settings, args: argparse.Namespace) -> None:
    from .perception.plate.garage import run_garage

    run_garage(settings, camera=args.camera, camera_index=args.camera_index, dry_run=args.dry_run)


def _graceful_stop_on_break() -> None:
    """Cửa sổ trung tâm dừng camera bằng CTRL_BREAK -> thoát như bấm Q (đóng camera, lưu dữ liệu)."""
    import signal

    if hasattr(signal, "SIGBREAK"):
        def _raise(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGBREAK, _raise)


def main() -> None:
    parser = argparse.ArgumentParser(description="SYNA SmartHome OS - Gesture Perception Service")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["api", "camera", "gesture", "devices", "face", "face-train", "face-local",
                 "door", "study", "garage", "tv"],
        help="Execution mode",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Recognize gestures and log mappings without dispatching backend commands",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug level logs")
    parser.add_argument("--name", help="face-local: name of the person to register")
    parser.add_argument("--camera", choices=["auto", "realsense", "webcam"],
                        help="face-local: camera to use (default: config.yaml face.local.camera)")
    parser.add_argument("--recognize-only", action="store_true", help="face-local: skip registration")
    parser.add_argument("--enroll-only", action="store_true", help="face-local: register then exit (no console)")
    parser.add_argument("--yes", action="store_true", help="face-local: overwrite an existing name")
    parser.add_argument("--child", help="study: child whose study time is counted")
    parser.add_argument("--camera-index", type=int, help="webcam index (face-local / door / study / garage)")
    args = parser.parse_args()

    _setup_logging(args.verbose)
    _graceful_stop_on_break()
    from .live_frames import install_publisher

    install_publisher()  # bật từ app (biến PERCEPTION_LIVE_KEY): hình camera hiện cả trong app
    settings = load_settings()
    try:
        _run_mode(settings, args)
    except KeyboardInterrupt:
        logging.getLogger("perception.main").info("Đã dừng.")


def _run_mode(settings: Settings, args: argparse.Namespace) -> None:
    if args.mode == "api":
        _mode_api(settings)
    elif args.mode == "camera":
        _mode_camera(settings)
    elif args.mode == "gesture":
        _mode_gesture(settings, args.dry_run, args.camera, args.camera_index)
    elif args.mode == "devices":
        _mode_devices(settings)
    elif args.mode == "face":
        _mode_face(settings, args.dry_run)
    elif args.mode == "face-train":
        _mode_face_train(settings)
    elif args.mode == "face-local":
        _mode_face_local(settings, args)
    elif args.mode == "door":
        _mode_door(settings, args)
    elif args.mode == "study":
        _mode_study(settings, args)
    elif args.mode == "garage":
        _mode_garage(settings, args)
    elif args.mode == "tv":
        _mode_tv(settings, args)


if __name__ == "__main__":
    main()
