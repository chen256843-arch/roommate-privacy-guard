"""macOS replacements for the Windows-only pieces of Privacy Guard.

* Screen capture: ScreenCaptureKit (macOS 14+), CoreGraphics fallback.
  Privacy Guard's own windows (the blackout) are left out of the capture, so a
  screen recording during a blackout still shows what is behind it.
* Microphone: PortAudio through ``sounddevice`` (16-bit PCM).
* Merged video: H.264 frames through OpenCV, then AAC audio muxed in with
  AVFoundation (``afconvert`` + ``AVAssetExportSession``), all built in.
* Trash: ``NSFileManager.trashItemAtURL`` (restorable from the Trash).
* Blackout window: raised above the menu bar / Dock and onto every Space,
  including full-screen apps, and the app is activated so keys reach it.
* Mute: system output is muted while the blackout is up and restored after,
  so a video (e.g. from iPhone Mirroring) is not heard either.

Every function degrades quietly (returns False / raises a clear error) so a
missing permission never crashes detection.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path

import cv2
import numpy as np

IS_MAC = sys.platform == "darwin"
AAC_SAMPLE_RATES = (44100, 48000)


class WriterError(RuntimeError):
    pass


# ---- permissions (never prompt) ---------------------------------------------
def screen_capture_allowed() -> bool:
    if not IS_MAC:
        return False
    try:
        import Quartz

        return bool(Quartz.CGPreflightScreenCaptureAccess())
    except Exception:
        return False


def request_screen_capture() -> bool:
    """Ask once for Screen Recording permission (shows the system prompt)."""
    try:
        import Quartz

        return bool(Quartz.CGRequestScreenCaptureAccess())
    except Exception:
        return False


def media_status(kind: str) -> str:
    """'authorized' / 'denied' / 'restricted' / 'undetermined' for camera or mic."""
    try:
        import AVFoundation as AV

        media = AV.AVMediaTypeVideo if kind == "camera" else AV.AVMediaTypeAudio
        code = AV.AVCaptureDevice.authorizationStatusForMediaType_(media)
    except Exception:
        return "undetermined"
    return {0: "undetermined", 1: "restricted", 2: "denied", 3: "authorized"}.get(int(code), "undetermined")


def ensure_media_access(kind: str, timeout: float = 120.0) -> bool:
    """Ask for camera/mic access if never asked (system prompt); True if allowed."""
    status = media_status(kind)
    if status != "undetermined":
        return status == "authorized"
    try:
        import AVFoundation as AV

        media = AV.AVMediaTypeVideo if kind == "camera" else AV.AVMediaTypeAudio
        done = threading.Event()
        box = {"ok": False}

        def handler(granted):
            box["ok"] = bool(granted)
            done.set()

        AV.AVCaptureDevice.requestAccessForMediaType_completionHandler_(media, handler)
        done.wait(timeout)
        return box["ok"]
    except Exception:
        return True  # let the capture attempt report the real problem


def camera_names() -> list[str]:
    """Camera names in OpenCV's AVFoundation index order (no permission needed)."""
    if not IS_MAC:
        return []
    try:
        import AVFoundation as AV

        devices = list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeVideo) or [])
        devices += list(AV.AVCaptureDevice.devicesWithMediaType_(AV.AVMediaTypeMuxed) or [])
        return [str(d.localizedName()) for d in devices]
    except Exception:
        return []


def open_privacy_settings(pane: str) -> None:
    """Open System Settings at Privacy & Security -> camera / microphone / screen."""
    anchor = {"camera": "Privacy_Camera", "mic": "Privacy_Microphone",
              "screen": "Privacy_ScreenCapture"}.get(pane, "")
    url = "x-apple.systempreferences:com.apple.preference.security"
    if anchor:
        url += "?" + anchor
    try:
        subprocess.Popen(["open", url])
    except Exception:
        pass


# ---- screen capture ---------------------------------------------------------
def _cgimage_to_bgr(image) -> np.ndarray:
    import Quartz

    width = Quartz.CGImageGetWidth(image)
    height = Quartz.CGImageGetHeight(image)
    stride = Quartz.CGImageGetBytesPerRow(image)
    data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(image))
    array = np.frombuffer(bytes(data), dtype=np.uint8)
    array = array[: stride * height].reshape(height, stride)[:, : width * 4].reshape(height, width, 4)
    return np.ascontiguousarray(array[:, :, :3])  # BGRA -> BGR (little-endian ARGB)


def _display_layout() -> list[tuple[int, int, int, int, int]]:
    """[(display_id, x, y, w, h)] in points, origin top-left of the main display."""
    import Quartz

    err, ids, count = Quartz.CGGetActiveDisplayList(16, None, None)
    if err or not count:
        return [(Quartz.CGMainDisplayID(), 0, 0, 0, 0)]
    layout = []
    for display in ids[:count]:
        b = Quartz.CGDisplayBounds(display)
        layout.append((int(display), int(b.origin.x), int(b.origin.y),
                       int(b.size.width), int(b.size.height)))
    return layout


def _stitch(parts: list[tuple[int, int, int, int, np.ndarray]]) -> np.ndarray:
    """Place per-display images on one canvas like the virtual desktop."""
    if len(parts) == 1:
        return parts[0][4]
    # Scale every display to its own pixel density; use the largest density.
    scale = max(img.shape[1] / max(1, w) for _, _, w, _, img in parts)
    left = min(x for x, _, _, _, _ in parts)
    top = min(y for _, y, _, _, _ in parts)
    right = max(x + w for x, _, w, _, _ in parts)
    bottom = max(y + h for _, y, _, h, _ in parts)
    canvas = np.zeros((int(round((bottom - top) * scale)), int(round((right - left) * scale)), 3), np.uint8)
    for x, y, w, h, img in parts:
        cx, cy = int(round((x - left) * scale)), int(round((y - top) * scale))
        cw, ch = int(round(w * scale)), int(round(h * scale))
        cw, ch = min(cw, canvas.shape[1] - cx), min(ch, canvas.shape[0] - cy)
        if cw > 0 and ch > 0:
            if (img.shape[1], img.shape[0]) != (cw, ch):
                img = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
            canvas[cy:cy + ch, cx:cx + cw] = img[:ch, :cw]
    return canvas


class _SCKGrabber:
    """ScreenCaptureKit screenshots of every display, excluding this app."""

    def __init__(self) -> None:
        import ScreenCaptureKit  # noqa: F401  (raise early when unavailable)

        self._content = None
        self._lock = threading.Lock()

    def _wait(self, starter, timeout=3.0):
        done = threading.Event()
        box = {}

        def handler(result, error):
            box["result"], box["error"] = result, error
            done.set()

        starter(handler)
        if not done.wait(timeout):
            raise TimeoutError("截屏超时")
        if box.get("error") is not None or box.get("result") is None:
            raise RuntimeError(f"截屏失败：{box.get('error')}")
        return box["result"]

    def _shareable(self, refresh=False):
        import ScreenCaptureKit as SCK

        if self._content is None or refresh:
            self._content = self._wait(
                lambda h: SCK.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
                    False, True, h))
        return self._content

    def grab(self) -> np.ndarray:
        import ScreenCaptureKit as SCK

        with self._lock:
            try:
                return self._grab_all(self._shareable())
            except Exception:
                return self._grab_all(self._shareable(refresh=True))

    def _grab_all(self, content) -> np.ndarray:
        import ScreenCaptureKit as SCK

        pid = os.getpid()
        mine = [a for a in content.applications() if int(a.processID()) == pid]
        parts = []
        bounds = {d: (x, y, w, h) for d, x, y, w, h in _display_layout()}
        for display in content.displays():
            did = int(display.displayID())
            flt = SCK.SCContentFilter.alloc().initWithDisplay_excludingApplications_exceptingWindows_(
                display, mine, [])
            config = SCK.SCStreamConfiguration.alloc().init()
            scale = 2
            try:
                scale = max(1, int(round(flt.pointPixelScale())))
            except Exception:
                pass
            config.setWidth_(int(display.width()) * scale)
            config.setHeight_(int(display.height()) * scale)
            config.setShowsCursor_(True)
            image = self._wait(
                lambda h: SCK.SCScreenshotManager.captureImageWithFilter_configuration_completionHandler_(
                    flt, config, h))
            x, y, w, h = bounds.get(did, (0, 0, int(display.width()), int(display.height())))
            parts.append((x, y, w, h, _cgimage_to_bgr(image)))
        if not parts:
            raise RuntimeError("没有可截取的屏幕")
        return _stitch(parts)


def _grab_cg() -> np.ndarray:
    import Quartz

    parts = []
    for display, x, y, w, h in _display_layout():
        image = Quartz.CGDisplayCreateImage(display)
        if image is None:
            continue
        parts.append((x, y, w or Quartz.CGImageGetWidth(image), h or Quartz.CGImageGetHeight(image),
                      _cgimage_to_bgr(image)))
    if not parts:
        raise RuntimeError("截屏失败：请在「系统设置 → 隐私与安全性 → 录屏与系统录音」中允许隐私卫士")
    return _stitch(parts)


_grabber = None
_grabber_lock = threading.Lock()


def grab_screen() -> np.ndarray:
    """Capture every display as one BGR image (this app's windows left out)."""
    global _grabber
    if not IS_MAC:
        raise RuntimeError("仅支持 macOS")
    if not screen_capture_allowed():
        raise PermissionError("没有录屏权限：请在「系统设置 → 隐私与安全性 → 录屏与系统录音」中允许隐私卫士")
    with _grabber_lock:
        if _grabber is None:
            try:
                _grabber = _SCKGrabber()
            except Exception:
                _grabber = False
    if _grabber:
        try:
            return _grabber.grab()
        except Exception:
            pass
    return _grab_cg()


# ---- microphone -------------------------------------------------------------
class MacAudioSource:
    """Default microphone through PortAudio (``sounddevice``), 16-bit PCM.

    Same contract as the Windows source: :meth:`read` returns the next block of
    bytes or ``None``; :meth:`close` stops and returns what is left.
    """

    def __init__(self, sample_rate: int = 16000, channels: int = 1, block_seconds: float = 0.1) -> None:
        if media_status("mic") in ("denied", "restricted"):
            raise RuntimeError("没有麦克风权限：请在「系统设置 → 隐私与安全性 → 麦克风」中允许隐私卫士")
        try:
            import sounddevice as sd
        except Exception as exc:
            raise RuntimeError(f"录音组件不可用：{exc}") from exc
        self._queue: queue.Queue = queue.Queue()

        def callback(indata, frames, time_info, status):
            self._queue.put(bytes(indata))

        try:
            self._stream = sd.RawInputStream(
                samplerate=sample_rate, channels=channels, dtype="int16",
                blocksize=max(1, int(sample_rate * block_seconds)), callback=callback)
            self._stream.start()
        except Exception as exc:
            self._stream = None
            raise RuntimeError(f"无法打开麦克风：{exc}。请检查麦克风权限。") from exc

    def read(self) -> bytes | None:
        try:
            return self._queue.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> bytes:
        if self._stream is None:
            return b""
        try:
            self._stream.stop()
            self._stream.close()
        finally:
            self._stream = None
        tail = []
        while True:
            try:
                tail.append(self._queue.get_nowait())
            except queue.Empty:
                break
        return b"".join(tail)


# ---- merged video writer (H.264 + AAC) --------------------------------------
def _run_quiet(args: list[str], timeout: float = 600) -> None:
    result = subprocess.run(args, capture_output=True, timeout=timeout)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).decode("utf-8", "replace").strip()
        raise WriterError(f"{Path(args[0]).name} 失败：{detail[:200]}")


def _mux_av(video: Path, audio: Path, output: Path, timeout: float = 600) -> None:
    """Put an H.264 video file and an AAC (.m4a) file into one mp4 (no re-encode)."""
    import AVFoundation as AV
    import CoreMedia as CM
    from Foundation import NSURL

    def asset(path):
        return AV.AVURLAsset.URLAssetWithURL_options_(NSURL.fileURLWithPath_(str(path)), None)

    video_asset, audio_asset = asset(video), asset(audio)
    v_tracks = video_asset.tracksWithMediaType_(AV.AVMediaTypeVideo)
    a_tracks = audio_asset.tracksWithMediaType_(AV.AVMediaTypeAudio)
    if not v_tracks:
        raise WriterError("合成：读不到画面轨")
    if not a_tracks:
        raise WriterError("合成：读不到音轨")
    composition = AV.AVMutableComposition.composition()
    duration = video_asset.duration()
    span = CM.CMTimeRangeMake(CM.kCMTimeZero, duration)
    v_out = composition.addMutableTrackWithMediaType_preferredTrackID_(AV.AVMediaTypeVideo, 0)
    ok, err = v_out.insertTimeRange_ofTrack_atTime_error_(span, v_tracks[0], CM.kCMTimeZero, None)
    if not ok:
        raise WriterError(f"合成画面失败：{err}")
    a_duration = audio_asset.duration()
    if CM.CMTimeCompare(a_duration, duration) > 0:
        a_duration = duration
    a_out = composition.addMutableTrackWithMediaType_preferredTrackID_(AV.AVMediaTypeAudio, 0)
    ok, err = a_out.insertTimeRange_ofTrack_atTime_error_(
        CM.CMTimeRangeMake(CM.kCMTimeZero, a_duration), a_tracks[0], CM.kCMTimeZero, None)
    if not ok:
        raise WriterError(f"合成录音失败：{err}")
    export = AV.AVAssetExportSession.alloc().initWithAsset_presetName_(
        composition, AV.AVAssetExportPresetPassthrough)
    if export is None:
        raise WriterError("无法创建导出任务")
    export.setOutputURL_(NSURL.fileURLWithPath_(str(output)))
    export.setOutputFileType_(AV.AVFileTypeMPEG4)
    done = threading.Event()
    export.exportAsynchronouslyWithCompletionHandler_(lambda: done.set())
    if not done.wait(timeout):
        export.cancelExport()
        raise WriterError("合成导出超时")
    if export.status() != AV.AVAssetExportSessionStatusCompleted:
        raise WriterError(f"合成导出失败：{export.error()}")


class AVVideoWriter:
    """Write BGR frames (and optional mono PCM) to an H.264/AAC mp4 on macOS.

    Same interface as the Windows Media Foundation writer used by
    :func:`privacy_guard.merge.merge_session`.
    """

    def __init__(self, path: Path, width: int, height: int, fps: float = 10.0,
                 bitrate: int | None = None, audio_rate: int | None = None,
                 audio_channels: int = 1) -> None:
        if not IS_MAC:
            raise WriterError("仅在 macOS 上可用")
        if width % 2 or height % 2 or width < 16 or height < 16:
            raise WriterError(f"视频尺寸须为偶数且不小于 16：{width}x{height}")
        if audio_rate is not None and audio_rate not in AAC_SAMPLE_RATES:
            raise WriterError(f"AAC 采样率须为 44100 或 48000：{audio_rate}")
        if audio_rate is not None and not Path("/usr/bin/afconvert").exists():
            raise WriterError("本机没有 afconvert，无法编码音频")
        self.path = Path(path)
        self.width, self.height = int(width), int(height)
        self.fps = float(fps)
        self.audio_rate = audio_rate
        self.audio_channels = int(audio_channels)
        self.frames = 0
        self.audio_samples = 0
        self._tmp = Path(tempfile.mkdtemp(prefix="pg-merge-", dir=self.path.parent))
        self._video_path = self._tmp / "video.mp4" if audio_rate else self.path
        self._video = cv2.VideoWriter(str(self._video_path), cv2.VideoWriter_fourcc(*"avc1"),
                                      self.fps, (self.width, self.height))
        if not self._video.isOpened():
            self._cleanup()
            raise WriterError("无法创建 H.264 视频")
        self._wav = None
        if audio_rate:
            self._wav = wave.open(str(self._tmp / "audio.wav"), "wb")
            self._wav.setnchannels(self.audio_channels)
            self._wav.setsampwidth(2)
            self._wav.setframerate(audio_rate)

    def write_frame(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        self._video.write(np.ascontiguousarray(frame))
        self.frames += 1

    def write_audio(self, pcm: np.ndarray) -> None:
        if self._wav is None:
            raise WriterError("这个写入器没有音轨")
        data = np.ascontiguousarray(pcm, dtype=np.int16)
        self._wav.writeframes(data.tobytes())
        self.audio_samples += data.size // self.audio_channels

    @property
    def video_seconds(self) -> float:
        return self.frames / self.fps

    @property
    def audio_seconds(self) -> float:
        return self.audio_samples / self.audio_rate if self.audio_rate else 0.0

    def close(self) -> None:
        try:
            self._video.release()
            if self._wav is not None:
                self._wav.close()
                self._wav = None
                m4a = self._tmp / "audio.m4a"
                _run_quiet(["/usr/bin/afconvert", "-f", "m4af", "-d", f"aac@{self.audio_rate}",
                            "-b", "128000", str(self._tmp / "audio.wav"), str(m4a)])
                if self.path.exists():
                    self.path.unlink()
                _mux_av(self._video_path, m4a, self.path)
        finally:
            self._cleanup()

    def abort(self) -> None:
        try:
            self._video.release()
            if self._wav is not None:
                self._wav.close()
                self._wav = None
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        import shutil

        shutil.rmtree(self._tmp, ignore_errors=True)


# ---- Trash ------------------------------------------------------------------
def has_trash(path: Path) -> bool:
    """True on a local volume (internal disk or USB drive); network shares have no Trash."""
    if not IS_MAC:
        return False
    try:
        from Foundation import NSURL, NSURLVolumeIsLocalKey

        target = Path(path).resolve()
        while not target.exists() and target.parent != target:
            target = target.parent
        ok, value, _ = NSURL.fileURLWithPath_(str(target)).getResourceValue_forKey_error_(
            None, NSURLVolumeIsLocalKey, None)
        return bool(ok and value)
    except Exception:
        return False


def move_to_trash(paths: list[Path]) -> bool:
    """Move files to the Trash; False (nothing more done) where there is none."""
    paths = [Path(p) for p in paths if Path(p).exists()]
    if not paths:
        return True
    if not IS_MAC:
        return False
    try:
        from Foundation import NSFileManager, NSURL
    except Exception:
        return False
    manager = NSFileManager.defaultManager()
    for path in paths:
        ok, _, _ = manager.trashItemAtURL_resultingItemURL_error_(
            NSURL.fileURLWithPath_(str(path.resolve())), None, None)
        if not ok:
            return False
    return not any(p.exists() for p in paths)


# ---- blackout window --------------------------------------------------------
def _ns_window(widget):
    import objc

    view = objc.objc_object(c_void_p=int(widget.winId()))  # creates it if needed
    return view.window()


def prepare_cover_window(widget) -> None:
    """Make a Qt top-level a cover panel. Call BEFORE the first ``show()``.

    The cover is a *non-activating* panel (like Spotlight): it becomes the key
    window and receives key presses while the app in front (the video) stays
    the frontmost app, so Stage Manager does not swap windows on cover/uncover
    and the main Privacy Guard window is never pulled forward. macOS only
    honours the non-activating flag if it is set before the window is shown.
    It sits above the menu bar and Dock, on every Space and full-screen app.
    """
    _prepare_panel(widget, "NSScreenSaverWindowLevel", wants_keys=True)


def prepare_mini_window(widget) -> None:
    """Mini mode: a small panel floating above normal windows on every Space.

    Same non-activating trick as the cover, so clicking or dragging it never
    brings Privacy Guard to the front (iPhone Mirroring stays in front and
    Stage Manager does not switch). Call BEFORE the first ``show()``.
    """
    _prepare_panel(widget, "NSFloatingWindowLevel", wants_keys=False)


def _prepare_panel(widget, level: str, wants_keys: bool) -> None:
    if not IS_MAC:
        return
    try:
        import AppKit

        window = _ns_window(widget)
        if window is None:
            return
        if window.isKindOfClass_(AppKit.NSPanel):
            window.setStyleMask_(window.styleMask() | AppKit.NSWindowStyleMaskNonactivatingPanel)
            window.setBecomesKeyOnlyIfNeeded_(not wants_keys)
            window.setFloatingPanel_(True)
        if window.respondsToSelector_(b"_setPreventsActivation:"):
            window._setPreventsActivation_(True)  # belt and braces for the flag above
        window.setLevel_(getattr(AppKit, level))
        window.setCollectionBehavior_(
            AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
            | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
            | AppKit.NSWindowCollectionBehaviorStationary
            | AppKit.NSWindowCollectionBehaviorIgnoresCycle)
        if hasattr(window, "setHidesOnDeactivate_"):
            window.setHidesOnDeactivate_(False)
        window.setSharingType_(AppKit.NSWindowSharingNone)  # keep it out of screen captures
    except Exception:
        pass


def window_on_screen(widget) -> bool:
    """False when the window is fully hidden (covered, other Space, asleep)."""
    if not IS_MAC:
        return True
    try:
        import AppKit

        window = _ns_window(widget)
        if window is None:
            return True
        return bool(window.occlusionState() & AppKit.NSWindowOcclusionStateVisible)
    except Exception:
        return True


def raise_blackout_window(widget) -> None:
    """Bring a shown cover to the front and make it take key presses."""
    if not IS_MAC:
        return
    try:
        window = _ns_window(widget)
        if window is None:
            return
        window.orderFrontRegardless()
        window.makeKeyWindow()
    except Exception:
        pass


def activate_app() -> None:
    if not IS_MAC:
        return
    try:
        import AppKit

        AppKit.NSApplication.sharedApplication().activateIgnoringOtherApps_(True)
    except Exception:
        pass


# ---- system mute ------------------------------------------------------------
class SystemMute:
    """Mute the system output while the blackout is up, then restore it.

    Only unmutes if this class muted it (a user who was already muted stays
    muted). Runs ``osascript`` off the GUI thread.
    """

    def __init__(self, runner=None) -> None:
        self._runner = runner or self._osascript
        self._we_muted = False
        self._lock = threading.Lock()

    @staticmethod
    def _osascript(script: str) -> str:
        result = subprocess.run(["/usr/bin/osascript", "-e", script], capture_output=True, timeout=5)
        return result.stdout.decode("utf-8", "replace").strip()

    def mute(self, background: bool = True) -> None:
        if background:
            threading.Thread(target=self._mute, daemon=True).start()
        else:
            self._mute()

    def unmute(self, background: bool = True) -> None:
        if background:
            threading.Thread(target=self._unmute, daemon=True).start()
        else:
            self._unmute()

    def _mute(self) -> None:
        with self._lock:
            if self._we_muted:
                return
            try:
                if self._runner("output muted of (get volume settings)") == "true":
                    return
                self._runner("set volume output muted true")
                self._we_muted = True
            except Exception:
                pass

    def _unmute(self) -> None:
        with self._lock:
            if not self._we_muted:
                return
            self._we_muted = False
            try:
                self._runner("set volume output muted false")
            except Exception:
                pass

    @property
    def muted_by_us(self) -> bool:
        return self._we_muted


# ---- hide the video app while covered ---------------------------------------
MIRRORING_BUNDLE_IDS = ("com.apple.ScreenContinuity",)  # iPhone Mirroring


class AppHider:
    """Hide given apps (iPhone Mirroring) while covered; restore them after.

    Also remembers which app was in front so focus goes back to it (e.g. the
    video) when the cover closes. Only apps this class hid are unhidden.
    """

    def __init__(self, bundle_ids=MIRRORING_BUNDLE_IDS, workspace=None) -> None:
        self.bundle_ids = tuple(bundle_ids)
        self._workspace = workspace
        self._hidden: list = []
        self._front = None

    def _ws(self):
        if self._workspace is None:
            import AppKit

            self._workspace = AppKit.NSWorkspace.sharedWorkspace()
        return self._workspace

    def remember_front(self) -> None:
        try:
            import os as _os

            front = self._ws().frontmostApplication()
            if front is not None and int(front.processIdentifier()) != _os.getpid():
                self._front = front
        except Exception:
            self._front = None

    def hide(self) -> int:
        # NSRunningApplication.hide() on another app returns NO even though the
        # request goes through (it is asynchronous), so the return value is
        # ignored: every app asked to hide is remembered and unhidden later.
        count = 0
        try:
            mine = {int(a.processIdentifier()) for a in self._hidden}
            for app in self._ws().runningApplications():
                if str(app.bundleIdentifier() or "") not in self.bundle_ids:
                    continue
                if app.isHidden() or int(app.processIdentifier()) in mine:
                    continue
                app.hide()
                self._hidden.append(app)
                count += 1
        except Exception:
            pass
        return count

    def restore(self) -> bool:
        """Unhide and refocus. True when windows will move (Stage Manager
        animates the switch), so the caller can keep the cover up meanwhile."""
        hidden, self._hidden = self._hidden, []
        front, self._front = self._front, None
        moved = False
        for app in hidden:
            try:
                app.unhide()
                moved = True
            except Exception:
                pass
        if front is not None:
            try:
                if not front.isActive():  # e.g. hiding the video app moved focus
                    front.activateWithOptions_(0)
                    moved = True
            except Exception:
                pass
        return moved


# ---- global hot key (Carbon; needs no Accessibility permission) --------------
_CMD, _SHIFT, _OPT, _CTRL = 0x100, 0x200, 0x800, 0x1000
HOTKEYS = {
    # name: (label, virtual key code, Carbon modifiers)
    "ctrl_cmd_b": ("⌃⌘B", 0x0B, _CTRL | _CMD),
    "ctrl_opt_b": ("⌃⌥B", 0x0B, _CTRL | _OPT),
    "ctrl_opt_cmd_h": ("⌃⌥⌘H", 0x04, _CTRL | _OPT | _CMD),
    "off": ("关闭", None, 0),
}
DEFAULT_HOTKEY = "ctrl_cmd_b"


class GlobalHotKey:
    """One system-wide shortcut that calls ``callback`` on the main thread."""

    def __init__(self, callback) -> None:
        import ctypes

        self._ct = ctypes
        self.callback = callback
        self._carbon = ctypes.CDLL("/System/Library/Frameworks/Carbon.framework/Carbon")
        c = self._carbon

        class EventTypeSpec(ctypes.Structure):
            _fields_ = [("eventClass", ctypes.c_uint32), ("eventKind", ctypes.c_uint32)]

        class EventHotKeyID(ctypes.Structure):
            _fields_ = [("signature", ctypes.c_uint32), ("id", ctypes.c_uint32)]

        self._HotKeyID = EventHotKeyID
        c.GetApplicationEventTarget.restype = ctypes.c_void_p
        c.InstallEventHandler.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong,
                                          ctypes.POINTER(EventTypeSpec), ctypes.c_void_p,
                                          ctypes.POINTER(ctypes.c_void_p)]
        c.InstallEventHandler.restype = ctypes.c_int32
        c.RegisterEventHotKey.argtypes = [ctypes.c_uint32, ctypes.c_uint32, EventHotKeyID,
                                          ctypes.c_void_p, ctypes.c_uint32,
                                          ctypes.POINTER(ctypes.c_void_p)]
        c.RegisterEventHotKey.restype = ctypes.c_int32
        c.UnregisterEventHotKey.argtypes = [ctypes.c_void_p]
        c.UnregisterEventHotKey.restype = ctypes.c_int32

        proto = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)

        def on_event(_call, _event, _data):
            try:
                self.callback()
            except Exception:
                pass
            return 0

        self._handler = proto(on_event)  # keep a reference: Carbon holds the pointer
        spec = EventTypeSpec(int.from_bytes(b"keyb", "big"), 5)  # kEventHotKeyPressed
        self._handler_ref = ctypes.c_void_p()
        status = c.InstallEventHandler(c.GetApplicationEventTarget(),
                                       ctypes.cast(self._handler, ctypes.c_void_p), 1,
                                       ctypes.byref(spec), None, ctypes.byref(self._handler_ref))
        if status != 0:
            raise RuntimeError(f"无法安装快捷键（错误码 {status}）")
        self._ref = None
        self.name = "off"

    def set(self, name: str) -> str:
        """Register ``name`` from :data:`HOTKEYS`; returns '' or an error message."""
        self.clear()
        label, code, mods = HOTKEYS.get(name, HOTKEYS["off"])
        if code is None:
            return ""
        ref = self._ct.c_void_p()
        status = self._carbon.RegisterEventHotKey(
            code, mods, self._HotKeyID(int.from_bytes(b"PGrd", "big"), 1),
            self._carbon.GetApplicationEventTarget(), 0, self._ct.byref(ref))
        if status != 0:
            return f"{label} 已被别的程序占用，请换一个"
        self._ref = ref
        self.name = name
        return ""

    def clear(self) -> None:
        if self._ref is not None:
            self._carbon.UnregisterEventHotKey(self._ref)
            self._ref = None
        self.name = "off"


# ---- "Someone is using the computer": input, lock state, sleep, login ------

def seconds_since_input() -> float | None:
    """Seconds since the last keyboard / trackpad / mouse event (no permission
    needed: it only reads the system idle time, never the keys)."""
    if not IS_MAC:
        return None
    try:
        import Quartz

        return float(Quartz.CGEventSourceSecondsSinceLastEventType(
            Quartz.kCGEventSourceStateHIDSystemState, Quartz.kCGAnyInputEventType))
    except Exception:
        return None


def screen_locked() -> bool:
    """Whether the login window / lock screen is up (nobody can use the Mac)."""
    if not IS_MAC:
        return False
    try:
        import Quartz

        session = Quartz.CGSessionCopyCurrentDictionary() or {}
        return bool(session.get("CGSSessionScreenIsLocked", False)) or not bool(
            session.get("kCGSSessionOnConsoleKey", True))
    except Exception:
        return False


def sleep_now(runner=None) -> bool:
    """Put the Mac to sleep right away (``pmset sleepnow``, no admin rights)."""
    run = runner or (lambda args: subprocess.run(
        args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False))
    try:
        run(["/usr/bin/pmset", "sleepnow"])
        return True
    except Exception:
        return False


def _uptime_gap() -> float:
    """Seconds the Mac has slept since boot.

    ``time.monotonic`` stops while the Mac sleeps, ``CLOCK_MONOTONIC_RAW``
    keeps counting, and neither moves when the wall clock is changed.
    """
    import time

    return time.clock_gettime(time.CLOCK_MONOTONIC_RAW) - time.monotonic()


class SleepWatcher:
    """Notice a sleep / wake by polling (call :meth:`woke` every few seconds)."""

    MIN_SLEEP_SECONDS = 5.0

    def __init__(self, gap_fn=None) -> None:
        self._gap_fn = gap_fn or _uptime_gap
        self._last = self._gap_fn()

    def woke(self) -> bool:
        gap = self._gap_fn()
        slept = gap - self._last >= self.MIN_SLEEP_SECONDS
        self._last = gap
        return slept


LAUNCH_AGENT_LABEL = "com.roommate.privacyguard.login"
LOGIN_ARG = "--login"


def launch_agent_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LAUNCH_AGENT_LABEL}.plist"


def app_bundle_path() -> Path | None:
    """The running .app bundle, or ``None`` when running from source."""
    if not getattr(sys, "frozen", False):
        return None
    for parent in Path(sys.executable).resolve().parents:
        if parent.suffix == ".app":
            return parent
    return None


# Run by launchd at login and every 30 s (launchd runs a missed interval right
# after a wake). It only acts when something happened since its last run: a new
# boot, a new login (loginwindow's pid) or a wake. Then, if Privacy Guard is not
# already running, it starts it in the background; the app itself decides
# whether to stay (自启 on, or an intruder lockdown pending) or quit at once.
# The script reads the same two answers from settings.json first, so nothing
# is started at all when neither applies (no Dock icon flashing up).
# An app that is already running is never touched, so a wake never pops its
# window up.
_AGENT_SCRIPT = """\
STAMP={stamp}
key() {{ /usr/sbin/sysctl -n "$1" 2>/dev/null | /usr/bin/sed -E 's/^. sec = ([0-9]+).*/\\1/'; }}
now="$(key kern.boottime) $(key kern.waketime) $(/usr/bin/pgrep -x loginwindow | /usr/bin/head -1)"
[ "$now" = "$(/bin/cat "$STAMP" 2>/dev/null)" ] && exit 0
/bin/mkdir -p "$(/usr/bin/dirname "$STAMP")" && echo "$now" > "$STAMP"
get() {{ /usr/bin/plutil -extract "$1" raw -o - {settings} 2>/dev/null; }}
[ "$(get autostart)" = true ] || {{ [ "$(get lockdown_pending)" = true ] && [ "$(get intruder_enabled)" = true ]; }} || exit 0
/usr/bin/pgrep -f {process} >/dev/null && exit 0
exec /usr/bin/open -g -a {bundle} --args {arg}
"""


def _sh_quote(text: str) -> str:
    return "'" + str(text).replace("'", "'\\''") + "'"


def launch_agent_script(bundle: Path, stamp: Path, settings: Path | None = None) -> str:
    settings = settings or (Path.home() / "PrivacyGuard" / "settings.json")
    return _AGENT_SCRIPT.format(
        stamp=_sh_quote(stamp), bundle=_sh_quote(bundle), settings=_sh_quote(settings),
        process=_sh_quote(f"{Path(bundle).name}/Contents/MacOS/"), arg=LOGIN_ARG)


def install_launch_agent(bundle: Path | None = None, path: Path | None = None,
                         stamp: Path | None = None, settings: Path | None = None) -> bool:
    """Start Privacy Guard in the background at login and after a wake.

    Used by 开机自启 and by 防动电脑. Returns False when not running as an app.
    """
    import plistlib

    bundle = bundle or app_bundle_path()
    if bundle is None:
        return False
    path = path or launch_agent_path()
    settings = Path(settings) if settings else Path.home() / "PrivacyGuard" / "settings.json"
    stamp = stamp or settings.with_name(".autostart-stamp")
    data = {
        "Label": LAUNCH_AGENT_LABEL,
        "ProgramArguments": ["/bin/sh", "-c", launch_agent_script(Path(bundle), Path(stamp), settings)],
        "RunAtLoad": True,
        "StartInterval": 30,
        "ProcessType": "Background",
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and plistlib.loads(path.read_bytes()) == data:
            return True
        path.write_bytes(plistlib.dumps(data))
        return True
    except Exception:
        return False


def remove_launch_agent(path: Path | None = None) -> None:
    path = path or launch_agent_path()
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except Exception:
        pass
