"""Merge one recording session (camera, screen, microphone) into one video.

A session folder holds ``camera.mp4``, ``screen.mp4`` and ``audio*.wav`` as
separate tracks. :func:`merge_session` lines them up on a shared timeline and
writes ``合成.mp4``: the screen fills the picture with the camera as a
picture-in-picture in the bottom-right corner (camera alone fills the picture
when there is no screen track), plus the microphone audio.

Alignment uses ``timeline.json`` (start time of each track, written while
recording). Older folders without it are aligned by their end, since all
tracks of a session stop together.

The merged file is written to a temporary name, then checked (decodable,
expected frame count, audio track present when audio was merged). Only after
that are the source files moved to the Recycle Bin / macOS Trash -- and only
on a local drive, where it really exists; elsewhere they are kept.
"""

from __future__ import annotations

import json
import os
import queue
import struct
import sys
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

if sys.platform == "darwin":
    # macOS: H.264 via OpenCV + AAC muxed with AVFoundation (both built in).
    from .macos import AAC_SAMPLE_RATES, AVVideoWriter as MFVideoWriter, WriterError as MFError
else:
    from .mfwriter import AAC_SAMPLE_RATES, MFError, MFVideoWriter
from .recording import TIMELINE_NAME

MERGED_NAME = "合成.mp4"
MERGE_FPS = 10.0
CAMERA_FILE = "camera.mp4"
SCREEN_FILE = "screen.mp4"
PIP_WIDTH_RATIO = 0.25
PIP_MAX_HEIGHT_RATIO = 0.45
AUDIO_RATE = 48000


@dataclass
class MergeResult:
    folder: Path
    ok: bool
    message: str
    output: Path | None = None
    with_audio: bool = False
    recycled: list = field(default_factory=list)
    kept: list = field(default_factory=list)
    skipped: bool = False  # nothing to merge (not an error)


# ---- discovery --------------------------------------------------------------
def session_tracks(folder: Path) -> tuple[Path | None, Path | None, list[Path]]:
    folder = Path(folder)
    camera = folder / CAMERA_FILE
    screen = folder / SCREEN_FILE
    audio = sorted(p for p in folder.glob("audio*.wav") if p.is_file())
    return (
        camera if camera.is_file() else None,
        screen if screen.is_file() else None,
        audio,
    )


def already_merged(folder: Path) -> bool:
    return any(Path(folder).glob("合成*.mp4"))


def is_mergeable(folder: Path) -> bool:
    """True when the folder has at least two tracks and no merged video yet."""
    if already_merged(folder):
        return False
    camera, screen, audio = session_tracks(folder)
    return (camera is not None or screen is not None) and (
        int(camera is not None) + int(screen is not None) + len(audio) >= 2
    )


def find_sessions(root: Path) -> list[Path]:
    """The folder itself if mergeable, else its mergeable sub-folders."""
    root = Path(root)
    if is_mergeable(root):
        return [root]
    try:
        children = sorted(p for p in root.iterdir() if p.is_dir())
    except OSError:
        return []
    return [p for p in children if is_mergeable(p)]


# ---- track readers ----------------------------------------------------------
class _VideoTrack:
    """Sequential reader returning the frame shown at a given time."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise RuntimeError(f"无法读取 {path.name}（文件可能还没写完或已损坏）")
        self.fps = self.capture.get(cv2.CAP_PROP_FPS) or MERGE_FPS
        self.count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self.count <= 0 or self.width <= 0:
            raise RuntimeError(f"{path.name} 没有画面")
        self.offset = 0.0
        self.index = -1
        self.frame = None

    @property
    def duration(self) -> float:
        return self.count / self.fps

    def at(self, t: float):
        if t < self.offset - 1e-6:
            return None
        want = min(int((t - self.offset) * self.fps + 1e-6), self.count - 1)
        while self.index < want:
            ok, frame = self.capture.read()
            if not ok or frame is None:
                self.count = self.index + 1  # header over-reported; hold last
                break
            self.index += 1
            self.frame = frame
        return self.frame

    def close(self) -> None:
        self.capture.release()


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Mono int16 samples resampled to :data:`AUDIO_RATE`."""
    with wave.open(str(path), "rb") as wav:
        channels, width, rate = wav.getnchannels(), wav.getsampwidth(), wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    if width != 2:
        raise RuntimeError(f"{path.name} 不是 16 位录音")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    if channels > 1:
        samples = samples[: samples.size // channels * channels].reshape(-1, channels).mean(axis=1)
    if rate != AUDIO_RATE and samples.size:
        count = int(round(samples.size * AUDIO_RATE / rate))
        source_t = np.arange(samples.size) / rate
        target_t = np.arange(count) / AUDIO_RATE
        samples = np.interp(target_t, source_t, samples)
    return np.clip(samples, -32768, 32767).astype(np.int16), AUDIO_RATE


def _load_timeline(folder: Path) -> dict:
    try:
        data = json.loads((folder / TIMELINE_NAME).read_text(encoding="utf-8"))
        return {str(k): float(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception:
        return {}


def _assign_offsets(tracks: dict[str, float], starts: dict) -> tuple[dict[str, float], str]:
    """Map track name -> start offset (s) from timeline, else align by end."""
    if tracks and all(name in starts for name in tracks):
        origin = min(starts[name] for name in tracks)
        return {name: starts[name] - origin for name in tracks}, "timeline"
    end = max(tracks.values()) if tracks else 0.0
    return {name: end - duration for name, duration in tracks.items()}, "end"


# ---- composition ------------------------------------------------------------
def _even(value: float) -> int:
    value = max(2, int(round(value)))
    return value - (value % 2)


def pip_rect(out_w: int, out_h: int, cam_w: int, cam_h: int) -> tuple[int, int, int, int]:
    """(x, y, w, h) of the camera inset in the bottom-right corner."""
    aspect = cam_w / max(1, cam_h)
    width = out_w * PIP_WIDTH_RATIO
    height = width / aspect
    if height > out_h * PIP_MAX_HEIGHT_RATIO:
        height = out_h * PIP_MAX_HEIGHT_RATIO
        width = height * aspect
    width, height = _even(width), _even(height)
    margin = max(8, out_w // 80)
    return out_w - width - margin, out_h - height - margin, width, height


def compose(screen, camera, size: tuple[int, int], rect) -> np.ndarray:
    out_w, out_h = size
    if screen is not None:
        canvas = screen if (screen.shape[1], screen.shape[0]) == size else cv2.resize(
            screen, size, interpolation=cv2.INTER_AREA)
        canvas = canvas.copy()
    else:
        canvas = np.zeros((out_h, out_w, 3), np.uint8)
    if camera is not None:
        if rect is None:  # camera-only session: it is the picture
            return cv2.resize(camera, size, interpolation=cv2.INTER_AREA) if (
                camera.shape[1], camera.shape[0]) != size else camera.copy()
        x, y, w, h = rect
        border = 2
        cv2.rectangle(canvas, (x - border, y - border), (x + w + border - 1, y + h + border - 1),
                      (235, 235, 235), cv2.FILLED)
        canvas[y:y + h, x:x + w] = cv2.resize(camera, (w, h), interpolation=cv2.INTER_AREA)
    return canvas


# ---- verification -----------------------------------------------------------
def mp4_has_audio(path: Path) -> bool:
    """True when the mp4's ``moov`` box declares a sound track."""
    try:
        with open(path, "rb") as handle:
            size_total = os.fstat(handle.fileno()).st_size
            offset = 0
            while offset + 8 <= size_total:
                handle.seek(offset)
                size, kind = struct.unpack(">I4s", handle.read(8))
                header = 8
                if size == 1:
                    size = struct.unpack(">Q", handle.read(8))[0]
                    header = 16
                elif size == 0:
                    size = size_total - offset
                if size < header:
                    return False
                if kind == b"moov":
                    return b"soun" in handle.read(min(size - header, 64 * 1024 * 1024))
                offset += size
    except OSError:
        pass
    return False


def _verify(path: Path, expected_frames: int, want_audio: bool) -> str:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return "合成文件无法打开"
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        ok, _ = capture.read()
    finally:
        capture.release()
    if not ok:
        return "合成文件读不出画面"
    if abs(count - expected_frames) > max(2, expected_frames // 100):
        return f"合成文件帧数不对（{count}/{expected_frames}）"
    if want_audio and not mp4_has_audio(path):
        return "合成文件缺少音轨"
    return ""


# ---- Recycle Bin ------------------------------------------------------------
def _drive_has_recycle_bin(path: Path) -> bool:
    if sys.platform == "darwin":
        from .macos import has_trash

        return has_trash(path)
    if sys.platform != "win32":
        return False
    import ctypes

    drive = os.path.splitdrive(str(Path(path).resolve()))[0]
    if not drive or drive.startswith("\\\\"):
        return False  # network share: deleting there is permanent
    DRIVE_FIXED = 3
    return ctypes.windll.kernel32.GetDriveTypeW(drive + "\\") == DRIVE_FIXED


def send_to_recycle_bin(paths: list[Path]) -> bool:
    """Move files to the Recycle Bin silently; False (nothing done) if unsafe."""
    paths = [Path(p) for p in paths if Path(p).exists()]
    if not paths:
        return True
    if not all(_drive_has_recycle_bin(p) for p in paths):
        return False
    if sys.platform == "darwin":
        from .macos import move_to_trash

        return move_to_trash(paths)
    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", ctypes.c_void_p),
            ("pTo", ctypes.c_void_p),
            ("fFlags", ctypes.c_ushort),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        ]

    FO_DELETE = 3
    FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 0x4, 0x10, 0x40, 0x400
    joined = "\0".join(str(p.resolve()) for p in paths) + "\0\0"
    buffer = (ctypes.c_wchar * len(joined))(*joined)
    operation = SHFILEOPSTRUCTW()
    operation.wFunc = FO_DELETE
    operation.pFrom = ctypes.cast(buffer, ctypes.c_void_p)
    operation.fFlags = FOF_SILENT | FOF_NOCONFIRMATION | FOF_ALLOWUNDO | FOF_NOERRORUI
    result = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(operation))
    return result == 0 and not operation.fAnyOperationsAborted and not any(
        p.exists() for p in paths)


# ---- merge ------------------------------------------------------------------
def _unique(path: Path) -> Path:
    if not path.exists():
        return path
    index = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def _video_only_writer(path: Path, size: tuple[int, int], fps: float):
    """OpenCV fallback (no audio) when the system H.264/AAC writer is unavailable."""

    class _Writer:
        def __init__(self):
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
            if not self.writer.isOpened():
                raise RuntimeError("无法创建合成文件")
            self.frames = 0

        def write_frame(self, frame):
            self.writer.write(frame)
            self.frames += 1

        def close(self):
            self.writer.release()

        def abort(self):
            self.writer.release()

    return _Writer()


def merge_session(
    folder: Path,
    *,
    recycle_fn=send_to_recycle_bin,
    writer_factory=MFVideoWriter,
    remove_sources: bool = True,
) -> MergeResult:
    """Merge one session folder into ``合成.mp4``; never raises."""
    folder = Path(folder)
    camera_path, screen_path, audio_paths = session_tracks(folder)
    if already_merged(folder):
        return MergeResult(folder, False, "该文件夹已合成过", skipped=True)
    if not is_mergeable(folder):
        return MergeResult(folder, False, "没有需要合成的多个文件", skipped=True)
    videos: dict[str, _VideoTrack] = {}
    temp = folder / "合成.tmp.mp4"
    writer = None
    try:
        for path in (screen_path, camera_path):
            if path is not None:
                videos[path.name] = _VideoTrack(path)
        audio: dict[str, np.ndarray] = {}
        audio_errors = []
        for path in audio_paths:
            try:
                samples, _ = _read_wav(path)
            except Exception as exc:
                audio_errors.append(f"{path.name}：{exc}")
                continue
            if samples.size:
                audio[path.name] = samples
        durations = {name: track.duration for name, track in videos.items()}
        durations.update({name: s.size / AUDIO_RATE for name, s in audio.items()})
        offsets, mode = _assign_offsets(durations, _load_timeline(folder))
        for name, track in videos.items():
            track.offset = offsets[name]
        total = max(offsets[name] + durations[name] for name in durations)
        n_frames = max(1, int(round(total * MERGE_FPS)))

        screen = videos.get(SCREEN_FILE)
        camera = videos.get(CAMERA_FILE)
        base = screen or camera
        size = (_even(base.width), _even(base.height))
        rect = pip_rect(size[0], size[1], camera.width, camera.height) if (
            screen is not None and camera is not None) else None

        mixed = None
        if audio:
            mixed = np.zeros(int(round(total * AUDIO_RATE)) + 1, np.int32)
            for name, samples in audio.items():
                start = int(round(offsets[name] * AUDIO_RATE))
                end = min(mixed.size, start + samples.size)
                mixed[start:end] += samples[: end - start]
            mixed = np.clip(mixed, -32768, 32767).astype(np.int16)

        if temp.exists():
            temp.unlink()
        with_audio = mixed is not None
        try:
            writer = writer_factory(temp, size[0], size[1], fps=MERGE_FPS,
                                    audio_rate=AUDIO_RATE if with_audio else None)
        except MFError:
            if with_audio:
                try:
                    writer = writer_factory(temp, size[0], size[1], fps=MERGE_FPS, audio_rate=None)
                    with_audio = False
                except MFError:
                    writer = None
            if writer is None:
                writer = _video_only_writer(temp, size, MERGE_FPS)
                with_audio = False

        audio_pos = 0
        chunk_end = 0
        for index in range(n_frames):
            t = index / MERGE_FPS
            frame = compose(
                screen.at(t) if screen else None,
                camera.at(t) if camera else None,
                size, rect,
            )
            writer.write_frame(frame)
            if with_audio:
                chunk_end = min(mixed.size, int(round((index + 1) / MERGE_FPS * AUDIO_RATE)))
                if chunk_end > audio_pos:
                    writer.write_audio(mixed[audio_pos:chunk_end])
                    audio_pos = chunk_end
        if with_audio and audio_pos < mixed.size:
            writer.write_audio(mixed[audio_pos:])
        writer.close()
        writer = None
        for track in videos.values():
            track.close()
        videos = {}

        problem = _verify(temp, n_frames, with_audio)
        if problem:
            raise RuntimeError(problem)
        output = _unique(folder / MERGED_NAME)
        os.replace(temp, output)

        used = [p for p in (camera_path, screen_path) if p is not None]
        if with_audio:
            used += [folder / name for name in audio]
        kept = [p for p in audio_paths if p not in used]
        timeline = folder / TIMELINE_NAME
        recycled: list[Path] = []
        note = ""
        if remove_sources:
            to_recycle = used + ([timeline] if timeline.exists() and not kept else [])
            try:
                if recycle_fn(to_recycle):
                    recycled = to_recycle
                else:
                    kept = used + kept
                    note = "；原文件所在位置没有回收站，已保留原文件"
            except Exception:
                kept = used + kept
                note = "；原文件移入回收站失败，已保留"
        else:
            kept = used + kept
        message = f"已合成 {output.name}（{total:.0f} 秒"
        message += "，含录音）" if with_audio else "）"
        if audio and not with_audio:
            message += "；本机无法编码音频，录音文件已保留"
        if audio_errors:
            message += "；部分录音无法读取：" + "、".join(audio_errors)
        if mode == "end":
            message += "；旧录像没有时间记录，按结束时间对齐"
        message += note
        return MergeResult(folder, True, message, output, with_audio, recycled, kept)
    except Exception as exc:
        detail = str(exc).strip() or type(exc).__name__
        return MergeResult(folder, False, f"合成失败，原文件未改动：{detail}")
    finally:
        if writer is not None:
            try:
                writer.abort()
            except Exception:
                pass
        for track in videos.values():
            track.close()
        if temp.exists():
            try:
                temp.unlink()
            except OSError:
                pass


class MergeQueue:
    """Merge session folders one at a time on a background thread.

    ``delay`` lets the camera thread close ``camera.mp4`` after a recording
    stops (it does so on its next frame). ``on_done(result, manual)`` runs on
    the worker thread; GUI code should forward it with a queued Qt signal.
    """

    def __init__(self, merge_fn=merge_session, on_done=None, delay: float = 3.0) -> None:
        self.merge_fn = merge_fn
        self.on_done = on_done
        self.delay = float(delay)
        self._queue: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._pending: set[str] = set()
        self._lock = threading.Lock()
        self.busy = False

    def submit(self, folder: Path, manual: bool = False, delay: float | None = None) -> bool:
        key = str(Path(folder))
        with self._lock:
            if key in self._pending:
                return False
            self._pending.add(key)
            due = time.monotonic() + (self.delay if delay is None else float(delay))
            self._queue.put((due, Path(folder), manual))
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="merge", daemon=True)
                self._thread.start()
        return True

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._pending)

    def _run(self) -> None:
        while True:
            try:
                due, folder, manual = self._queue.get(timeout=1.0)
            except queue.Empty:
                with self._lock:
                    if self._queue.empty():
                        self._thread = None
                        return
                continue
            wait = due - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.busy = True
            try:
                result = self.merge_fn(folder)
            except Exception as exc:  # merge_fn should not raise; be safe
                result = MergeResult(folder, False, f"合成失败：{exc}")
            finally:
                self.busy = False
                with self._lock:
                    self._pending.discard(str(folder))
            if self.on_done is not None:
                try:
                    self.on_done(result, manual)
                except Exception:
                    pass

    def wait(self, timeout: float = 30.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.pending == 0:
                return True
            time.sleep(0.02)
        return self.pending == 0


def selftest() -> MergeResult:
    """Merge a tiny synthetic session in a temp folder (packaging check)."""
    import tempfile

    from .recording import VideoSink, note_track_start

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "合成自检"
        folder.mkdir()
        for name, fps, size, seconds in (("screen.mp4", 8.0, (320, 180), 1.5),
                                         ("camera.mp4", 10.0, (160, 120), 1.0)):
            sink = VideoSink(folder / name, fps=fps)
            for index in range(int(fps * seconds)):
                sink.write(np.full((size[1], size[0], 3), 80, np.uint8), 100.0 + index / fps)
            sink.close()
        with wave.open(str(folder / "audio.wav"), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(np.full(16000, 3000, np.int16).tobytes())
        (folder / TIMELINE_NAME).unlink(missing_ok=True)
        for name, start in (("screen.mp4", 10.0), ("camera.mp4", 10.3), ("audio.wav", 10.5)):
            note_track_start(folder / name, start)

        def delete(paths):
            for path in paths:
                Path(path).unlink()
            return True

        result = merge_session(folder, recycle_fn=delete)
        if result.ok and not result.with_audio:
            result.ok = False
            result.message += "（自检要求含音轨）"
        return result
