"""H.264 + AAC ``.mp4`` writer on the Windows Media Foundation Sink Writer.

Media Foundation ships with Windows, so merged videos get a widely playable
H.264 video track and an AAC audio track without bundling ffmpeg or any other
third-party encoder. The COM interfaces are called through ``ctypes`` vtables
(same approach as the GDI screen grab and winmm microphone code).

Only the small subset needed here is wrapped: one NV12 -> H.264 video stream
and an optional 16-bit PCM -> AAC audio stream. Any failure raises
:class:`MFError`; callers fall back to a video-only OpenCV file.
"""

from __future__ import annotations

import ctypes
import sys
import uuid
from ctypes import POINTER, byref, c_int64, c_uint32, c_uint64, c_void_p
from pathlib import Path

import cv2
import numpy as np


class MFError(RuntimeError):
    pass


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def _guid(text: str) -> GUID:
    return GUID.from_buffer_copy(uuid.UUID(text).bytes_le)


def _fourcc_guid(code: int) -> GUID:
    return _guid(f"{code:08x}-0000-0010-8000-00aa00389b71")


def _fourcc(text: str) -> int:
    return int.from_bytes(text.encode("ascii"), "little")


MF_MT_MAJOR_TYPE = _guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")
MF_MT_SUBTYPE = _guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")
MF_MT_AVG_BITRATE = _guid("20332624-fb0d-4d9e-bd0d-cbf6786c102e")
MF_MT_INTERLACE_MODE = _guid("e2724bb8-e676-4806-b4b2-a8d6efb44ccd")
MF_MT_FRAME_SIZE = _guid("1652c33d-d6b2-4012-b834-72030849a37d")
MF_MT_FRAME_RATE = _guid("c459a2e8-3d2c-4e44-b132-fee5156c7bb0")
MF_MT_PIXEL_ASPECT_RATIO = _guid("c6376a1e-8d0a-4027-be45-6d9a0ad39bb6")
MF_MT_DEFAULT_STRIDE = _guid("644b4e48-1e02-4516-b0eb-c01ca9d49ac6")
MF_MT_AUDIO_NUM_CHANNELS = _guid("37e48bf5-645e-4c5b-89de-ada9e29b696a")
MF_MT_AUDIO_SAMPLES_PER_SECOND = _guid("5faeeae7-0290-4c31-9e8a-c534f68d9dba")
MF_MT_AUDIO_BITS_PER_SAMPLE = _guid("f2deb57f-40fa-4764-aa33-ed4f2d1ff669")
MF_MT_AUDIO_AVG_BYTES_PER_SECOND = _guid("1aab75c8-cfef-451c-ab95-ac034b8e1731")
MF_MT_AUDIO_BLOCK_ALIGNMENT = _guid("322de230-9eeb-43bd-ab7a-ff412251541d")

MFMediaType_Video = _fourcc_guid(_fourcc("vids"))
MFMediaType_Audio = _fourcc_guid(_fourcc("auds"))
MFVideoFormat_NV12 = _fourcc_guid(_fourcc("NV12"))
MFVideoFormat_H264 = _fourcc_guid(_fourcc("H264"))
MFAudioFormat_PCM = _fourcc_guid(0x0001)
MFAudioFormat_AAC = _fourcc_guid(0x1610)

MF_VERSION = 0x00020070
MFVideoInterlace_Progressive = 2
AAC_SAMPLE_RATES = (44100, 48000)

# vtable slots (IUnknown 0-2, IMFAttributes 3-32, then the derived interface).
_RELEASE = 2
_SET_UINT32 = 21
_SET_UINT64 = 22
_SET_GUID = 24
_WRITER_ADD_STREAM = 3
_WRITER_SET_INPUT = 4
_WRITER_BEGIN = 5
_WRITER_WRITE_SAMPLE = 6
_WRITER_FINALIZE = 11
_BUFFER_LOCK = 3
_BUFFER_UNLOCK = 4
_BUFFER_SET_LENGTH = 6
_SAMPLE_SET_TIME = 36
_SAMPLE_SET_DURATION = 38
_SAMPLE_ADD_BUFFER = 42


def _call(obj, index, argtypes, *args):
    vtable = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
    prototype = ctypes.WINFUNCTYPE(ctypes.HRESULT, c_void_p, *argtypes)
    return prototype(vtable[index])(obj, *args)


def _release(obj) -> None:
    if obj:
        vtable = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
        ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)(vtable[_RELEASE])(obj)


def available() -> bool:
    return sys.platform == "win32"


def bgr_to_nv12(frame: np.ndarray) -> np.ndarray:
    """Convert an even-sized BGR frame to a flat NV12 buffer."""
    height, width = frame.shape[:2]
    i420 = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420).reshape(-1)
    y_size = width * height
    quarter = y_size // 4
    nv12 = np.empty(y_size + 2 * quarter, np.uint8)
    nv12[:y_size] = i420[:y_size]
    nv12[y_size::2] = i420[y_size:y_size + quarter]
    nv12[y_size + 1::2] = i420[y_size + quarter:y_size + 2 * quarter]
    return nv12


class MFVideoWriter:
    """Write BGR frames (and optional mono/stereo PCM) to an H.264/AAC mp4."""

    def __init__(
        self,
        path: Path,
        width: int,
        height: int,
        fps: float = 10.0,
        bitrate: int | None = None,
        audio_rate: int | None = None,
        audio_channels: int = 1,
    ) -> None:
        if not available():
            raise MFError("Media Foundation 仅在 Windows 上可用")
        if width % 2 or height % 2 or width < 16 or height < 16:
            raise MFError(f"视频尺寸须为偶数且不小于 16：{width}x{height}")
        if audio_rate is not None and audio_rate not in AAC_SAMPLE_RATES:
            raise MFError(f"AAC 采样率须为 44100 或 48000：{audio_rate}")
        self.path = Path(path)
        self.width, self.height = int(width), int(height)
        self.fps = float(fps)
        self.audio_rate = audio_rate
        self.audio_channels = int(audio_channels)
        self.frames = 0
        self.audio_samples = 0
        self._writer = c_void_p()
        self._video_stream = c_uint32(0)
        self._audio_stream = c_uint32(0)
        self._com_initialized = False
        self._started = False
        self._mfplat = ctypes.WinDLL("mfplat")
        self._mfrw = ctypes.WinDLL("mfreadwrite")
        self._ole32 = ctypes.WinDLL("ole32")
        try:
            self._open(bitrate or self._default_bitrate())
        except OSError as exc:
            self._teardown()
            raise MFError(f"Media Foundation 初始化失败：{exc}") from exc
        except Exception:
            self._teardown()
            raise

    def _default_bitrate(self) -> int:
        # ~0.08 bit per pixel per frame suits screen/camera content at 10 fps.
        return int(max(500_000, min(6_000_000, self.width * self.height * self.fps * 0.08)))

    def _media_type(self) -> c_void_p:
        media_type = c_void_p()
        self._mfplat.MFCreateMediaType(byref(media_type))
        if not media_type:
            raise MFError("无法创建媒体类型")
        return media_type

    @staticmethod
    def _set_guid(obj, key, value) -> None:
        _call(obj, _SET_GUID, [POINTER(GUID), POINTER(GUID)], byref(key), byref(value))

    @staticmethod
    def _set_u32(obj, key, value) -> None:
        _call(obj, _SET_UINT32, [POINTER(GUID), c_uint32], byref(key), int(value))

    @staticmethod
    def _set_u64(obj, key, value) -> None:
        _call(obj, _SET_UINT64, [POINTER(GUID), c_uint64], byref(key), int(value))

    def _video_type(self, subtype, bitrate=None) -> c_void_p:
        media_type = self._media_type()
        self._set_guid(media_type, MF_MT_MAJOR_TYPE, MFMediaType_Video)
        self._set_guid(media_type, MF_MT_SUBTYPE, subtype)
        if bitrate:
            self._set_u32(media_type, MF_MT_AVG_BITRATE, bitrate)
        else:
            self._set_u32(media_type, MF_MT_DEFAULT_STRIDE, self.width)
        self._set_u32(media_type, MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive)
        self._set_u64(media_type, MF_MT_FRAME_SIZE, (self.width << 32) | self.height)
        rate_num = int(round(self.fps * 1000))
        self._set_u64(media_type, MF_MT_FRAME_RATE, (rate_num << 32) | 1000)
        self._set_u64(media_type, MF_MT_PIXEL_ASPECT_RATIO, (1 << 32) | 1)
        return media_type

    def _audio_type(self, subtype, avg_bytes) -> c_void_p:
        media_type = self._media_type()
        self._set_guid(media_type, MF_MT_MAJOR_TYPE, MFMediaType_Audio)
        self._set_guid(media_type, MF_MT_SUBTYPE, subtype)
        self._set_u32(media_type, MF_MT_AUDIO_BITS_PER_SAMPLE, 16)
        self._set_u32(media_type, MF_MT_AUDIO_SAMPLES_PER_SECOND, self.audio_rate)
        self._set_u32(media_type, MF_MT_AUDIO_NUM_CHANNELS, self.audio_channels)
        self._set_u32(media_type, MF_MT_AUDIO_AVG_BYTES_PER_SECOND, avg_bytes)
        if subtype is MFAudioFormat_PCM:
            self._set_u32(media_type, MF_MT_AUDIO_BLOCK_ALIGNMENT, 2 * self.audio_channels)
        return media_type

    def _open(self, bitrate: int) -> None:
        hr = self._ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
        self._com_initialized = hr in (0, 1)  # S_OK / S_FALSE need a matching uninit
        self._mfplat.MFStartup.restype = ctypes.HRESULT
        self._mfplat.MFStartup(MF_VERSION, 0)
        self._started = True
        for name in ("MFCreateMediaType", "MFCreateMemoryBuffer", "MFCreateSample"):
            getattr(self._mfplat, name).restype = ctypes.HRESULT
        self._mfrw.MFCreateSinkWriterFromURL.restype = ctypes.HRESULT
        self._mfrw.MFCreateSinkWriterFromURL(
            ctypes.c_wchar_p(str(self.path)), None, None, byref(self._writer)
        )
        out_type = self._video_type(MFVideoFormat_H264, bitrate)
        in_type = self._video_type(MFVideoFormat_NV12)
        try:
            _call(self._writer, _WRITER_ADD_STREAM, [c_void_p, POINTER(c_uint32)],
                  out_type, byref(self._video_stream))
            _call(self._writer, _WRITER_SET_INPUT, [c_uint32, c_void_p, c_void_p],
                  self._video_stream, in_type, None)
        finally:
            _release(out_type)
            _release(in_type)
        if self.audio_rate:
            aac_bytes = 12000 if self.audio_channels == 1 else 24000  # 96 / 192 kbps
            out_audio = self._audio_type(MFAudioFormat_AAC, aac_bytes)
            in_audio = self._audio_type(
                MFAudioFormat_PCM, self.audio_rate * 2 * self.audio_channels
            )
            try:
                _call(self._writer, _WRITER_ADD_STREAM, [c_void_p, POINTER(c_uint32)],
                      out_audio, byref(self._audio_stream))
                _call(self._writer, _WRITER_SET_INPUT, [c_uint32, c_void_p, c_void_p],
                      self._audio_stream, in_audio, None)
            finally:
                _release(out_audio)
                _release(in_audio)
        _call(self._writer, _WRITER_BEGIN, [])

    def _write(self, stream: c_uint32, data: np.ndarray, start: int, duration: int) -> None:
        data = np.ascontiguousarray(data)
        size = int(data.nbytes)
        buffer = c_void_p()
        sample = c_void_p()
        try:
            self._mfplat.MFCreateMemoryBuffer(size, byref(buffer))
            pointer = POINTER(ctypes.c_ubyte)()
            max_len, cur_len = c_uint32(), c_uint32()
            _call(buffer, _BUFFER_LOCK,
                  [POINTER(POINTER(ctypes.c_ubyte)), POINTER(c_uint32), POINTER(c_uint32)],
                  byref(pointer), byref(max_len), byref(cur_len))
            ctypes.memmove(pointer, data.ctypes.data, size)
            _call(buffer, _BUFFER_UNLOCK, [])
            _call(buffer, _BUFFER_SET_LENGTH, [c_uint32], size)
            self._mfplat.MFCreateSample(byref(sample))
            _call(sample, _SAMPLE_ADD_BUFFER, [c_void_p], buffer)
            _call(sample, _SAMPLE_SET_TIME, [c_int64], int(start))
            _call(sample, _SAMPLE_SET_DURATION, [c_int64], int(duration))
            _call(self._writer, _WRITER_WRITE_SAMPLE, [c_uint32, c_void_p], stream, sample)
        except OSError as exc:
            raise MFError(f"写入失败：{exc}") from exc
        finally:
            _release(sample)
            _release(buffer)

    def write_frame(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.width or frame.shape[0] != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        duration = 10_000_000 / self.fps
        start = int(round(self.frames * duration))
        self._write(self._video_stream, bgr_to_nv12(frame), start, int(round(duration)))
        self.frames += 1

    def write_audio(self, pcm: np.ndarray) -> None:
        """Append int16 samples (interleaved when stereo)."""
        if not self.audio_rate:
            raise MFError("该文件没有音轨")
        pcm = np.asarray(pcm, dtype=np.int16).reshape(-1)
        frames = pcm.size // self.audio_channels
        if frames <= 0:
            return
        start = self.audio_samples * 10_000_000 // self.audio_rate
        duration = frames * 10_000_000 // self.audio_rate
        self._write(self._audio_stream, pcm[: frames * self.audio_channels], start, duration)
        self.audio_samples += frames

    @property
    def video_seconds(self) -> float:
        return self.frames / self.fps

    @property
    def audio_seconds(self) -> float:
        return self.audio_samples / self.audio_rate if self.audio_rate else 0.0

    def close(self) -> None:
        """Finalize the file; raises :class:`MFError` if it could not be completed."""
        try:
            if self._writer:
                _call(self._writer, _WRITER_FINALIZE, [])
        except OSError as exc:
            raise MFError(f"无法完成文件：{exc}") from exc
        finally:
            self._teardown()

    def abort(self) -> None:
        self._teardown()

    def _teardown(self) -> None:
        _release(self._writer)
        self._writer = c_void_p()
        if self._started:
            try:
                self._mfplat.MFShutdown()
            except Exception:
                pass
            self._started = False
        if self._com_initialized:
            self._ole32.CoUninitialize()
            self._com_initialized = False
