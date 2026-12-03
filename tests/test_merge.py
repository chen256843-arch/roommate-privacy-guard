"""Merging camera + screen + microphone into one video (2.6).

Uses small synthetic clips written with the real recorders; the H.264/AAC
encoder is the real system one: Windows Media Foundation, or on macOS
OpenCV H.264 + AVFoundation AAC (skipped on other systems).
Nothing is ever sent to the real Recycle Bin: ``recycle_fn`` is injected.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from privacy_guard import merge as merge_module
from privacy_guard.merge import (
    MERGED_NAME, MergeQueue, MergeResult, compose, find_sessions, is_mergeable,
    merge_session, mp4_has_audio, pip_rect, send_to_recycle_bin,
)
from privacy_guard.merge import MFError, MFVideoWriter
from privacy_guard.recording import (
    TIMELINE_NAME, AudioRecorder, VideoSink, note_track_start,
)

WINDOWS = sys.platform == "win32"
MAC = sys.platform == "darwin"
HAS_WRITER = WINDOWS or MAC
SCREEN_BGR = (60, 60, 60)
CAMERA_BGR = (0, 0, 200)


def write_clip(path, fps, seconds, size, color):
    sink = VideoSink(path, fps=fps)
    for index in range(int(round(seconds * fps))):
        sink.write(np.full((size[1], size[0], 3), color, np.uint8), 1000.0 + index / fps)
    sink.close()


def write_wav(path, seconds, rate=16000, value=6000):
    samples = np.full(int(seconds * rate), value, np.int16)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())


def make_session(folder, starts=None, screen=True, camera=True, audio=True):
    """screen 3.0 s @8 fps, camera 2.5 s @10 fps, audio 2.0 s @16 kHz."""
    folder.mkdir(parents=True, exist_ok=True)
    if screen:
        write_clip(folder / "screen.mp4", 8.0, 3.0, (320, 180), SCREEN_BGR)
    if camera:
        write_clip(folder / "camera.mp4", 10.0, 2.5, (160, 120), CAMERA_BGR)
    if audio:
        write_wav(folder / "audio.wav", 2.0)
    timeline = folder / TIMELINE_NAME
    if starts is None:
        timeline.unlink(missing_ok=True)
    else:
        timeline.write_text(json.dumps(starts), encoding="utf-8")
    return folder


class RecordingWriter:
    """Real MF writer that also keeps what was written, for inspection."""

    instances = []

    def __init__(self, path, width, height, fps=10.0, audio_rate=None):
        self.inner = MFVideoWriter(path, width, height, fps=fps, audio_rate=audio_rate)
        self.frames = []
        self.audio = []
        self.audio_rate = audio_rate
        RecordingWriter.instances.append(self)

    def write_frame(self, frame):
        self.frames.append(frame.copy())
        self.inner.write_frame(frame)

    def write_audio(self, pcm):
        self.audio.append(np.asarray(pcm).copy())
        self.inner.write_audio(pcm)

    def close(self):
        self.inner.close()

    def abort(self):
        self.inner.abort()


class TimelineTests(unittest.TestCase):
    def test_video_sink_and_audio_record_their_start_times(self):
        class Mic:
            def __init__(self, rate, channels):
                pass

            def read(self):
                time.sleep(0.01)
                return b"\x00\x00" * 160

            def close(self):
                return b""

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            before = time.time()
            sink = VideoSink(folder / "camera.mp4", fps=10.0)
            sink.write(np.zeros((40, 60, 3), np.uint8), time.monotonic() - 0.5)
            sink.write(np.zeros((40, 60, 3), np.uint8), time.monotonic())
            sink.close()
            recorder = AudioRecorder(folder / "audio.wav", source_factory=Mic)
            recorder.start()
            time.sleep(0.1)
            recorder.stop()
            data = json.loads((folder / TIMELINE_NAME).read_text(encoding="utf-8"))
            self.assertEqual(set(data), {"camera.mp4", "audio.wav"})
            # The camera start is the capture time of its first frame (0.5 s ago).
            self.assertAlmostEqual(data["camera.mp4"], before - 0.5, delta=0.2)
            self.assertGreaterEqual(data["audio.wav"], data["camera.mp4"])

    def test_first_start_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            note_track_start(Path(tmp) / "screen.mp4", 100.0)
            note_track_start(Path(tmp) / "screen.mp4", 200.0)
            data = json.loads((Path(tmp) / TIMELINE_NAME).read_text(encoding="utf-8"))
            self.assertEqual(data, {"screen.mp4": 100.0})


class LayoutTests(unittest.TestCase):
    def test_pip_sits_bottom_right_at_a_quarter_width(self):
        x, y, w, h = pip_rect(1920, 1080, 640, 480)
        self.assertEqual((w, h), (480, 360))
        self.assertEqual(x + w, 1920 - 24)
        self.assertEqual(y + h, 1080 - 24)

    def test_pip_height_is_capped_on_wide_dual_screen(self):
        x, y, w, h = pip_rect(1920, 540, 640, 480)
        self.assertLessEqual(h, 540 * 0.45)
        self.assertEqual(w % 2, 0)
        self.assertEqual(h % 2, 0)
        self.assertGreater(x, 1920 // 2)
        self.assertGreaterEqual(y, 0)

    def test_compose_places_camera_inset_and_keeps_screen_elsewhere(self):
        screen = np.full((180, 320, 3), SCREEN_BGR, np.uint8)
        camera = np.full((120, 160, 3), CAMERA_BGR, np.uint8)
        rect = pip_rect(320, 180, 160, 120)
        frame = compose(screen, camera, (320, 180), rect)
        x, y, w, h = rect
        self.assertEqual(tuple(frame[y + h // 2, x + w // 2]), CAMERA_BGR)
        self.assertEqual(tuple(frame[10, 10]), SCREEN_BGR)
        self.assertEqual(tuple(screen[y + h // 2, x + w // 2]), SCREEN_BGR)  # input untouched

    def test_compose_without_tracks_is_black_and_camera_only_fills(self):
        self.assertEqual(int(compose(None, None, (64, 48), None).sum()), 0)
        camera = np.full((120, 160, 3), CAMERA_BGR, np.uint8)
        frame = compose(None, camera, (160, 120), None)
        self.assertTrue((frame == CAMERA_BGR).all())


class DiscoveryTests(unittest.TestCase):
    def test_needs_two_tracks_and_skips_merged_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            one = make_session(root / "a_single", screen=False, audio=False)
            two = make_session(root / "b_pair", screen=False)
            done = make_session(root / "c_done")
            (done / MERGED_NAME).write_bytes(b"x")
            self.assertFalse(is_mergeable(one))
            self.assertTrue(is_mergeable(two))
            self.assertFalse(is_mergeable(done))
            self.assertEqual(find_sessions(root), [two])
            self.assertEqual(find_sessions(two), [two])


@unittest.skipUnless(HAS_WRITER, "needs the Windows or macOS H.264/AAC writer")
class MFWriterTests(unittest.TestCase):
    def test_h264_aac_file_with_correct_colors_and_audio_track(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "中文 输出.mp4"
            frame = np.zeros((240, 320, 3), np.uint8)
            frame[:120, :160] = (255, 0, 0)
            frame[:120, 160:] = (0, 0, 255)
            frame[120:] = (0, 255, 0)
            writer = MFVideoWriter(path, 320, 240, fps=10.0, audio_rate=48000)
            for _ in range(20):
                writer.write_frame(frame)
                writer.write_audio(np.zeros(4800, np.int16))
            writer.close()
            capture = cv2.VideoCapture(str(path))
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 20)
            ok, got = capture.read()
            capture.release()
            self.assertTrue(ok)
            np.testing.assert_allclose(got[60, 80], (255, 0, 0), atol=12)
            np.testing.assert_allclose(got[60, 240], (0, 0, 255), atol=12)
            np.testing.assert_allclose(got[180, 160], (0, 255, 0), atol=12)
            self.assertTrue(mp4_has_audio(path))

    def test_video_only_file_has_no_audio_track(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v.mp4"
            writer = MFVideoWriter(path, 64, 48, fps=10.0)
            for _ in range(5):
                writer.write_frame(np.zeros((48, 64, 3), np.uint8))
            writer.close()
            self.assertFalse(mp4_has_audio(path))

    def test_invalid_sizes_and_rates_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(MFError):
                MFVideoWriter(Path(tmp) / "odd.mp4", 63, 48)
            with self.assertRaises(MFError):
                MFVideoWriter(Path(tmp) / "rate.mp4", 64, 48, audio_rate=16000)


@unittest.skipUnless(HAS_WRITER, "needs the Windows or macOS H.264/AAC writer")
class MergeSessionTests(unittest.TestCase):
    def setUp(self):
        RecordingWriter.instances = []
        self.recycled = []

    def recycle(self, paths):
        self.recycled.append(list(paths))
        for path in paths:
            Path(path).unlink()
        return True

    def test_full_merge_aligns_tracks_and_recycles_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Screen starts at 0, camera 0.5 s later, microphone 1.0 s later.
            folder = make_session(Path(tmp) / "2026-11-12_10-00-00_两人", starts={
                "screen.mp4": 5000.0, "camera.mp4": 5000.5, "audio.wav": 5001.0,
            })
            result = merge_session(folder, recycle_fn=self.recycle,
                                   writer_factory=RecordingWriter)
            self.assertTrue(result.ok, result.message)
            self.assertTrue(result.with_audio)
            self.assertEqual(result.output, folder / MERGED_NAME)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), [MERGED_NAME])
            self.assertEqual(sorted(Path(p).name for p in self.recycled[0]),
                             ["audio.wav", "camera.mp4", "screen.mp4", TIMELINE_NAME])

            writer = RecordingWriter.instances[0]
            self.assertEqual(len(writer.frames), 30)  # 3.0 s at 10 fps
            x, y, w, h = pip_rect(320, 180, 160, 120)
            center = (y + h // 2, x + w // 2)
            # Before the camera started (t=0.2 s) the corner shows the screen.
            np.testing.assert_allclose(writer.frames[2][center], SCREEN_BGR, atol=10)
            # Afterwards it shows the camera inset.
            np.testing.assert_allclose(writer.frames[20][center], CAMERA_BGR, atol=25)
            np.testing.assert_allclose(writer.frames[20][10, 10], SCREEN_BGR, atol=10)

            audio = np.concatenate(writer.audio)
            self.assertAlmostEqual(audio.size / 48000, 3.0, delta=0.05)
            first_sound = int(np.argmax(audio != 0)) / 48000
            self.assertAlmostEqual(first_sound, 1.0, delta=0.01)  # 1 s of silence
            self.assertTrue(mp4_has_audio(result.output))
            capture = cv2.VideoCapture(str(result.output))
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 30)
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), 320)
            capture.release()

    def test_old_folder_without_timeline_is_aligned_by_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = make_session(Path(tmp) / "old", starts=None)
            result = merge_session(folder, recycle_fn=self.recycle,
                                   writer_factory=RecordingWriter)
            self.assertTrue(result.ok, result.message)
            self.assertIn("按结束时间对齐", result.message)
            audio = np.concatenate(RecordingWriter.instances[0].audio)
            # 2 s of audio ending with the 3 s screen track -> starts at 1 s.
            self.assertAlmostEqual(int(np.argmax(audio != 0)) / 48000, 1.0, delta=0.01)

    def test_sources_kept_when_no_recycle_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = make_session(Path(tmp) / "usb", starts=None)
            result = merge_session(folder, recycle_fn=lambda paths: False)
            self.assertTrue(result.ok, result.message)
            self.assertIn("已保留原文件", result.message)
            names = {p.name for p in folder.iterdir()}
            self.assertTrue({"camera.mp4", "screen.mp4", "audio.wav", MERGED_NAME} <= names)
            self.assertEqual(result.recycled, [])

    def test_audio_encoder_failure_merges_video_and_keeps_audio_file(self):
        def no_aac(path, width, height, fps=10.0, audio_rate=None):
            if audio_rate:
                raise MFError("no AAC encoder")
            return MFVideoWriter(path, width, height, fps=fps)

        with tempfile.TemporaryDirectory() as tmp:
            folder = make_session(Path(tmp) / "noaac", starts=None)
            result = merge_session(folder, recycle_fn=self.recycle, writer_factory=no_aac)
            self.assertTrue(result.ok, result.message)
            self.assertFalse(result.with_audio)
            self.assertIn("录音文件已保留", result.message)
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["audio.wav", MERGED_NAME])
            self.assertFalse(mp4_has_audio(result.output))

    def test_broken_clip_fails_and_leaves_everything_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = make_session(Path(tmp) / "broken", starts=None, camera=False)
            (folder / "camera.mp4").write_bytes(b"not a video")
            before = {p.name: p.read_bytes() for p in folder.iterdir()}
            result = merge_session(folder, recycle_fn=self.recycle)
            self.assertFalse(result.ok)
            self.assertIn("原文件未改动", result.message)
            self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, before)
            self.assertEqual(self.recycled, [])

    def test_failed_verification_keeps_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = make_session(Path(tmp) / "verify", starts=None)
            with patch.object(merge_module, "_verify", return_value="合成文件帧数不对（1/30）"):
                result = merge_session(folder, recycle_fn=self.recycle)
            self.assertFalse(result.ok)
            self.assertIn("帧数不对", result.message)
            self.assertEqual(sorted(p.name for p in folder.iterdir()),
                             ["audio.wav", "camera.mp4", "screen.mp4"])
            self.assertEqual(self.recycled, [])

    def test_single_track_or_merged_folder_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = make_session(Path(tmp) / "one", screen=False, audio=False)
            result = merge_session(folder, recycle_fn=self.recycle)
            self.assertTrue(result.skipped)
            self.assertEqual([p.name for p in folder.iterdir()], ["camera.mp4"])


@unittest.skipUnless(HAS_WRITER, "needs the Windows or macOS H.264/AAC writer")
class SelfTestTests(unittest.TestCase):
    def test_packaging_selftest_merges_with_audio(self):
        from privacy_guard.merge import selftest

        result = selftest()
        self.assertTrue(result.ok, result.message)
        self.assertTrue(result.with_audio)


class RecycleSafetyTests(unittest.TestCase):
    def test_refuses_when_drive_has_no_recycle_bin(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "a.mp4"
            target.write_bytes(b"x")
            with patch.object(merge_module, "_drive_has_recycle_bin", return_value=False):
                self.assertFalse(send_to_recycle_bin([target]))
            self.assertTrue(target.exists())

    def test_nothing_to_do_is_success(self):
        self.assertTrue(send_to_recycle_bin([Path("Z:/definitely/missing.mp4")]))

    @unittest.skipUnless(MAC, "macOS only")
    def test_local_disk_has_trash_on_mac(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(merge_module._drive_has_recycle_bin(Path(tmp) / "x.mp4"))

    @unittest.skipUnless(WINDOWS, "Windows only")
    def test_network_paths_have_no_recycle_bin(self):
        self.assertFalse(merge_module._drive_has_recycle_bin(Path(r"\\server\share\x.mp4")))


class MergeQueueTests(unittest.TestCase):
    def test_runs_in_order_after_delay_and_reports_manual_flag(self):
        calls, done = [], []
        event = threading.Event()

        def fake_merge(folder):
            calls.append((folder.name, time.monotonic()))
            return MergeResult(folder, True, "ok")

        def on_done(result, manual):
            done.append((result.folder.name, manual))
            if len(done) == 2:
                event.set()

        merger = MergeQueue(merge_fn=fake_merge, on_done=on_done, delay=0.3)
        started = time.monotonic()
        self.assertTrue(merger.submit(Path("a")))
        self.assertFalse(merger.submit(Path("a")))  # duplicate ignored while pending
        self.assertTrue(merger.submit(Path("b"), manual=True, delay=0.0))
        self.assertEqual(merger.pending, 2)
        self.assertTrue(event.wait(5))
        self.assertEqual([c[0] for c in calls], ["a", "b"])
        self.assertGreaterEqual(calls[0][1] - started, 0.29)
        self.assertEqual(done, [("a", False), ("b", True)])
        self.assertTrue(merger.wait(2))

    def test_merge_exception_becomes_failed_result(self):
        results = []
        event = threading.Event()

        def boom(folder):
            raise RuntimeError("disk gone")

        merger = MergeQueue(merge_fn=boom,
                            on_done=lambda r, m: (results.append(r), event.set()), delay=0)
        merger.submit(Path("x"))
        self.assertTrue(event.wait(5))
        self.assertFalse(results[0].ok)
        self.assertIn("disk gone", results[0].message)


if __name__ == "__main__":
    unittest.main()
