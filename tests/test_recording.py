"""Recording helpers: timestamped sinks and the background screen recorder.

These never touch a real screen; a synthetic ``grab_fn`` feeds frames.
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import wave

import cv2

from privacy_guard.recording import (
    AudioRecorder, VideoSink, ScreenRecorder, draw_timestamp, save_image, session_timestamp,
)


class FakeMicrophone:
    """Deliver 0.1 s chunks of a 16 kHz mono tone, then a short tail on close."""

    def __init__(self, sample_rate, channels):
        self.chunk = (np.arange(sample_rate // 10, dtype=np.int16) % 200 * 50).tobytes()
        self.closed = False

    def read(self):
        time.sleep(0.01)
        return self.chunk

    def close(self):
        self.closed = True
        return self.chunk[:320]


class TimestampTests(unittest.TestCase):
    def test_session_timestamp_is_filesystem_safe(self):
        stamp = session_timestamp()
        self.assertTrue(all(ch.isalnum() or ch in "-_" for ch in stamp))

    def test_draw_timestamp_modifies_frame_in_place(self):
        frame = np.zeros((120, 200, 3), np.uint8)
        returned = draw_timestamp(frame, "摄像头")
        self.assertIs(returned, frame)
        self.assertGreater(int(frame.sum()), 0)  # text was burned in


class VideoSinkTests(unittest.TestCase):
    def test_writes_a_playable_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            sink = VideoSink(path, fps=10.0, label="摄像头")
            for _ in range(5):
                sink.write(np.full((48, 64, 3), 120, np.uint8))
            self.assertTrue(sink.opened)
            sink.close()
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)

    def test_resizes_frames_to_first_size_and_tolerates_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = VideoSink(Path(tmp) / "clip.mp4", fps=8.0)
            sink.write(np.zeros((40, 60, 3), np.uint8))
            sink.write(np.zeros((80, 100, 3), np.uint8))  # different size, resized
            sink.write(np.zeros((0, 0, 3), np.uint8))  # ignored, no crash
            sink.close()


def _file_info(path):
    capture = cv2.VideoCapture(str(path))
    try:
        return (
            int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        capture.release()


class VideoSinkPacingTests(unittest.TestCase):
    """Timed frames keep real-time playback (2.5 fix for fast-forward clips)."""

    def _frame(self, value=100, size=(48, 64)):
        return np.full((size[0], size[1], 3), value, np.uint8)

    def test_slow_frames_are_padded_to_duration_times_fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slow.mp4"
            sink = VideoSink(path, fps=10.0)
            # Camera only delivers 5 fps (one frame every 0.2 s) for 4 s.
            for index in range(21):
                sink.write(self._frame(index * 10), 100.0 + index * 0.2)
            sink.close()
            self.assertEqual(sink.frames_written, 41)  # 4 s x 10 fps + first
            self.assertEqual(sink.frames_padded, 20)
            frames, _, _ = _file_info(path)
            self.assertEqual(frames, 41)

    def test_irregular_gaps_still_match_elapsed_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = VideoSink(Path(tmp) / "jitter.mp4", fps=10.0)
            t = 0.0
            for step in [0.13, 0.31, 0.08, 0.5, 0.2, 0.27, 0.11, 0.4] * 3:
                sink.write(self._frame(), t)
                t += step
            sink.write(self._frame(), t)
            sink.close()
            self.assertAlmostEqual(sink.frames_written, round(t * 10) + 1, delta=1)

    def test_frames_faster_than_fps_are_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = VideoSink(Path(tmp) / "fast.mp4", fps=10.0)
            for index in range(101):  # 50 fps for 2 s
                sink.write(self._frame(), index * 0.02)
            sink.close()
            self.assertEqual(sink.frames_written, 21)
            self.assertEqual(sink.frames_padded, 0)

    def test_long_stall_is_capped_then_timeline_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = VideoSink(Path(tmp) / "stall.mp4", fps=10.0, max_gap_seconds=5.0)
            sink.write(self._frame(), 0.0)
            sink.write(self._frame(), 60.0)  # camera froze for a minute
            self.assertEqual(sink.frames_padded, 50)  # at most 5 s of padding
            self.assertEqual(sink.frames_written, 52)
            sink.write(self._frame(), 60.3)  # normal pacing resumes from here
            sink.close()
            self.assertEqual(sink.frames_written, 55)

    def test_padding_repeats_the_previous_stamped_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = VideoSink(Path(tmp) / "pad.mp4", fps=10.0)
            written = []
            sink._emit = lambda frame: (written.append(frame), VideoSink._emit(sink, frame))
            sink.write(self._frame(30), 0.0)
            sink.write(self._frame(200), 0.3)
            sink.close()
            self.assertEqual(len(written), 4)
            self.assertIs(written[1], written[0])
            self.assertIs(written[2], written[0])
            self.assertEqual(int(written[3][5, 30, 0]), 200)

    def test_untimed_frames_are_appended_as_before(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = VideoSink(Path(tmp) / "plain.mp4", fps=10.0)
            for _ in range(7):
                sink.write(self._frame())
            sink.close()
            self.assertEqual(sink.frames_written, 7)
            self.assertEqual(sink.frames_padded, 0)


class VideoSinkScalingTests(unittest.TestCase):
    def test_wide_frames_scale_to_max_width_keeping_aspect_and_even(self):
        cases = {
            (1080, 3840): (1920, 540),  # dual 1080p monitors
            (2160, 3840): (1920, 1080),  # 4K
            (1441, 2561): (1920, 1080),  # odd sizes become even
            (720, 1280): (1280, 720),  # narrower than the limit: unchanged
        }
        with tempfile.TemporaryDirectory() as tmp:
            for index, ((height, width), expected) in enumerate(cases.items()):
                path = Path(tmp) / f"wide{index}.mp4"
                sink = VideoSink(path, fps=8.0, max_width=1920)
                sink.write(np.zeros((height, width, 3), np.uint8))
                sink.write(np.zeros((height, width, 3), np.uint8))
                sink.close()
                self.assertEqual(sink.size, expected)
                _, file_w, file_h = _file_info(path)
                self.assertEqual((file_w, file_h), expected)

    def test_without_max_width_native_size_is_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink = VideoSink(Path(tmp) / "native.mp4", fps=8.0)
            sink.write(np.zeros((1080, 3840, 3), np.uint8))
            sink.close()
            self.assertEqual(sink.size, (3840, 1080))


class ScreenRecorderTests(unittest.TestCase):
    def test_records_from_injected_grab(self):
        grabs = {"n": 0}

        def fake_grab():
            grabs["n"] += 1
            return np.full((60, 80, 3), 90, np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "screen.mp4"
            recorder = ScreenRecorder(path, fps=30.0, grab_fn=fake_grab, label="屏幕")
            recorder.start()
            time.sleep(0.25)
            recorder.stop()
            self.assertFalse(recorder.active)
            self.assertGreater(recorder.frames_written, 0)
            self.assertTrue(path.is_file())

    def test_capture_failures_stop_cleanly(self):
        def broken_grab():
            raise RuntimeError("no display")

        with tempfile.TemporaryDirectory() as tmp:
            recorder = ScreenRecorder(Path(tmp) / "s.mp4", fps=60.0, grab_fn=broken_grab)
            recorder.start()
            time.sleep(0.2)
            recorder.stop()
            self.assertEqual(recorder.frames_written, 0)


class ScreenRecorderPacingAndSizeTests(unittest.TestCase):
    def test_slow_grabs_keep_real_time_and_video_is_scaled(self):
        def slow_wide_grab():
            time.sleep(0.12)  # GDI slower than the 10 fps target
            return np.full((1080, 3840, 3), 60, np.uint8)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "screen.mp4"
            recorder = ScreenRecorder(path, fps=10.0, grab_fn=slow_wide_grab)
            started = time.monotonic()
            recorder.start()
            time.sleep(1.6)
            recorder.stop()
            elapsed = time.monotonic() - started
            # ~1 frame per 0.1 s of wall time even though grabs took 0.12 s.
            self.assertGreaterEqual(recorder.frames_written, int(elapsed * 10 * 0.7))
            self.assertLessEqual(recorder.frames_written, int(elapsed * 10) + 2)
            frames, width, height = _file_info(path)
            self.assertEqual((width, height), (1920, 540))
            self.assertEqual(frames, recorder.frames_written)

    def test_default_screen_width_limit_is_full_hd(self):
        from privacy_guard.recording import SCREEN_VIDEO_MAX_WIDTH

        self.assertEqual(SCREEN_VIDEO_MAX_WIDTH, 1920)
        self.assertEqual(ScreenRecorder(Path("x.mp4")).max_width, 1920)

    def test_snapshots_keep_native_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = save_image(Path(tmp) / "截屏.jpg", np.zeros((1080, 3840, 3), np.uint8))
            data = np.frombuffer(target.read_bytes(), np.uint8)
            self.assertEqual(cv2.imdecode(data, cv2.IMREAD_COLOR).shape[:2], (1080, 3840))


class SaveImageTests(unittest.TestCase):
    def test_writes_stamped_jpeg_to_non_ascii_path(self):
        # cv2.imwrite silently fails on such paths on Windows; save_image must not.
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "抓拍目录" / "多人_camera.jpg"
            frame = np.full((120, 160, 3), 50, np.uint8)
            save_image(target, frame, "CAM")
            self.assertTrue(target.is_file())
            decoded = cv2.imdecode(np.frombuffer(target.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(decoded.shape, (120, 160, 3))
            self.assertEqual(int(frame.max()), 50)  # caller's frame left unchanged


class AudioRecorderTests(unittest.TestCase):
    def test_writes_pcm_wav_with_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "录音" / "audio.wav"
            recorder = AudioRecorder(path, source_factory=FakeMicrophone)
            recorder.start()
            time.sleep(0.15)
            recorder.stop()
            self.assertEqual(recorder.error, "")
            self.assertFalse(recorder.active)
            with wave.open(str(path)) as wav:
                self.assertEqual(wav.getnchannels(), 1)
                self.assertEqual(wav.getsampwidth(), 2)
                self.assertEqual(wav.getframerate(), 16000)
                self.assertEqual(wav.getnframes() * 2, recorder.bytes_written)
                self.assertGreater(wav.getnframes(), 0)

    def test_microphone_failure_sets_error_and_writes_nothing(self):
        def broken(sample_rate, channels):
            raise RuntimeError("无法打开麦克风（错误码 2）")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audio.wav"
            recorder = AudioRecorder(path, source_factory=broken)
            recorder.start()
            recorder.stop()
            self.assertIn("麦克风", recorder.error)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
