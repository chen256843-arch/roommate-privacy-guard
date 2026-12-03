"""Offline detector, frame fitting, and preview-buffer checks.

Run: python -m unittest discover -s tests -p test_detection.py -v

Optional real-image check, without accessing a camera or downloading anything:
    python tests/test_detection.py --face-fixture PATH_TO_ONE_FACE_IMAGE -v

The optional image must be a close crop containing one visible face. It stays
local and is not included in the distribution. The test creates one- and
two-face 640 x 480 frames in memory, using a mirrored copy for the second face.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from privacy_guard.detection import (
    FaceCounter, FaceRecognizer, _fit_frame, _preview_image, largest_face_index,
)

MODEL = ROOT / "assets" / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = ROOT / "assets" / "face_recognition_sface_2021dec.onnx"
FACE_FIXTURE = os.environ.get("PRIVACY_GUARD_FACE_FIXTURE")


class FaceCounterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.counter = FaceCounter(MODEL)

    def test_blank_frames_count_zero_at_multiple_sizes(self) -> None:
        for height, width in ((480, 640), (320, 320), (96, 128)):
            with self.subTest(size=(width, height)):
                faces = self.counter.detect(np.zeros((height, width, 3), np.uint8))
                self.assertEqual(faces.shape, (0, 15))
                self.assertEqual(faces.dtype, np.float32)

    def test_invalid_frame_is_rejected_before_inference(self) -> None:
        invalid = (
            None,
            [],
            np.zeros((0, 64, 3), np.uint8),
            np.zeros((64, 0, 3), np.uint8),
            np.zeros((64, 64), np.uint8),
            np.zeros((64, 64, 4), np.uint8),
            np.zeros((64, 64, 3), np.float32),
        )
        for frame in invalid:
            with self.subTest(shape=getattr(frame, "shape", None)):
                with self.assertRaisesRegex(ValueError, "BGR uint8"):
                    self.counter.detect(frame)

    def test_non_contiguous_frame_is_accepted(self) -> None:
        frame = np.zeros((320, 640, 3), np.uint8)[:, ::2]
        self.assertFalse(frame.flags.c_contiguous)
        self.assertEqual(len(self.counter.detect(frame)), 0)

    def test_invalid_confidence_is_rejected(self) -> None:
        for confidence in (0, -0.1, 1.01, float("nan"), float("inf")):
            with self.subTest(confidence=confidence):
                with self.assertRaises(ValueError):
                    FaceCounter(MODEL, confidence)

    def test_missing_model_is_reported(self) -> None:
        with self.assertRaises(FileNotFoundError):
            FaceCounter(ROOT / "assets" / "does-not-exist.onnx")


class FrameAndPreviewTests(unittest.TestCase):
    def test_fit_preserves_aspect_ratio_and_preview_bounds(self) -> None:
        for height, width in ((1080, 1920), (1920, 1080), (240, 320), (1, 2000)):
            with self.subTest(size=(width, height)):
                frame = _fit_frame(np.zeros((height, width, 3), np.uint8))
                fitted_height, fitted_width = frame.shape[:2]
                self.assertLessEqual(fitted_width, 640)
                self.assertLessEqual(fitted_height, 480)
                self.assertGreaterEqual(fitted_width, 1)
                self.assertGreaterEqual(fitted_height, 1)
                # Rounding an extremely narrow image may add at most one pixel.
                scale = min(640 / width, 480 / height)
                self.assertLessEqual(abs(fitted_width - width * scale), 1)
                self.assertLessEqual(abs(fitted_height - height * scale), 1)

    def test_preview_owns_pixels_and_converts_bgr_to_rgb(self) -> None:
        frame = np.full((240, 320, 3), (11, 27, 213), dtype=np.uint8)
        preview = _preview_image(frame, np.empty((0, 15), np.float32))
        self.assertEqual((preview.width(), preview.height()), (640, 480))
        self.assertEqual(preview.pixelColor(320, 240).getRgb(), (213, 27, 11, 255))
        self.assertEqual(preview.pixelColor(0, 0).getRgb(), (16, 19, 24, 255))
        frame.fill(255)
        del frame
        gc.collect()
        # Allocations encourage reuse of temporary numpy buffers after return.
        scratch = np.zeros((480, 640, 3), np.uint8)
        self.assertEqual(preview.pixelColor(320, 240).getRgb(), (213, 27, 11, 255))
        self.assertEqual(scratch.sum(), 0)

    def test_outside_face_boxes_are_clipped_without_changing_input(self) -> None:
        frame = np.zeros((480, 640, 3), np.uint8)
        faces = np.zeros((2, 15), np.float32)
        faces[0, :4] = (-40, -40, 100, 100)
        faces[1, :4] = (630, 470, 100, 100)
        faces[:, -1] = 0.95
        preview = _preview_image(frame, faces)
        self.assertFalse(preview.isNull())
        self.assertEqual(np.count_nonzero(frame), 0)
        self.assertEqual(preview.pixelColor(0, 0).getRgb()[:3], (140, 222, 94))


class LargestFaceTests(unittest.TestCase):
    def test_empty_returns_minus_one(self):
        self.assertEqual(largest_face_index(np.empty((0, 15), np.float32)), -1)
        self.assertEqual(largest_face_index(None), -1)

    def test_picks_biggest_box(self):
        faces = np.zeros((3, 15), np.float32)
        faces[0, :4] = (0, 0, 10, 10)
        faces[1, :4] = (0, 0, 40, 40)  # largest
        faces[2, :4] = (0, 0, 20, 20)
        self.assertEqual(largest_face_index(faces), 1)


class FaceRecognizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recognizer = FaceRecognizer(SFACE_MODEL)

    def test_missing_model_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            FaceRecognizer(ROOT / "assets" / "nope.onnx")

    def test_identical_features_match_and_best_match_takes_max(self):
        rng = np.random.default_rng(1)
        a = rng.standard_normal((1, 128)).astype(np.float32)
        b = rng.standard_normal((1, 128)).astype(np.float32)
        self.assertAlmostEqual(self.recognizer.cosine(a, a), 1.0, places=4)
        self.assertLess(self.recognizer.cosine(a, b), 0.9)
        self.assertAlmostEqual(self.recognizer.best_match(a, [b, a]), 1.0, places=4)


class WorkerSnapshotTests(unittest.TestCase):
    def test_pending_snapshot_is_saved_once_from_the_clean_frame(self):
        import tempfile
        from privacy_guard.detection import CameraWorker

        worker = CameraWorker(0, MODEL)  # never started; no camera is opened
        saved = []
        worker.snapshot_saved.connect(lambda path, ok: saved.append((path, ok)))
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "抓拍" / "多人_camera.jpg"
            frame = np.full((480, 640, 3), 70, np.uint8)
            worker._take_pending_snapshot(frame)  # nothing requested yet
            self.assertEqual(saved, [])
            worker.request_snapshot(target)
            worker._take_pending_snapshot(frame)
            worker._take_pending_snapshot(frame)  # request is consumed
            self.assertEqual(saved, [(str(target), True)])
            self.assertTrue(target.is_file())


class SnapshotQueueTests(unittest.TestCase):
    def test_two_requests_before_a_frame_both_get_their_photo(self):
        import tempfile

        from PySide6.QtCore import Qt

        from privacy_guard.detection import CameraWorker

        worker = CameraWorker(0, MODEL)
        saved = []
        worker.snapshot_saved.connect(lambda path, ok: saved.append((Path(path).name, ok)),
                                      Qt.DirectConnection)
        with tempfile.TemporaryDirectory() as tmp:
            worker.request_snapshot(Path(tmp) / "a.jpg")
            worker.request_snapshot(Path(tmp) / "b.jpg")
            worker._take_pending_snapshot(np.zeros((480, 640, 3), np.uint8))
            self.assertTrue((Path(tmp) / "a.jpg").is_file() and (Path(tmp) / "b.jpg").is_file())
        self.assertEqual(saved, [("a.jpg", True), ("b.jpg", True)])
        worker._take_pending_snapshot(np.zeros((480, 640, 3), np.uint8))  # nothing left
        self.assertEqual(len(saved), 2)


class _FakeRecognizer:
    """Counts feature calls; a face matches the owner when its x < 300."""

    def __init__(self):
        self.calls = 0

    def feature(self, frame, face):
        self.calls += 1
        return np.array([1.0 if face[0] < 300 else -1.0], np.float32)

    def best_match(self, feature, owner_features):
        return float(feature[0])


def _faces(*xs):
    return np.array([[x, 100, 80, 80] + [0] * 10 + [0.9] for x in xs], np.float32)


class RecognitionThrottleTests(unittest.TestCase):
    """2.5: SFace runs ~3x/s; frames in between reuse the last result."""

    def setUp(self):
        from privacy_guard.detection import CameraWorker, IDENTIFY_INTERVAL_SECONDS

        self.interval = IDENTIFY_INTERVAL_SECONDS
        self.worker = CameraWorker(0, MODEL)  # never started
        self.worker.set_guard(True, owner_features=[np.ones(1, np.float32)])
        self.recognizer = _FakeRecognizer()
        self.frame = np.zeros((480, 640, 3), np.uint8)

    def _run(self, faces, t, fresh=False):
        return self.worker._recognize(self.recognizer, self.frame, faces, t, fresh)

    def test_interval_is_about_three_per_second(self):
        self.assertGreaterEqual(1.0 / self.interval, 2.5)
        self.assertLessEqual(1.0 / self.interval, 4.0)

    def test_recognition_runs_about_three_times_per_second_but_answers_every_frame(self):
        results = []
        fresh_count = 0
        for index in range(30):  # 3 s at 10 fps, one stranger alone
            owner, stranger, colors, _, fresh = self._run(_faces(400), index * 0.1)
            results.append((owner, stranger, len(colors)))
            fresh_count += fresh
        self.assertEqual(len(results), 30)  # an answer for every frame
        self.assertTrue(all(r == (False, True, 1) for r in results))
        self.assertLessEqual(fresh_count, 10)
        self.assertGreaterEqual(fresh_count, 7)
        self.assertEqual(self.recognizer.calls, fresh_count)  # 1 face per run

    def test_face_count_change_forces_fresh_result(self):
        self._run(_faces(100), 0.0)  # owner alone
        owner, stranger, colors, _, fresh = self._run(_faces(100, 400), 0.1)
        self.assertTrue(fresh)
        self.assertTrue(owner)
        self.assertFalse(stranger)
        self.assertEqual(len(colors), 2)

    def test_fresh_request_bypasses_cache(self):
        self._run(_faces(400), 0.0)
        _, _, _, _, fresh = self._run(_faces(400), 0.05, fresh=True)
        self.assertTrue(fresh)
        self.assertEqual(self.recognizer.calls, 2)

    def test_new_owner_template_invalidates_cache(self):
        self._run(_faces(400), 0.0)
        self.worker.set_guard(True, owner_features=[np.ones(1, np.float32)])
        _, _, _, _, fresh = self._run(_faces(400), 0.05)
        self.assertTrue(fresh)

    def test_result_from_old_template_is_not_cached(self):
        original = self.worker._analyze

        def analyze_while_template_changes(*args):
            result = original(*args)
            self.worker.set_guard(True, owner_features=[np.ones(1, np.float32)])
            return result

        self.worker._analyze = analyze_while_template_changes
        self._run(_faces(400), 0.0)
        self.worker._analyze = original
        _, _, _, _, fresh = self._run(_faces(400), 0.05)
        self.assertTrue(fresh)

    def test_cached_box_colors_follow_faces_when_order_swaps(self):
        from privacy_guard.detection import CameraWorker

        _, _, colors, _, _ = self._run(_faces(100, 400), 0.0)
        self.assertEqual(colors, [CameraWorker._OWNER_COLOR, CameraWorker._GUEST_COLOR])
        _, _, colors, _, fresh = self._run(_faces(405, 102), 0.1)
        self.assertFalse(fresh)
        self.assertEqual(colors, [CameraWorker._GUEST_COLOR, CameraWorker._OWNER_COLOR])


class _FakeCapture:
    def __init__(self, worker, frames):
        self.worker = worker
        self.left = frames

    def set(self, *_):
        return True

    def read(self):
        if self.left <= 0:
            self.worker.requestInterruption()
            return False, None
        self.left -= 1
        time.sleep(0.06)  # slow camera + detection: ~6 fps instead of 10
        return True, np.full((480, 640, 3), 90, np.uint8)

    def release(self):
        pass


class _FakeCounter:
    def __init__(self, *_args, **_kwargs):
        pass

    def detect(self, frame):
        return _faces(400)  # one stranger alone


class _ScoreRecognizer:
    """Owner score chosen per face by its x position; a missing x raises."""

    def __init__(self, scores):
        self.scores = scores

    def feature(self, frame, face):
        score = self.scores[int(face[0])]
        if score is None:
            raise RuntimeError("alignment failed")
        return np.array([score], np.float32)

    def best_match(self, feature, owner_features):
        return float(feature[0])


def _face(x, yaw=0.0, y=100, size=80):
    """A YuNet row whose nose sits ``yaw`` half eye-distances off centre."""
    cx = x + size / 2
    half = size * 0.2
    row = [x, y, size, size,
           cx - half, y + 30, cx + half, y + 30,  # eyes
           cx + yaw * half, y + 45,  # nose
           cx - half, y + 60, cx + half, y + 60,  # mouth corners
           0.9]
    return row


def _rows(*rows):
    return np.array(rows, np.float32)


class SideFaceTests(unittest.TestCase):
    """2.10: a turned head is "can't tell", never a stranger."""

    def setUp(self):
        from privacy_guard.detection import CameraWorker

        self.Worker = CameraWorker
        self.worker = CameraWorker(0, MODEL)  # never started
        self.worker.set_guard(True, owner_features=[np.ones(1, np.float32)])
        self.frame = np.zeros((480, 640, 3), np.uint8)

    def analyze(self, scores, rows, now, strict=False):
        return self.worker._analyze(_ScoreRecognizer(scores), self.frame, rows, now, strict)

    def test_yaw_from_landmarks(self):
        from privacy_guard.detection import face_yaw

        self.assertAlmostEqual(face_yaw(_face(100, 0.0)), 0.0, places=4)
        self.assertAlmostEqual(face_yaw(_face(100, 0.7)), 0.7, places=4)
        self.assertAlmostEqual(face_yaw(_face(100, -0.5)), -0.5, places=4)
        profile = _face(100)
        profile[4] = profile[6] = 140  # eyes on top of each other
        profile[8] = 120
        self.assertEqual(face_yaw(profile), -2.0)
        self.assertIsNone(face_yaw([100, 100, 80, 80] + [0] * 10 + [0.9]))

    def test_owner_turning_away_is_not_a_stranger(self):
        owner, stranger, colors, _ = self.analyze({100: 0.12}, _rows(_face(100, 0.8)), 0.0)
        self.assertFalse(owner)
        self.assertFalse(stranger)
        self.assertEqual(colors, [self.Worker._UNSURE_COLOR])

    def test_front_face_that_does_not_match_is_a_stranger(self):
        owner, stranger, colors, _ = self.analyze({100: 0.12}, _rows(_face(100, 0.1)), 0.0)
        self.assertFalse(owner)
        self.assertTrue(stranger)
        self.assertEqual(colors, [self.Worker._GUEST_COLOR])

    def test_borderline_score_or_failed_crop_is_unsure(self):
        _, stranger, colors, _ = self.analyze({100: 0.33}, _rows(_face(100)), 0.0)
        self.assertFalse(stranger)
        self.assertEqual(colors, [self.Worker._UNSURE_COLOR])
        _, stranger, colors, _ = self.analyze({300: None}, _rows(_face(300)), 5.0)
        self.assertFalse(stranger)
        self.assertEqual(colors, [self.Worker._UNSURE_COLOR])

    def test_owner_keeps_being_the_owner_while_the_head_is_turned(self):
        owner, _, _, _ = self.analyze({100: 0.8}, _rows(_face(100)), 0.0)
        self.assertTrue(owner)
        t = 0.0
        for step in range(30):  # 10 s of watching with the head turned, drifting a bit
            t += 0.33
            x = 100 + step % 4
            owner, stranger, colors, _ = self.analyze({x: 0.1}, _rows(_face(x, 0.9)), t)
            self.assertTrue(owner)
            self.assertFalse(stranger)
            self.assertEqual(colors, [self.Worker._OWNER_COLOR])

    def test_a_turned_face_elsewhere_or_later_does_not_inherit(self):
        self.analyze({100: 0.8}, _rows(_face(100)), 0.0)
        owner, _, colors, _ = self.analyze({400: 0.1}, _rows(_face(400, 0.9)), 0.3)
        self.assertFalse(owner)  # a different spot
        self.assertEqual(colors, [self.Worker._UNSURE_COLOR])
        worker = self.Worker(0, MODEL)
        worker.set_guard(True, owner_features=[np.ones(1, np.float32)])
        worker._analyze(_ScoreRecognizer({100: 0.8}), self.frame, _rows(_face(100)), 0.0)
        owner, *_ = worker._analyze(_ScoreRecognizer({100: 0.1}), self.frame,
                                    _rows(_face(100, 0.9)), 3.0)
        self.assertFalse(owner)  # gone for longer than the memory

    def test_owner_briefly_lost_in_full_profile_is_remembered(self):
        self.analyze({100: 0.8}, _rows(_face(100)), 0.0)
        self.analyze({}, _rows(), 1.0)  # YuNet missed the face for a moment
        owner, *_ = self.analyze({102: 0.1}, _rows(_face(102, 1.0)), 1.6)
        self.assertTrue(owner)

    def test_identity_check_never_uses_memory(self):
        self.analyze({100: 0.8}, _rows(_face(100)), 0.0)
        owner, *_ = self.analyze({100: 0.1}, _rows(_face(100, 0.9)), 0.3, strict=True)
        self.assertFalse(owner)

    def test_a_stranger_who_turns_away_stays_a_stranger(self):
        self.analyze({100: 0.05}, _rows(_face(100)), 0.0)
        _, stranger, colors, _ = self.analyze({100: 0.05}, _rows(_face(100, 0.9)), 0.33)
        self.assertTrue(stranger)
        self.assertEqual(colors, [self.Worker._GUEST_COLOR])

    def test_new_template_forgets_who_was_where(self):
        self.analyze({100: 0.8}, _rows(_face(100)), 0.0)
        self.worker.set_guard(True, owner_features=[np.ones(1, np.float32)])
        owner, *_ = self.analyze({100: 0.1}, _rows(_face(100, 0.9)), 0.3)
        self.assertFalse(owner)

    def test_enrollment_sample_carries_the_head_turn(self):
        self.worker.set_enrolling(True)
        *_, sample = self.analyze({100: 0.8}, _rows(_face(100, -0.6)), 0.0)
        feature, yaw = sample
        self.assertEqual(feature.shape, (1,))
        self.assertAlmostEqual(yaw, -0.6, places=4)


class WorkerRunLoopTests(unittest.TestCase):
    def test_analysis_every_frame_throttled_sface_and_real_time_clip(self):
        import tempfile
        from unittest.mock import patch

        from PySide6.QtCore import Qt

        from privacy_guard.detection import CameraWorker

        worker = CameraWorker(0, MODEL)
        recognizer = _FakeRecognizer()
        worker._load_recognizer = lambda: recognizer
        worker.set_guard(True, owner_features=[np.ones(1, np.float32)])
        analyses, frames = [], []
        worker.analysis.connect(
            lambda owner, stranger, ts: analyses.append((owner, stranger, ts)),
            Qt.DirectConnection,
        )
        worker.frame_ready.connect(
            lambda img, count, ts: frames.append(ts), Qt.DirectConnection
        )
        with tempfile.TemporaryDirectory() as tmp:
            worker.set_camera_recording(True, Path(tmp))
            worker._open_camera = lambda: _FakeCapture(worker, 20)
            with patch("privacy_guard.detection.FaceCounter", _FakeCounter):
                worker.start()
                self.assertTrue(worker.wait(15000))
            self.assertEqual(len(frames), 20)
            self.assertEqual(len(analyses), 20)  # analysis on every frame
            self.assertTrue(all(a[:2] == (False, True) for a in analyses))
            span = frames[-1] - frames[0]
            expected_runs = span / worker.identify_interval + 1
            self.assertLessEqual(recognizer.calls, expected_runs + 1)
            self.assertLess(recognizer.calls, 20)
            # Camera clip is padded to real time: ~10 fps over the span.
            capture = cv2.VideoCapture(str(Path(tmp) / "camera.mp4"))
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()
            self.assertAlmostEqual(count, round(span * 10) + 1, delta=2)
            self.assertGreater(count, 20)


class PowerSavingTests(unittest.TestCase):
    def test_quiet_scene_samples_at_5fps_and_busy_at_10fps(self):
        from privacy_guard import detection
        from privacy_guard.detection import CameraWorker

        worker = CameraWorker(0, MODEL)
        self.assertEqual(worker.sample_interval(0, 100.0), detection.IDLE_SAMPLE_SECONDS)
        self.assertEqual(worker.sample_interval(1, 100.1), detection.IDLE_SAMPLE_SECONDS)
        # A second face (near or far) switches to 10 fps at once ...
        self.assertEqual(worker.sample_interval(2, 100.2), detection.ACTIVE_SAMPLE_SECONDS)
        # ... and it stays fast for a while after the scene calms down.
        self.assertEqual(worker.sample_interval(1, 102.0), detection.ACTIVE_SAMPLE_SECONDS)
        self.assertEqual(worker.sample_interval(1, 103.5), detection.IDLE_SAMPLE_SECONDS)
        for setter in (lambda on: worker.set_camera_recording(on, Path(".")),
                       worker.set_identify, worker.set_enrolling):
            setter(True)
            self.assertEqual(worker.sample_interval(0, 200.0), detection.ACTIVE_SAMPLE_SECONDS)
            setter(False)
            worker._busy_until = 0.0
            self.assertEqual(worker.sample_interval(0, 200.0), detection.IDLE_SAMPLE_SECONDS)
        self.assertEqual(detection.DNN_THREADS, 1)

    def test_no_preview_image_is_built_while_nobody_sees_it(self):
        from unittest.mock import patch

        from PySide6.QtCore import Qt

        from privacy_guard.detection import CameraWorker

        worker = CameraWorker(0, MODEL)
        worker.set_preview(False)
        frames = []
        worker.frame_ready.connect(
            lambda img, count, ts: frames.append((img, count)), Qt.DirectConnection)
        worker._open_camera = lambda: _FakeCapture(worker, 3)
        with patch("privacy_guard.detection.FaceCounter", _FakeCounter), \
                patch("privacy_guard.detection._preview_image") as draw:
            worker.start()
            self.assertTrue(worker.wait(15000))
        self.assertEqual(len(frames), 3)
        self.assertTrue(all(img is None and count == 1 for img, count in frames))
        draw.assert_not_called()


class CameraLostTests(unittest.TestCase):
    def test_read_failures_are_marked_worth_retrying(self):
        from unittest.mock import patch

        from PySide6.QtCore import Qt

        from privacy_guard.detection import CameraWorker

        class DeadCapture(_FakeCapture):
            def read(self):
                return False, None

        worker = CameraWorker(0, MODEL)
        errors = []
        worker.failed.connect(errors.append, Qt.DirectConnection)
        worker._open_camera = lambda: DeadCapture(worker, 0)
        with patch("privacy_guard.detection.FaceCounter", _FakeCounter):
            worker.start()
            self.assertTrue(worker.wait(15000))
        self.assertTrue(worker.recoverable)
        self.assertIn("连续读取失败", errors[0])

    def test_other_failures_are_not(self):
        from unittest.mock import patch

        from PySide6.QtCore import Qt

        from privacy_guard.detection import CameraWorker

        worker = CameraWorker(0, MODEL)
        errors = []
        worker.failed.connect(errors.append, Qt.DirectConnection)

        def denied():
            raise RuntimeError("没有摄像头权限。")

        worker._open_camera = denied
        with patch("privacy_guard.detection.FaceCounter", _FakeCounter):
            worker.start()
            self.assertTrue(worker.wait(15000))
        self.assertFalse(worker.recoverable)
        self.assertEqual(errors, ["摄像头检测未能继续：没有摄像头权限。"])


class OptionalRealImageTests(unittest.TestCase):
    def test_zero_one_and_two_real_faces(self) -> None:
        if not FACE_FIXTURE:
            self.skipTest("Pass --face-fixture or PRIVACY_GUARD_FACE_FIXTURE for real-image inference")
        fixture = Path(FACE_FIXTURE).resolve()
        self.assertTrue(fixture.is_file(), f"Missing fixture: {fixture}")
        crop = cv2.imread(str(fixture))
        self.assertIsNotNone(crop, f"Cannot decode image: {fixture}")
        height, width = crop.shape[:2]
        scale = min(240 / width, 360 / height)
        tile = cv2.resize(crop, (max(1, round(width * scale)), max(1, round(height * scale))))
        tile_height, tile_width = tile.shape[:2]
        top = (480 - tile_height) // 2
        one = np.full((480, 640, 3), 24, np.uint8)
        one[top : top + tile_height, 40 : 40 + tile_width] = tile
        two = one.copy()
        two[top : top + tile_height, 360 : 360 + tile_width] = cv2.flip(tile, 1)
        counter = FaceCounter(MODEL)
        for name, frame, expected in (
            ("blank", np.zeros((480, 640, 3), np.uint8), 0),
            ("one face", one, 1),
            ("two faces", two, 2),
        ):
            with self.subTest(name=name):
                start = time.perf_counter()
                faces = counter.detect(frame)
                elapsed_ms = (time.perf_counter() - start) * 1000
                scores = [round(float(score), 5) for score in faces[:, -1]]
                print(f"\n{name}: count={len(faces)}, confidence={scores}, inference={elapsed_ms:.1f} ms")
                self.assertEqual(len(faces), expected)


def _eyes_frame(shift, distance=60, eyes_y=200, cx=320):
    """Gray frame with two drawn eyes; ``shift`` moves both irises (-1..1)."""
    gray = np.full((480, 640), 150, np.uint8)
    for x in (cx - distance / 2, cx + distance / 2):
        size = (int(0.24 * distance), int(0.09 * distance))
        cv2.ellipse(gray, (int(x), eyes_y), size, 0, 0, 360, 230, -1)
        cv2.ellipse(gray, (int(x), eyes_y), size, 0, 180, 360, 60, 2)
        iris_x = int(x + shift * 0.24 * distance * 0.6)
        cv2.circle(gray, (iris_x, eyes_y), int(0.08 * distance), 45, -1)
        cv2.circle(gray, (iris_x, eyes_y), int(0.035 * distance), 15, -1)
    return gray


def _eyes_row(yaw=0.0, distance=60, eyes_y=200, cx=320, nose=0.5):
    """YuNet row matching :func:`_eyes_frame`; ``nose`` = pitch ratio."""
    half = distance / 2
    return np.array([cx - distance, eyes_y - 0.6 * distance, 2 * distance, 2 * distance,
                     cx - half, eyes_y, cx + half, eyes_y,
                     cx + yaw * half, eyes_y + nose * distance,
                     cx - 0.4 * distance, eyes_y + distance,
                     cx + 0.4 * distance, eyes_y + distance, 0.9], np.float32)


class GazeTests(unittest.TestCase):
    """2.12: who is looking at the screen (look mode)."""

    def test_head_turn_in_degrees(self):
        from privacy_guard.detection import head_yaw_degrees

        self.assertAlmostEqual(head_yaw_degrees(_eyes_row(0.0)), 0.0, places=3)
        self.assertAlmostEqual(head_yaw_degrees(_eyes_row(0.425)), 30.0, places=1)
        self.assertLess(head_yaw_degrees(_eyes_row(-0.425)), 0)
        self.assertAlmostEqual(head_yaw_degrees(_eyes_row(2.0)), 90.0, places=1)
        self.assertIsNone(head_yaw_degrees(np.zeros(4, np.float32)))

    def test_pitch_from_nose_height(self):
        from privacy_guard.detection import face_pitch

        self.assertAlmostEqual(face_pitch(_eyes_row(nose=0.5)), 0.5, places=3)
        self.assertAlmostEqual(face_pitch(_eyes_row(nose=0.9)), 0.9, places=3)

    def test_iris_position_inside_the_eye(self):
        from privacy_guard.detection import iris_offset

        row = _eyes_row()
        self.assertAlmostEqual(iris_offset(_eyes_frame(0.0), row), 0.0, delta=0.08)
        right = iris_offset(_eyes_frame(1.0), row)
        left = iris_offset(_eyes_frame(-1.0), row)
        self.assertGreater(right, 0.3)
        self.assertLess(left, -0.3)
        self.assertGreater(iris_offset(_eyes_frame(1.0), row), iris_offset(_eyes_frame(0.5), row))

    def test_iris_ignored_when_eyes_are_small_or_flat(self):
        from privacy_guard.detection import iris_offset

        self.assertIsNone(iris_offset(_eyes_frame(1.0, distance=24), _eyes_row(distance=24)))
        flat = np.full((480, 640), 120, np.uint8)  # eyes closed / dark room
        self.assertIsNone(iris_offset(flat, _eyes_row()))

    def test_looking_at_screen(self):
        from privacy_guard.detection import looking_at_screen

        flat = np.full((480, 640), 120, np.uint8)  # eyes can't be read
        self.assertTrue(looking_at_screen(_eyes_frame(0.0), _eyes_row(0.0)))
        self.assertTrue(looking_at_screen(flat, _eyes_row(0.15)))  # ~10°
        # When in doubt, guilty: eyes unreadable, a ~32° head turn could be a
        # side-eye peek, so it counts.
        self.assertTrue(looking_at_screen(flat, _eyes_row(0.45)))
        self.assertTrue(looking_at_screen(flat, np.zeros(4, np.float32)))  # no landmarks
        # Clearly away: profile, beyond what eyes can make up, head bent to a phone.
        self.assertFalse(looking_at_screen(flat, _eyes_row(2.0)))
        self.assertFalse(looking_at_screen(flat, _eyes_row(0.7)))  # ~55°
        self.assertFalse(looking_at_screen(flat, _eyes_row(0.0, nose=0.9)))
        # Eyes readable and turned further away than the head: not looking.
        self.assertFalse(looking_at_screen(_eyes_frame(1.0), _eyes_row(0.45)))

    def test_side_eye_peek_counts_as_looking(self):
        from privacy_guard.detection import gaze_degrees, looking_at_screen

        # Head turned ~25° to the image right, irises turned back to the left.
        row = _eyes_row(0.36)
        peek = _eyes_frame(-1.0)
        self.assertLess(abs(gaze_degrees(peek, row)), 18)
        self.assertTrue(looking_at_screen(peek, row))
        # Same head turn, eyes turned further away: not looking.
        self.assertFalse(looking_at_screen(_eyes_frame(1.0), row))

    def test_peekers_exclude_the_owner(self):
        from privacy_guard.detection import count_peekers

        faces = _rows(_face(100, size=120), _face(400, size=80))
        # Owner recognized: only the other person counts.
        self.assertEqual(count_peekers(faces, ["owner", "stranger"], [True, True]), 1)
        self.assertEqual(count_peekers(faces, ["owner", "stranger"], [True, False]), 0)
        # Owner recognized on the small face: the big one looking counts.
        self.assertEqual(count_peekers(faces, ["unsure", "owner"], [True, True]), 1)
        # Nobody recognized (no enrollment): the biggest face is you.
        self.assertEqual(count_peekers(faces, [None, None], [True, False]), 0)
        self.assertEqual(count_peekers(faces, None, [True, True]), 1)
        self.assertEqual(count_peekers(faces[:1], None, [True]), 0)
        # A sure stranger is never taken for you, even as the biggest face.
        self.assertEqual(count_peekers(faces, ["stranger", "unsure"], [True, False]), 1)
        self.assertEqual(count_peekers(faces, ["stranger", "unsure"], [True, True]), 1)
        self.assertEqual(count_peekers(faces, ["stranger", "stranger"], [True, True]), 2)
        self.assertEqual(count_peekers(np.empty((0, 15), np.float32), None, []), 0)

    def test_worker_reports_gaze_every_frame_only_in_look_mode(self):
        from unittest.mock import patch

        from PySide6.QtCore import Qt

        from privacy_guard.detection import CameraWorker

        for on in (False, True):
            worker = CameraWorker(0, MODEL)
            worker._load_recognizer = lambda: _FakeRecognizer()
            worker.set_guard(False, owner_features=[np.ones(1, np.float32)])
            worker.set_gaze(on)
            reports, frames = [], []
            worker.gaze.connect(lambda p, l, ts: reports.append((p, l, ts)), Qt.DirectConnection)
            worker.frame_ready.connect(lambda img, n, ts: frames.append(ts), Qt.DirectConnection)
            worker._open_camera = lambda: _FakeCapture(worker, 4)
            with patch("privacy_guard.detection.FaceCounter", _FakeCounter):
                worker.start()
                self.assertTrue(worker.wait(15000))
            self.assertEqual(len(frames), 4)
            self.assertEqual(len(reports), 4 if on else 0)
            if on:
                self.assertEqual([r[2] for r in reports], frames)

    def test_preview_marks_faces_that_look(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        faces = _rows(_face(100), _face(400))
        plain = _preview_image(frame, faces)
        marked = _preview_image(frame, faces, looking=[False, True])
        self.assertNotEqual(plain, marked)


class NearFaceFilterTests(unittest.TestCase):
    def test_split_by_distance(self):
        from privacy_guard.detection import split_by_distance

        faces = np.zeros((3, 15), np.float32)
        faces[:, 2] = (200, 60, 20)  # widths on a 640-wide frame
        near, far = split_by_distance(faces, 640, 0.10)
        self.assertEqual(near[:, 2].tolist(), [200.0])
        self.assertEqual(far[:, 2].tolist(), [60.0, 20.0])
        near, far = split_by_distance(faces, 640, 0.0)
        self.assertEqual(len(near), 3)
        self.assertEqual(len(far), 0)
        near, far = split_by_distance(np.empty((0, 15), np.float32), 640, 0.1)
        self.assertEqual((len(near), len(far)), (0, 0))

    def test_presets_are_increasing_and_start_with_off(self):
        from privacy_guard.detection import NEAR_FACE_PRESETS

        values = [v for _, v in NEAR_FACE_PRESETS]
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values, sorted(values))



if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--face-fixture")
    args, remaining = parser.parse_known_args()
    if args.face_fixture:
        FACE_FIXTURE = args.face_fixture
    unittest.main(argv=[sys.argv[0], *remaining])
