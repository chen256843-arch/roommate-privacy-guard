"""Local YuNet face counting, optional SFace recognition, and a camera worker.

Live camera images stay in memory for detection and preview. Frames are
written to disk only while recording is explicitly switched on (see
:mod:`privacy_guard.recording`); nothing here uploads anything.
"""

from __future__ import annotations

import math
import platform
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from .recording import VideoSink, save_image

# OpenCV's recommended cosine threshold for "same identity" with SFace.
OWNER_MATCH_THRESHOLD = 0.363
# Side faces: SFace is trained on faces seen from the front and scores a turned
# head of the owner low, so a low score on a turned face means "can't tell",
# never "stranger". ``face_yaw`` measures the turn from YuNet's landmarks: how
# far the nose sits off the middle of the eyes, in half eye-distances. About 0
# facing the camera, ~0.4 at 30°, ~0.65 at 45°, 1 or more near full profile.
SIDE_FACE_YAW = 0.45
# A front face scoring between this and OWNER_MATCH_THRESHOLD (odd light, a hand
# on the chin) is also "can't tell"; different people score well below it.
STRANGER_BELOW = 0.30
# A face that could not be judged keeps the last sure answer (owner / stranger)
# for the face at the same spot, as long as that face was seen this recently.
TRACK_MEMORY_SECONDS = 2.0
# Owner recognition (SFace, ~30-50 ms per face) runs at most this often; frames
# in between reuse the last result. ~3 checks per second is far faster than
# the 1.5-2 s triggers that act on it.
IDENTIFY_INTERVAL_SECONDS = 0.33
# Camera clips are written at this rate; slow frames are padded to real time.
CAMERA_VIDEO_FPS = 10.0
# Sampling: 10 fps while something is going on (two or more faces, a cover
# up, recording, enrolling), 5 fps when the scene is quiet. Halves the work
# while you watch alone; a second face is still seen within 0.2 s.
ACTIVE_SAMPLE_SECONDS = 0.1
IDLE_SAMPLE_SECONDS = 0.2
STAY_ACTIVE_SECONDS = 3.0  # keep 10 fps this long after the last busy frame
# One OpenCV thread: at 640x480 YuNet takes ~10 ms single-threaded, and the
# default thread pool burns ~65% more CPU for the same work.
DNN_THREADS = 1


class CameraLostError(RuntimeError):
    """The camera could not be opened or stopped delivering frames.

    Usually temporary (the Mac just woke up, another app briefly held the
    camera), so the window retries on its own instead of giving up."""


class FaceCounter:
    """Thin, synchronous wrapper around OpenCV Zoo's 2023mar YuNet model.

    ``detect`` accepts a BGR uint8 image and returns one 15-value row per face:
    x, y, width, height, five landmark pairs, confidence.
    """

    def __init__(self, model_path: Path, confidence: float = 0.8) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"找不到人脸检测模型：{model_path.name}")
        if not math.isfinite(confidence) or not 0.0 < confidence <= 1.0:
            raise ValueError("人脸检测置信度必须大于 0 且不超过 1。")
        self._input_size = (320, 320)
        self._detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            self._input_size,
            float(confidence),
            0.3,
            5000,
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Count candidates on one image; no camera or GUI is required."""
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.shape[0] < 1
            or frame.shape[1] < 1
            or frame.dtype != np.uint8
        ):
            raise ValueError("检测图像必须是非空的 BGR uint8 三通道图像。")
        image_size = (frame.shape[1], frame.shape[0])
        if image_size != self._input_size:
            self._detector.setInputSize(image_size)
            self._input_size = image_size
        _, faces = self._detector.detect(np.ascontiguousarray(frame))
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        return faces


class FaceRecognizer:
    """Wrap OpenCV Zoo's SFace model for 1:1 owner verification.

    ``feature`` aligns and embeds one detected face (a 15-value YuNet row) into
    a 128-D vector. ``cosine`` compares two embeddings; values at or above
    :data:`OWNER_MATCH_THRESHOLD` indicate the same person.
    """

    def __init__(self, model_path: Path) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"找不到人脸识别模型：{model_path.name}")
        self._recognizer = cv2.FaceRecognizerSF.create(str(model_path), "")

    def feature(self, frame: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        row = np.ascontiguousarray(face_row, dtype=np.float32).reshape(1, -1)
        aligned = self._recognizer.alignCrop(np.ascontiguousarray(frame), row)
        return self._recognizer.feature(aligned).copy()

    def cosine(self, feature_a: np.ndarray, feature_b: np.ndarray) -> float:
        return float(
            self._recognizer.match(
                feature_a, feature_b, cv2.FaceRecognizerSF_FR_COSINE
            )
        )

    def best_match(self, feature: np.ndarray, owner_features) -> float:
        """Highest cosine similarity between ``feature`` and any owner sample."""
        best = -1.0
        for sample in owner_features:
            best = max(best, self.cosine(feature, sample))
        return best


def face_yaw(face_row) -> float | None:
    """Head turn from a YuNet row; negative = nose towards the image's left.

    ``None`` when the row has no landmarks. When the eyes nearly overlap
    (full profile) the value is ±2.
    """
    row = np.asarray(face_row, dtype=np.float32).reshape(-1)
    if row.size < 14:
        return None
    width = float(row[2])
    right_eye_x, left_eye_x, nose_x = float(row[4]), float(row[6]), float(row[8])
    if width <= 0 or not (right_eye_x or left_eye_x or nose_x):
        return None
    middle = (right_eye_x + left_eye_x) / 2.0
    half = abs(left_eye_x - right_eye_x) / 2.0
    if half < 0.06 * width:
        return 2.0 if nose_x >= middle else -2.0
    return (nose_x - middle) / half


# ---- "Is this person looking at the screen?" ------------------------------
# The camera sits on the screen, so looking at the screen means looking (about)
# at the camera: gaze within ~15° of it. The gaze is the head turn plus, when
# the eyes are big enough in the picture, where the iris sits inside the eye.
#
# When in doubt, guilty: a face counts as looking unless it is clearly looking
# away. No landmarks -> looking; eyes too small / dark to read -> they might be
# side-eyeing, so any head turn the eyes could make up for counts as looking.
LOOK_MAX_DEGREES = 18.0  # gaze within this of the camera: looking at the screen
LOOK_MARGIN_DEGREES = 7.0  # plus this much for the error of the eye reading
LOOK_HEAD_LIMIT_DEGREES = 50.0  # a head turned further is never looking
# Nose height between the eye line (0) and the mouth line (1). About 0.5 facing
# the camera; a head bent well down (a phone in the lap) pushes it towards 1, a
# head tipped far back towards 0.
LOOK_PITCH_RANGE = (0.15, 0.85)
IRIS_MIN_EYE_DISTANCE = 34.0  # px between the eyes (~1 m away) to read the iris
EYE_DEGREES_PER_OFFSET = 35.0  # iris at the corner of the eye ≈ 35° sideways
EYE_MAX_DEGREES = 25.0
# Keep counting a face as looking this long after the last look (one missed
# frame must not restart the hold time).
LOOK_HOLD_SECONDS = 0.35


def head_yaw_degrees(face_row) -> float | None:
    """Head turn in degrees (sign as :func:`face_yaw`); ``None`` without landmarks."""
    value = face_yaw(face_row)
    if value is None:
        return None
    return math.degrees(math.asin(max(-1.0, min(1.0, value / 0.85))))


def face_pitch(face_row) -> float | None:
    """Nose height between eye line (0) and mouth line (1); ~0.5 facing the camera."""
    row = np.asarray(face_row, dtype=np.float32).reshape(-1)
    if row.size < 14:
        return None
    eyes = (float(row[5]) + float(row[7])) / 2.0
    mouth = (float(row[11]) + float(row[13])) / 2.0
    span = mouth - eyes
    if span <= 1.0:
        return None
    return (float(row[9]) - eyes) / span


def _eye_offset(gray: np.ndarray, cx: float, cy: float, distance: float) -> float | None:
    """Iris position inside one eye: -1 (image left) .. 1 (image right)."""
    half_w, half_h = 0.30 * distance, 0.13 * distance
    left, right = int(round(cx - half_w)), int(round(cx + half_w))
    top, bottom = int(round(cy - half_h)), int(round(cy + half_h))
    if left < 0 or top < 0 or right > gray.shape[1] or bottom > gray.shape[0]:
        return None
    crop = gray[top:bottom, left:right]
    if crop.shape[0] < 5 or crop.shape[1] < 10:
        return None
    crop = cv2.GaussianBlur(crop, (3, 3), 0).astype(np.float32)
    if float(crop.max() - crop.min()) < 25:
        return None  # flat: eye closed, glare or too dark to tell
    # Eye opening: columns that reach down to dark (lashes, lid line, iris).
    reach = np.percentile(crop, 35)
    columns = np.where(crop.min(axis=0) <= reach)[0]
    if len(columns) < 6:
        return None
    start, end = float(columns[0]), float(columns[-1])
    half = (end - start) / 2.0
    if half < 3:
        return None
    # Iris: columns with a tall run of very dark pixels (lashes only add 1-2).
    dark = (crop <= np.percentile(crop, 15)).sum(axis=0).astype(np.float32)
    weights = np.clip(dark - np.median(dark), 0, None)
    if float(weights.sum()) <= 0:
        return None
    iris = float((weights * np.arange(len(weights))).sum() / weights.sum())
    return max(-1.0, min(1.0, (iris - (start + half)) / half))


def iris_offset(gray: np.ndarray, face_row) -> float | None:
    """Mean iris offset of both eyes; ``None`` when the eyes are too small."""
    row = np.asarray(face_row, dtype=np.float32).reshape(-1)
    if gray is None or row.size < 14:
        return None
    (ax, ay), (bx, by) = (float(row[4]), float(row[5])), (float(row[6]), float(row[7]))
    distance = math.hypot(bx - ax, by - ay)
    if distance < IRIS_MIN_EYE_DISTANCE:
        return None
    offsets = [o for o in (_eye_offset(gray, ax, ay, distance),
                           _eye_offset(gray, bx, by, distance)) if o is not None]
    if not offsets:
        return None
    return float(sum(offsets) / len(offsets))


def gaze_degrees(gray: np.ndarray, face_row) -> float | None:
    """Sideways gaze relative to the camera: head turn plus eye turn."""
    head = head_yaw_degrees(face_row)
    if head is None:
        return None
    offset = iris_offset(gray, face_row)
    eyes = 0.0 if offset is None else max(
        -EYE_MAX_DEGREES, min(EYE_MAX_DEGREES, offset * EYE_DEGREES_PER_OFFSET))
    return head + eyes


def looking_at_screen(gray: np.ndarray, face_row) -> bool:
    """Whether this face may be looking at the screen (≈ at the camera).

    Doubt counts as looking: only a face clearly turned or bent away is not.
    """
    head = head_yaw_degrees(face_row)
    if head is None:
        return True  # can't tell which way it faces
    if abs(head) > LOOK_HEAD_LIMIT_DEGREES:
        return False
    pitch = face_pitch(face_row)
    if pitch is not None and not (LOOK_PITCH_RANGE[0] <= pitch <= LOOK_PITCH_RANGE[1]):
        return False
    offset = iris_offset(gray, face_row)
    if offset is None:
        # Eyes unreadable: the eyes alone can turn up to EYE_MAX_DEGREES.
        return abs(head) <= LOOK_MAX_DEGREES + EYE_MAX_DEGREES
    gaze = head + max(-EYE_MAX_DEGREES, min(EYE_MAX_DEGREES, offset * EYE_DEGREES_PER_OFFSET))
    return abs(gaze) <= LOOK_MAX_DEGREES + LOOK_MARGIN_DEGREES


def count_peekers(faces, labels, looking) -> int:
    """How many people other than the owner are looking at the screen.

    The owner is the face recognized as the owner. When nobody is (no
    enrollment, odd light), one person at the screen is still you: the biggest
    face that is not a sure stranger. Everyone else is presumed a peeker.
    """
    if faces is None or len(faces) == 0:
        return 0
    labels = list(labels or [None] * len(faces))
    owners = {i for i, label in enumerate(labels) if label == "owner"}
    if not owners:
        maybe_you = [i for i, label in enumerate(labels) if label != "stranger"]
        if maybe_you:
            owners = {max(maybe_you, key=lambda i: float(faces[i][2]) * float(faces[i][3]))}
    return sum(1 for i in range(len(faces)) if looking[i] and i not in owners)


# "Only count nearby faces": a face counts when its box is at least this share
# of the frame width. With a laptop camera (~70° wide) a 15 cm face is about
# 0.15 / (1.4 * distance_m) of the width: ~0.10 at 1 m, ~0.05 at 2 m.
NEAR_FACE_PRESETS = (
    ("不限距离", 0.0),
    ("3 米以内", 0.036),
    ("2 米以内", 0.054),
    ("1 米以内（走到身后）", 0.10),
)


def split_by_distance(faces: np.ndarray, frame_width: int, min_ratio: float):
    """Return (near, far) faces; with ``min_ratio`` 0 every face is near."""
    if faces is None or len(faces) == 0 or not min_ratio or frame_width <= 0:
        empty = np.empty((0, 15), dtype=np.float32)
        return (faces if faces is not None else empty), empty
    widths = np.asarray(faces, dtype=np.float32)[:, 2] / float(frame_width)
    keep = widths >= float(min_ratio)
    return faces[keep], faces[~keep]


def largest_face_index(faces: np.ndarray) -> int:
    """Index of the face with the biggest box; ``-1`` when there are none."""
    if faces is None or len(faces) == 0:
        return -1
    areas = [float(face[2]) * float(face[3]) for face in faces]
    return int(np.argmax(areas))


def _fit_frame(frame: np.ndarray) -> np.ndarray:
    """Keep inference and preview within 640×480 without distorting faces."""
    height, width = frame.shape[:2]
    scale = min(640.0 / width, 480.0 / height)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if new_size == (width, height):
        return frame
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(frame, new_size, interpolation=interpolation)


def _canvas(frame: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Letterbox a fitted frame onto the fixed 640×480 preview/record canvas."""
    height, width = frame.shape[:2]
    canvas = np.full((480, 640, 3), (24, 19, 16), dtype=np.uint8)
    left, top = (640 - width) // 2, (480 - height) // 2
    canvas[top : top + height, left : left + width] = frame
    return canvas, left, top


def _preview_image(
    frame: np.ndarray, faces: np.ndarray, box_colors=None, far_faces=None, looking=None
) -> QImage:
    """Draw boxes in the detector's coordinates and letterbox into a QImage.

    ``box_colors`` optionally supplies a per-face BGR color; by default every
    box is drawn in the standard green used across the preview.
    """
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    for face in (far_faces if far_faces is not None else ()):
        x, y, w, h = [int(round(float(v))) for v in face[:4]]
        cv2.rectangle(annotated, (max(0, x), max(0, y)),
                      (min(width - 1, x + w), min(height - 1, y + h)), (150, 150, 150), 1)
        cv2.putText(annotated, "far", (max(0, x), max(12, y - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)
    for index, face in enumerate(faces):
        x, y, box_width, box_height = [float(value) for value in face[:4]]
        left = max(0, min(width - 1, round(x)))
        top = max(0, min(height - 1, round(y)))
        right = max(0, min(width - 1, round(x + box_width)))
        bottom = max(0, min(height - 1, round(y + box_height)))
        if right <= left or bottom <= top:
            continue
        color = (94, 222, 140)
        if box_colors is not None and index < len(box_colors) and box_colors[index]:
            color = box_colors[index]
        cv2.rectangle(annotated, (left, top), (right, bottom), color, 2)
        if looking is not None and index < len(looking) and looking[index]:
            # "Looking at the screen": a red eye mark under the box.
            cx = (left + right) // 2
            mark_y = min(height - 8, bottom + 12)
            cv2.ellipse(annotated, (cx, mark_y), (14, 7), 0, 0, 360, (60, 60, 235), 2, cv2.LINE_AA)
            cv2.circle(annotated, (cx, mark_y), 4, (60, 60, 235), -1, cv2.LINE_AA)
        score = f"{float(face[-1]):.0%}"
        cv2.putText(
            annotated,
            score,
            (left, max(15, top - 7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    canvas, _, _ = _canvas(annotated)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    # The copy owns its bytes after numpy's temporary buffer goes out of scope.
    return QImage(rgb.data, 640, 480, rgb.strides[0], QImage.Format_RGB888).copy()


class CameraWorker(QThread):
    """Read and process the selected camera entirely off the Qt GUI thread.

    Frames are emitted at no more than 10 fps. The timestamp represents the
    fresh camera sample, before inference; consumers can ignore stale results.

    When guard mode is enabled via :meth:`set_guard`, each frame is also matched
    against the enrolled owner and an :attr:`analysis` signal reports whether the
    owner is present and whether a single stranger is alone on camera. While
    :meth:`set_enrolling` is on, the largest face's embedding is emitted through
    :attr:`owner_sample`. Silent camera recording is toggled with
    :meth:`set_camera_recording` and a one-off photo is requested with
    :meth:`request_snapshot`; frames are written in this thread so the GUI
    never handles raw video.

    ``stop`` requests interruption. Some camera drivers can block inside read;
    the GUI must retain this worker until ``finished`` is emitted.
    """

    frame_ready = Signal(object, int, float)
    analysis = Signal(bool, bool, float)  # owner_present, stranger_alone, timestamp
    owner_sample = Signal(object)  # (128-D embedding, yaw) of the largest face while enrolling
    snapshot_saved = Signal(str, bool)  # path, success
    owner_verified = Signal(bool)  # result of a one-shot live owner face check
    gaze = Signal(int, int, float)  # people looking (not the owner), all looking, timestamp
    failed = Signal(str)
    opened = Signal()

    # Owner/guest preview box colors (BGR).
    _OWNER_COLOR = (120, 222, 94)
    _GUEST_COLOR = (70, 110, 240)
    _UNSURE_COLOR = (40, 190, 245)  # amber: side face / can't tell, not a stranger
    _COLORS = {"owner": _OWNER_COLOR, "stranger": _GUEST_COLOR, "unsure": _UNSURE_COLOR}

    def __init__(
        self,
        camera_index: int,
        model_path: Path,
        confidence: float = 0.8,
        recognizer_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.camera_index = int(camera_index)
        self.model_path = Path(model_path)
        self.confidence = float(confidence)
        self.recognizer_path = Path(recognizer_path) if recognizer_path else None
        self._lock = threading.Lock()
        self._guard_enabled = False
        self._owner_features: list[np.ndarray] = []
        self._match_threshold = OWNER_MATCH_THRESHOLD
        self._enrolling = False
        self._rec_on = False
        self._rec_dir: Path | None = None
        self._snapshots: list[tuple[Path, str]] = []  # photos to take from the next frame
        self._verify_requested = False
        self._identify = False  # recognize faces while a blackout is shown
        self._min_face_ratio = 0.0  # ignore faces narrower than this share of the frame
        self._preview = True  # build preview images (off while nobody can see them)
        self.recoverable = False  # last failure was CameraLostError (worth retrying)
        self._busy_until = 0.0  # stay at the active frame rate until this time
        self.identify_interval = IDENTIFY_INTERVAL_SECONDS
        # Last recognition: (time, face centers, owner_present, stranger_alone,
        # box colors). Cleared whenever the owner template changes.
        self._identity_cache = None
        self._identity_gen = 0  # bumped on template change; drops stale results
        # Recent sure answers per face: (center_x, center_y, width, time, label).
        self._tracks: list[tuple] = []
        self._gaze = False  # watch who is looking at the screen
        self._labels: list = []  # per-face labels of the last recognition

    # ---- GUI-thread controls (thread-safe) --------------------------------
    def set_guard(self, enabled: bool, owner_features=None, threshold=None) -> None:
        with self._lock:
            self._guard_enabled = bool(enabled)
            if owner_features is not None:
                self._owner_features = list(owner_features)
            if threshold is not None:
                self._match_threshold = float(threshold)
            self._identity_cache = None
            self._identity_gen += 1
            self._tracks = []

    def set_enrolling(self, enrolling: bool) -> None:
        with self._lock:
            self._enrolling = bool(enrolling)

    def set_camera_recording(self, on: bool, session_dir: Path | None = None) -> None:
        with self._lock:
            self._rec_on = bool(on)
            self._rec_dir = Path(session_dir) if session_dir else None

    def request_snapshot(self, path: Path, label: str = "CAM") -> None:
        """Save the next clean camera frame (no boxes) to ``path``."""
        with self._lock:
            self._snapshots.append((Path(path), label))

    def set_min_face_ratio(self, ratio: float) -> None:
        """Only count faces at least ``ratio`` of the frame width (0 = all)."""
        with self._lock:
            self._min_face_ratio = max(0.0, float(ratio or 0.0))
            self._identity_cache = None

    def set_preview(self, on: bool) -> None:
        """Skip drawing preview frames while the window is not on screen."""
        with self._lock:
            self._preview = bool(on)

    def sample_interval(self, face_total: int, now: float) -> float:
        """Seconds until the next camera sample (see ACTIVE/IDLE_SAMPLE_SECONDS)."""
        with self._lock:
            busy = (self._rec_on or self._enrolling or self._identify
                    or self._verify_requested)
        if busy or face_total >= 2:
            self._busy_until = now + STAY_ACTIVE_SECONDS
        return ACTIVE_SAMPLE_SECONDS if now < self._busy_until else IDLE_SAMPLE_SECONDS

    def set_identify(self, on: bool) -> None:
        """Keep owner recognition running (e.g. to auto-close a blackout)."""
        with self._lock:
            self._identify = bool(on)

    def set_gaze(self, on: bool) -> None:
        """Report who is looking at the screen (signal :attr:`gaze`) every frame."""
        with self._lock:
            self._gaze = bool(on)

    def _gaze_check(self, frame, faces, labels):
        """Return (peekers, lookers, per-face looking flags)."""
        if faces is None or len(faces) == 0:
            return 0, 0, []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        looking = [looking_at_screen(gray, face) for face in faces]
        return count_peekers(faces, labels, looking), sum(looking), looking

    def request_verify(self) -> None:
        """Verify on the next frame whether the enrolled owner is present."""
        with self._lock:
            self._verify_requested = True

    def stop(self) -> None:
        self.requestInterruption()

    def _take_pending_snapshot(self, frame: np.ndarray) -> None:
        with self._lock:
            pending, self._snapshots = self._snapshots, []
        for path, label in pending:
            try:
                save_image(path, frame, label)
            except Exception:
                self.snapshot_saved.emit(str(path), False)
            else:
                self.snapshot_saved.emit(str(path), True)

    def _open_camera(self) -> cv2.VideoCapture | None:
        if platform.system() == "Darwin" and not self.isInterruptionRequested():
            from .macos import ensure_media_access

            if not ensure_media_access("camera"):
                raise RuntimeError(
                    "没有摄像头权限。请在「系统设置 → 隐私与安全性 → 摄像头」中允许隐私卫士，"
                    "然后重新开始监测。"
                )
        backends = (
            (cv2.CAP_DSHOW, cv2.CAP_MSMF)
            if platform.system() == "Windows"
            else (cv2.CAP_AVFOUNDATION, cv2.CAP_ANY)
            if platform.system() == "Darwin"
            else (cv2.CAP_ANY,)
        )
        for backend in backends:
            if self.isInterruptionRequested():
                return None
            capture = cv2.VideoCapture()
            try:
                if capture.open(self.camera_index, backend) and capture.isOpened():
                    return capture
            except cv2.error:
                pass
            capture.release()
        if not self.isInterruptionRequested():
            raise CameraLostError(
                "无法打开摄像头。请检查摄像头编号、"
                + ("「系统设置 → 隐私与安全性 → 摄像头」里是否允许隐私卫士，"
                   if platform.system() == "Darwin" else "Windows 摄像头权限，")
                + "并关闭正在占用摄像头的应用。"
            )
        return None

    def _wait_until(self, deadline: float) -> None:
        while not self.isInterruptionRequested():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self.msleep(max(1, min(25, math.ceil(remaining * 1000))))

    def _load_recognizer(self) -> FaceRecognizer | None:
        if self.recognizer_path is None or not self.recognizer_path.is_file():
            return None
        try:
            return FaceRecognizer(self.recognizer_path)
        except Exception:
            return None

    def _analyze(self, recognizer, frame, faces, now=None, strict=False):
        """Return (owner_present, stranger_alone, box_colors, enroll_sample).

        Each face is "owner", "stranger" or "unsure" (turned head, borderline
        score, no embedding). Only a sure stranger alone counts as
        ``stranger_alone``. An unsure face takes the last sure answer of the
        face at the same spot (turning your head keeps you the owner), except
        when ``strict`` (identity checks that replace a password). While
        enrolling, ``enroll_sample`` is ``(feature, yaw)`` of the largest face.
        """
        with self._lock:
            owner_features = list(self._owner_features)
            threshold = self._match_threshold
            enrolling = self._enrolling
        box_colors = [None] * len(faces)
        largest = largest_face_index(faces)
        enroll_sample = None
        labels = [None] * len(faces)
        self._labels = list(labels)
        if recognizer is None:
            return None, False, box_colors, None
        if owner_features:
            for index, face in enumerate(faces):
                try:
                    feature = recognizer.feature(frame, face)
                except Exception:
                    labels[index] = "unsure"
                    continue
                score = recognizer.best_match(feature, owner_features)
                if score >= threshold:
                    labels[index] = "owner"
                    continue
                yaw = face_yaw(face)
                turned = yaw is not None and abs(yaw) > SIDE_FACE_YAW
                borderline = score >= min(STRANGER_BELOW, threshold)
                labels[index] = "unsure" if turned or borderline else "stranger"
            if not strict:
                labels = self._follow_tracks(faces, labels,
                                             time.monotonic() if now is None else now)
            box_colors = [self._COLORS.get(label) for label in labels]
        if enrolling and largest >= 0:
            try:
                enroll_sample = (recognizer.feature(frame, faces[largest]),
                                 face_yaw(faces[largest]))
            except Exception:
                enroll_sample = None
        self._labels = list(labels)
        owner_present = "owner" in labels
        stranger_alone = (len(faces) == 1 and labels[0] == "stranger"
                          and bool(owner_features))
        return owner_present, stranger_alone, box_colors, enroll_sample

    def _follow_tracks(self, faces, labels, now: float) -> list:
        """Give unsure faces the last sure label of the face at the same spot."""
        tracks = [t for t in self._tracks if now - t[3] <= TRACK_MEMORY_SECONDS]
        used = set()
        kept = []
        labels = list(labels)
        for index, face in enumerate(faces):
            x, y, width, height = (float(v) for v in face[:4])
            cx, cy = x + width / 2.0, y + height / 2.0
            best, best_distance = None, float("inf")
            for number, (tx, ty, tw, _, _) in enumerate(tracks):
                distance = float(np.hypot(cx - tx, cy - ty))
                if number not in used and distance < 0.6 * max(width, tw) and distance < best_distance:
                    best, best_distance = number, distance
            if best is not None:
                used.add(best)
                if labels[index] == "unsure":
                    labels[index] = tracks[best][4]
            if labels[index] in ("owner", "stranger"):
                kept.append((cx, cy, width, now, labels[index]))
        # A face missed for a moment (YuNet can drop a full profile) is kept.
        kept.extend(t for number, t in enumerate(tracks) if number not in used)
        self._tracks = kept
        return labels

    @staticmethod
    def _face_centers(faces) -> np.ndarray:
        if faces is None or len(faces) == 0:
            return np.zeros((0, 2), np.float32)
        boxes = np.asarray(faces, dtype=np.float32)[:, :4]
        return boxes[:, :2] + boxes[:, 2:4] / 2.0

    def _recognize(self, recognizer, frame, faces, now: float, fresh: bool, strict: bool = False):
        """Throttled :meth:`_analyze`: reuse the last result between checks.

        A fresh recognition runs when ``fresh`` is requested (verification,
        enrollment), when the cached result is older than
        :attr:`identify_interval`, or when the number of faces changed. Reused
        box colors follow each face by nearest center so they do not swap.
        Returns the same tuple as :meth:`_analyze` plus whether it was fresh.
        """
        count = 0 if faces is None else len(faces)
        with self._lock:
            cache = self._identity_cache
            generation = self._identity_gen
        if (
            not fresh
            and cache is not None
            and now - cache[0] < self.identify_interval
            and len(cache[1]) == count
        ):
            _, old_centers, owner_present, stranger_alone, old_colors, old_labels = cache
            colors = [None] * count
            labels = [None] * count
            if count:
                centers = self._face_centers(faces)
                for index, center in enumerate(centers):
                    nearest = int(np.argmin(((old_centers - center) ** 2).sum(axis=1)))
                    colors[index] = old_colors[nearest]
                    labels[index] = old_labels[nearest]
            self._labels = labels
            return owner_present, stranger_alone, colors, None, False
        owner_present, stranger_alone, colors, sample = self._analyze(
            recognizer, frame, faces, now, strict)
        with self._lock:
            if generation == self._identity_gen:  # template unchanged meanwhile
                self._identity_cache = (
                    now, self._face_centers(faces), owner_present, stranger_alone,
                    list(colors), list(self._labels),
                )
        return owner_present, stranger_alone, colors, sample, True

    def _record_frame(self, sink, frame, timestamp=None) -> "VideoSink | None":
        """Open/continue/close the camera sink to match the recording flag."""
        with self._lock:
            rec_on = self._rec_on
            rec_dir = self._rec_dir
        if rec_on and rec_dir is not None:
            if sink is None:
                sink = VideoSink(rec_dir / "camera.mp4", fps=CAMERA_VIDEO_FPS, label="CAM")
            canvas, _, _ = _canvas(frame)
            sink.write(canvas, timestamp)
            return sink
        if sink is not None:
            sink.close()
        return None

    def run(self) -> None:
        capture: cv2.VideoCapture | None = None
        sink: VideoSink | None = None
        try:
            if self.isInterruptionRequested():
                return
            try:
                cv2.setNumThreads(DNN_THREADS)
            except cv2.error:
                pass
            counter = FaceCounter(self.model_path, self.confidence)
            # The SFace model (~38 MB) is loaded lazily, only once guard mode,
            # enrollment or a verification first needs it, so pure multi-person
            # monitoring never pays its memory or startup cost.
            recognizer: FaceRecognizer | None = None
            recognizer_tried = False
            capture = self._open_camera()
            if capture is None or self.isInterruptionRequested():
                return
            for prop, value in (
                (cv2.CAP_PROP_FRAME_WIDTH, 640),
                (cv2.CAP_PROP_FRAME_HEIGHT, 480),
                (cv2.CAP_PROP_FPS, 10),
                (cv2.CAP_PROP_BUFFERSIZE, 1),
            ):
                try:
                    capture.set(prop, value)
                except cv2.error:
                    # Camera drivers may ignore optional format requests.
                    pass
            if self.isInterruptionRequested():
                return
            self.opened.emit()
            next_sample = time.monotonic()
            failed_reads = 0
            while not self.isInterruptionRequested():
                self._wait_until(next_sample)
                if self.isInterruptionRequested():
                    break
                ok, frame = capture.read()
                sampled_at = time.monotonic()
                next_sample = sampled_at + ACTIVE_SAMPLE_SECONDS
                if self.isInterruptionRequested():
                    break
                if not ok or frame is None or frame.size == 0:
                    failed_reads += 1
                    if failed_reads >= 5:
                        raise CameraLostError(
                            "摄像头连续读取失败。请重新连接摄像头，并检查是否被其他应用占用。"
                        )
                    continue
                failed_reads = 0
                mirrored = _fit_frame(cv2.flip(frame, 1))
                with self._lock:
                    min_ratio = self._min_face_ratio
                faces, far_faces = split_by_distance(
                    counter.detect(mirrored), mirrored.shape[1], min_ratio)
                next_sample = sampled_at + self.sample_interval(
                    len(faces) + len(far_faces), sampled_at)
                if self.isInterruptionRequested():
                    break

                with self._lock:
                    verify = self._verify_requested
                    self._verify_requested = False
                    enrolling = self._enrolling
                    gaze_on = self._gaze
                    need_analysis = (
                        self._guard_enabled or enrolling or self._identify or verify
                        # Look mode: tell the owner from the others once a
                        # second person is there.
                        or (gaze_on and bool(self._owner_features) and len(faces) >= 2)
                    )
                    if not need_analysis:
                        self._identity_cache = None
                        self._tracks = []
                if need_analysis and not recognizer_tried:
                    recognizer = self._load_recognizer()
                    recognizer_tried = True
                box_colors = None
                self._labels = [None] * len(faces)
                if need_analysis and recognizer is not None:
                    # Recognition is throttled, but ``analysis`` is still sent
                    # every frame so the hold triggers never see a frame gap.
                    owner_present, stranger_alone, box_colors, sample, _ = self._recognize(
                        recognizer, mirrored, faces, sampled_at,
                        fresh=verify or enrolling, strict=verify,
                    )
                    if sample is not None:
                        self.owner_sample.emit(sample)
                    if verify:
                        self.owner_verified.emit(bool(owner_present))
                    if owner_present is not None:
                        self.analysis.emit(
                            bool(owner_present), bool(stranger_alone), sampled_at
                        )
                elif verify:
                    # No recognizer or no owner template: cannot confirm identity.
                    self.owner_verified.emit(False)

                looking = None
                if gaze_on:
                    peekers, lookers, looking = self._gaze_check(mirrored, faces, self._labels)
                    self.gaze.emit(int(peekers), int(lookers), sampled_at)

                # Photo first, then recording: a snapshot requested together with
                # a new recording is taken from the frame before writing starts.
                self._take_pending_snapshot(mirrored)
                sink = self._record_frame(sink, mirrored, sampled_at)
                with self._lock:
                    want_preview = self._preview
                preview = (_preview_image(mirrored, faces, box_colors, far_faces, looking)
                           if want_preview else None)
                self.frame_ready.emit(preview, len(faces), sampled_at)
        except Exception as exc:
            self.recoverable = isinstance(exc, CameraLostError)
            if not self.isInterruptionRequested():
                detail = str(exc).strip() or type(exc).__name__
                self.failed.emit(f"摄像头检测未能继续：{detail}")
        finally:
            if sink is not None:
                sink.close()
            if capture is not None:
                capture.release()
