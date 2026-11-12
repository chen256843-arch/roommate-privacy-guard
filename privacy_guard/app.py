from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, QSize, QEventLoop, QObject, Signal
from PySide6.QtGui import (
    QColor, QPainter, QPen, QPixmap, QIcon, QFont, QFontDatabase, QCloseEvent,
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton,
    QHBoxLayout, QVBoxLayout, QComboBox, QDoubleSpinBox, QAbstractButton,
    QAbstractSpinBox, QToolButton,
    QSystemTrayIcon, QMenu, QStackedWidget, QSizePolicy, QScrollArea, QFileDialog,
    QInputDialog, QLineEdit, QMessageBox,
)

from .detection import CameraWorker, OWNER_MATCH_THRESHOLD
from .policy import AlertPolicy, HoldTrigger, ArmState
from .recording import AudioRecorder, ScreenRecorder, grab_screen_gdi, save_image
from .merge import MergeQueue, find_sessions
from . import storage

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
MODEL = ROOT / "assets" / "face_detection_yunet_2023mar.onnx"
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SFACE_MODEL = ROOT / "assets" / "face_recognition_sface_2021dec.onnx"

ENROLL_TARGET = 12  # owner embeddings to collect before guard mode is usable

# ---- colour themes ------------------------------------------------------------
# Every colour in the UI comes from one of these palettes; ``$name`` tokens in
# STYLE are replaced by :func:`style_sheet`. The blackout overlay stays pure
# black in every theme.
THEMES = {
    "light": {
        "label": "浅色 · 清爽蓝",
        "bg": "#f4f6f9", "sidebar": "#ffffff", "sidebar_border": "#e6e9ef",
        "card": "#ffffff", "card_border": "#e3e7ee", "row_line": "#eef0f4",
        "text": "#1d2433", "strong": "#0f1623", "muted": "#566176", "small": "#8790a1",
        "accent": "#2563eb", "accent_hover": "#1d4fd8", "on_accent": "#ffffff",
        "accent_fg": "#2563eb", "accent_soft": "#e9f0ff", "accent_soft_border": "#c5d6fd",
        "button": "#ffffff", "button_border": "#d8dde6", "button_hover": "#f3f5f9", "button_pressed": "#e8ecf2",
        "disabled_text": "#a6aebb", "disabled_bg": "#f3f4f6", "disabled_border": "#e6e8ec",
        "input": "#ffffff", "input_border": "#d4dae3", "input_hover": "#b6c0ce",
        "danger": "#c62828", "danger_bg": "#fff5f5", "danger_border": "#f1c2c2",
        "rec": "#b42318", "rec_bg": "#fdecec", "rec_border": "#e57373",
        "scroll": "#c9cfd8", "scroll_hover": "#aab3bf", "menu": "#ffffff", "menu_sel": "#eef3ff",
        "tooltip": "#1d2433", "tooltip_text": "#ffffff", "switch_off": "#cdd4de", "knob": "#ffffff",
        "path": "#334155", "path_bg": "#f6f7f9", "status": "#2563eb",
        "camera": "#11151c", "camera_border": "#dde2e9", "camera_text": "#8790a1",
        "nav": "#566176", "nav_hover": "#f1f4f8", "arrow": "#7b8494",
    },
    "graphite": {
        "label": "深色 · 石墨",
        "bg": "#141416", "sidebar": "#19191c", "sidebar_border": "#26262a",
        "card": "#1d1d21", "card_border": "#2b2b31", "row_line": "#27272c",
        "text": "#e4e4e8", "strong": "#fafafa", "muted": "#a1a1aa", "small": "#7d7d87",
        "accent": "#7b88ff", "accent_hover": "#929dff", "on_accent": "#ffffff",
        "accent_fg": "#9ba5ff", "accent_soft": "#252842", "accent_soft_border": "#3c4274",
        "button": "#26262b", "button_border": "#36363d", "button_hover": "#2f2f35", "button_pressed": "#222226",
        "disabled_text": "#5d5d66", "disabled_bg": "#1e1e22", "disabled_border": "#28282d",
        "input": "#17171a", "input_border": "#36363d", "input_hover": "#4b4b55",
        "danger": "#ff8f8f", "danger_bg": "#2a1a1c", "danger_border": "#5b2d32",
        "rec": "#ffb0b0", "rec_bg": "#3a1d21", "rec_border": "#c0505c",
        "scroll": "#3a3a42", "scroll_hover": "#4d4d57", "menu": "#212125", "menu_sel": "#2d304d",
        "tooltip": "#2a2a30", "tooltip_text": "#ffffff", "switch_off": "#3b3b43", "knob": "#ffffff",
        "path": "#d4d4d8", "path_bg": "#17171a", "status": "#9ba5ff",
        "camera": "#0e0e10", "camera_border": "#2b2b31", "camera_text": "#7d7d87",
        "nav": "#a1a1aa", "nav_hover": "#212125", "arrow": "#9a9aa4",
    },
    "fluent": {
        "label": "深色 · Windows",
        "bg": "#202020", "sidebar": "#1b1b1b", "sidebar_border": "#2c2c2c",
        "card": "#2b2b2b", "card_border": "#363636", "row_line": "#333333",
        "text": "#f0f0f0", "strong": "#ffffff", "muted": "#c2c2c2", "small": "#999999",
        "accent": "#4cc2ff", "accent_hover": "#70d0ff", "on_accent": "#002a40",
        "accent_fg": "#60cdff", "accent_soft": "#2d3a43", "accent_soft_border": "#3e5767",
        "button": "#373737", "button_border": "#454545", "button_hover": "#3f3f3f", "button_pressed": "#313131",
        "disabled_text": "#6d6d6d", "disabled_bg": "#2a2a2a", "disabled_border": "#333333",
        "input": "#1f1f1f", "input_border": "#474747", "input_hover": "#5c5c5c",
        "danger": "#ff99a4", "danger_bg": "#3a2426", "danger_border": "#6b3a3f",
        "rec": "#ffb4ab", "rec_bg": "#442726", "rec_border": "#d1605f",
        "scroll": "#4a4a4a", "scroll_hover": "#5e5e5e", "menu": "#2c2c2c", "menu_sel": "#3a3a3a",
        "tooltip": "#2c2c2c", "tooltip_text": "#ffffff", "switch_off": "#4a4a4a", "knob": "#ffffff",
        "path": "#e0e0e0", "path_bg": "#1f1f1f", "status": "#60cdff",
        "camera": "#141414", "camera_border": "#363636", "camera_text": "#999999",
        "nav": "#c2c2c2", "nav_hover": "#2a2a2a", "arrow": "#b0b0b0",
    },
}
DEFAULT_THEME = "light"
_theme_name = DEFAULT_THEME


def theme() -> dict:
    return THEMES[_theme_name]


def current_theme() -> str:
    return _theme_name


def set_theme(name: str) -> str:
    """Select a palette (unknown names fall back to the default)."""
    global _theme_name
    _theme_name = name if name in THEMES else DEFAULT_THEME
    return _theme_name


STYLE = """
QWidget { color: $text; font-family: 'Microsoft YaHei UI', 'Segoe UI'; font-size: 13px; }
QMainWindow, QWidget#root, QWidget#page { background: $bg; }
QScrollArea { background: $bg; border: 0; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 2px; }
QScrollBar::handle { background: $scroll; border-radius: 4px; min-width: 24px; min-height: 24px; }
QScrollBar::handle:hover { background: $scroll_hover; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QFrame#sidebar { background: $sidebar; border-right: 1px solid $sidebar_border; }
QFrame#card { background: $card; border: 1px solid $card_border; border-radius: 14px; }
QFrame#row { border: 0; border-top: 1px solid $row_line; background: transparent; }
QFrame#rowfirst { border: 0; background: transparent; }
QFrame#divider { background: $row_line; border: 0; max-height: 1px; min-height: 1px; }
QLabel { background: transparent; }
QLabel#muted { color: $muted; }
QLabel#small { color: $small; font-size: 12px; }
QLabel#eyebrow { color: $accent_fg; font-size: 11px; font-weight: 700; letter-spacing: 1px; }
QLabel#brand { color: $strong; font-size: 23px; font-weight: 700; }
QLabel#heading { color: $strong; font-size: 24px; font-weight: 700; }
QLabel#section { font-size: 15px; font-weight: 700; color: $strong; }
QLabel#rowtitle { font-size: 13px; color: $text; }
QLabel#number { color: $strong; font-size: 36px; font-weight: 700; }
QLabel#status { color: $status; font-size: 20px; font-weight: 700; }
QLabel#rec { color: $rec; font-size: 13px; font-weight: 600; }
QLabel#error { color: $danger; font-size: 12px; }
QLabel#path { color: $path; background: $path_bg; border: 1px solid $card_border; border-radius: 8px; padding: 8px 10px; }
QLabel#link { color: $accent_fg; }
QPushButton, QToolButton { background: $button; border: 1px solid $button_border; border-radius: 8px; padding: 9px 16px; font-weight: 600; color: $text; }
QPushButton:hover, QToolButton:hover { background: $button_hover; }
QPushButton:pressed, QToolButton:pressed { background: $button_pressed; }
QPushButton:disabled, QToolButton:disabled { color: $disabled_text; background: $disabled_bg; border-color: $disabled_border; }
QToolButton::menu-indicator { image: none; width: 0; }
QPushButton#primary { background: $accent; color: $on_accent; border: 0; font-size: 14px; }
QPushButton#primary:hover { background: $accent_hover; }
QPushButton#primary:disabled { background: $disabled_bg; color: $disabled_text; }
QPushButton#action { padding: 10px 8px; }
QPushButton#action:checked { background: $rec_bg; border: 1px solid $rec_border; color: $rec; }
QPushButton#chip { padding: 5px 12px; border-radius: 13px; font-size: 12px; background: $accent_soft; border: 1px solid $accent_soft_border; color: $accent_fg; }
QPushButton#link { background: transparent; border: 0; color: $accent_fg; padding: 4px 6px; font-weight: 600; }
QPushButton#link:hover { text-decoration: underline; }
QPushButton#link:disabled { color: $disabled_text; }
QPushButton#danger { background: $danger_bg; border: 1px solid $danger_border; color: $danger; }
QPushButton#step { padding: 0; font-size: 16px; font-weight: 600; border-radius: 8px; min-width: 32px; max-width: 32px; min-height: 34px; max-height: 34px; }
QPushButton#nav { border: 0; text-align: left; background: transparent; color: $nav; padding: 12px 14px; border-radius: 8px; }
QPushButton#nav:hover { background: $nav_hover; color: $text; }
QPushButton#nav:checked { background: $accent_soft; color: $accent_fg; }
QPushButton#quiet { background: transparent; border: 0; color: $muted; }
QPushButton#quiet:hover { color: $text; }
QComboBox, QDoubleSpinBox { background: $input; border: 1px solid $input_border; border-radius: 8px; padding: 7px 10px; min-height: 20px; color: $text; }
QComboBox:hover, QDoubleSpinBox:hover { border-color: $input_hover; }
QComboBox:focus, QDoubleSpinBox:focus { border-color: $accent; }
QComboBox:disabled, QDoubleSpinBox:disabled { color: $disabled_text; background: $disabled_bg; }
QComboBox { padding-right: 28px; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right; width: 26px; border: 0; background: transparent; }
QComboBox QAbstractItemView { background: $menu; border: 1px solid $button_border; selection-background-color: $menu_sel; selection-color: $text; outline: 0; padding: 4px; }
QMenu { background: $menu; border: 1px solid $button_border; border-radius: 8px; padding: 6px; }
QMenu::item { padding: 8px 22px; border-radius: 6px; color: $text; }
QMenu::item:selected { background: $menu_sel; }
QToolTip { background: $tooltip; color: $tooltip_text; border: 1px solid $button_border; padding: 8px; }
"""


def _arrow_png(color: str) -> str:
    """Draw the combo-box arrow once into the temp folder; '' if impossible."""
    import tempfile

    import cv2

    try:
        path = Path(tempfile.gettempdir()) / "PrivacyGuard-ui" / f"arrow-{color.lstrip('#')}.png"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            red, green, blue = (int(color[i:i + 2], 16) for i in (1, 3, 5))
            image = np.zeros((24, 40, 4), np.uint8)  # drawn at 2x, shown at 10x6
            points = np.array([[6, 6], [34, 6], [20, 19]], np.int32)
            cv2.fillPoly(image, [points], (blue, green, red, 255), cv2.LINE_AA)
            ok, data = cv2.imencode(".png", image)
            if not ok:
                return ""
            path.write_bytes(data.tobytes())
        return path.as_posix()
    except Exception:
        return ""


def style_sheet() -> str:
    """STYLE with the current theme's colours filled in."""
    palette = theme()
    sheet = STYLE
    # Longest names first so "$accent_hover" is not eaten by "$accent".
    for key in sorted(palette, key=len, reverse=True):
        sheet = sheet.replace("$" + key, palette[key])
    arrow = _arrow_png(palette["arrow"])
    if arrow:
        sheet += f"QComboBox::down-arrow {{ image: url({arrow}); width: 10px; height: 6px; margin-right: 10px; }}\n"
    return sheet


def label(text: str, name: str = "", wrap: bool = False) -> QLabel:
    item = QLabel(text)
    if name:
        item.setObjectName(name)
    item.setWordWrap(wrap)
    return item


def card() -> QFrame:
    frame = QFrame()
    frame.setObjectName("card")
    return frame


class Switch(QAbstractButton):
    """A compact on/off slider; checkable, emits ``clicked`` like a button."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFixedSize(44, 24)

    def sizeHint(self):
        return QSize(44, 24)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        on, enabled = self.isChecked(), self.isEnabled()
        palette = theme()
        track = QColor(palette["accent"] if on else palette["switch_off"])
        if not enabled:
            track.setAlpha(110)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(track)
        painter.drawRoundedRect(self.rect(), 12, 12)
        if self.hasFocus():
            painter.setPen(QPen(QColor(palette["accent_hover"]), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 12, 12)
            painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(palette["knob"] if enabled else palette["disabled_text"]))
        painter.drawEllipse(self.width() - 21 if on else 3, 3, 18, 18)
        painter.end()


def divider() -> QFrame:
    line = QFrame()
    line.setObjectName("divider")
    return line


def make_icon() -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(theme()["accent"]))
    p.setPen(Qt.PenStyle.NoPen)
    from PySide6.QtGui import QPainterPath
    path = QPainterPath()
    path.moveTo(32, 5)
    path.lineTo(54, 14)
    path.lineTo(51, 36)
    path.cubicTo(49, 48, 38, 56, 32, 60)
    path.cubicTo(26, 56, 15, 48, 13, 36)
    path.lineTo(10, 14)
    path.closeSubpath()
    p.drawPath(path)
    p.setPen(QPen(QColor(theme()["on_accent"]), 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.drawLine(22, 31, 29, 38)
    p.drawLine(29, 38, 42, 24)
    p.end()
    return QIcon(pix)


class CameraView(QLabel):
    def __init__(self):
        super().__init__()
        self.source = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(420, 300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.apply_theme()
        self.set_idle()

    def apply_theme(self):
        palette = theme()
        self.setStyleSheet(
            f"background: {palette['camera']}; border: 1px solid {palette['camera_border']}; "
            f"border-radius: 12px; color: {palette['camera_text']};")

    def set_idle(self, message="摄像头尚未开启\n\n点击「开始监测」启用本地检测"):
        self.source = None
        self.clear()
        self.setText(message)

    def set_image(self, image):
        self.source = QPixmap.fromImage(image)
        self.refresh()

    def refresh(self):
        if self.source is not None:
            self.setPixmap(self.source.scaled(self.size() - QSize(8, 8), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()


class BlackoutOverlay(QWidget):
    """A full-screen opaque blackout showing only the four characters 注意隐私.

    It reveals nothing about the scene (no count, no identity). Esc disarms
    until the user re-arms; any other key dismisses and leaves re-arming to the
    owner's policy. Keyboard input is grabbed so a key always reaches it.
    """

    def __init__(self, owner, geometry):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.owner = owner
        self.setObjectName("overlay")
        self.setGeometry(geometry)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.BlankCursor)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.addStretch()
        title = QLabel("注意隐私")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        size = max(72, min(geometry.width(), geometry.height()) // 6)
        font = QFont("Microsoft YaHei UI")
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, size * 0.14)
        title.setFont(font)
        # font-size must come from the stylesheet: the global QWidget rule would
        # otherwise override a size set via setFont().
        title.setStyleSheet(
            f"color: #f2f5f7; background: transparent;"
            f" font-size: {size}px; font-weight: 700;"
        )
        outer.addWidget(title)
        outer.addStretch()
        hint = QLabel("Esc 撤防（需手动重新布防） · 其他任意键暂离")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("color: #39434d; font-size: 13px; background: transparent;")
        outer.addWidget(hint)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))

    def present(self):
        self.show()
        self.raise_()
        self.activateWindow()
        try:
            self.grabKeyboard()
        except Exception:
            pass

    def release(self):
        try:
            self.releaseKeyboard()
        except Exception:
            pass

    def keyPressEvent(self, event):
        self.owner.handle_blackout_key(event.key())

    def closeEvent(self, event):
        event.ignore()
        self.owner.handle_blackout_key(Qt.Key.Key_Space)


class MergeBridge(QObject):
    """Carry merge results from the merge thread to the GUI thread."""

    done = Signal(object, bool)  # MergeResult, manual


class RecordingController:
    """Start and stop a single silent recording session (camera, screen, audio).

    A session writes into one timestamped folder under the recordings folder so
    the camera clip, screen clip and microphone track from the same incident sit
    together. ``ensure`` makes the live session match what the policies want,
    restarting only when the shape of the video request (reason, camera, screen)
    changes; audio is added to or removed from the running session in place.
    """

    def __init__(self, window):
        self.window = window
        self.active = False
        self.reason = None
        self.dir = None
        self.screen = None
        self.audio = None
        self.has_camera = False
        self.started_at = 0.0

    def elapsed(self, now=None):
        if not self.active:
            return 0.0
        return (now if now is not None else time.monotonic()) - self.started_at

    def split(self, reason, camera, screen, audio=False):
        """Close the current session and open a fresh one (auto-segmentation)."""
        self.stop()
        self.start(reason, camera, screen)
        self._sync_audio(audio)

    def _has_screen(self):
        return self.screen is not None

    def ensure(self, want, reason, camera, screen, audio=False):
        if not want:
            if self.active:
                self.stop()
            return
        if not (
            self.active
            and self.reason == reason
            and self.has_camera == bool(camera and self.window.worker is not None)
            and self._has_screen() == bool(screen)
        ):
            if self.active:
                self.stop()
            self.start(reason, camera, screen)
        self._sync_audio(audio)

    def _sync_audio(self, want):
        if want and self.audio is None and self.dir is not None:
            self.audio = AudioRecorder(storage._unique(self.dir / "audio.wav"))
            self.audio.start()
        elif not want and self.audio is not None:
            self.audio.stop()
            self.audio = None

    def start(self, reason, camera, screen):
        base = self.window.recordings_base()
        storage.ensure_dirs(base)
        self.dir = storage.new_session_dir(reason, base)
        self.reason = reason
        self.has_camera = bool(camera and self.window.worker is not None)
        if self.has_camera:
            self.window.worker.set_camera_recording(True, self.dir)
        if screen:
            self.screen = ScreenRecorder(
                self.dir / "screen.mp4", grab_fn=self.window.screen_grab_fn
            )
            self.screen.start()
        self.started_at = time.monotonic()
        self.active = True

    def stop(self):
        finished_dir = self.dir if self.active else None
        if self.window.worker is not None:
            self.window.worker.set_camera_recording(False)
        if self.screen is not None:
            self.screen.stop()
            self.screen = None
        if self.audio is not None:
            self.audio.stop()
            self.audio = None
        self.active = False
        self.reason = None
        self.dir = None
        self.has_camera = False
        if finished_dir is not None:
            self.window.on_session_finished(finished_dir)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.settings = storage.load_settings()
        set_theme(self.settings.get("theme", DEFAULT_THEME))
        self.worker = None
        self.active = False
        self.closing = False
        self.error_message = ""
        self.overlays = []
        self.overlay_is_test = False
        self.latest_count = 0
        self.alert_count = 0
        self.policy = AlertPolicy()

        # Arming, recording and guard state.
        self.arm = ArmState()
        self.rec = RecordingController(self)
        self.screen_grab_fn = None  # None -> ScreenRecorder uses the Windows GDI
        self.record_2p_off = float(self.settings.get("record_2p_off", 3.0))
        self.guard_off = float(self.settings.get("guard_off", 5.0))
        self.max_segment_min = float(self.settings.get("max_segment_min", 0.0))
        self.manual_stop_min = float(self.settings.get("manual_stop_min", 0.0))
        self.record_2p_trigger = HoldTrigger(on_seconds=0.6, off_seconds=self.record_2p_off)
        self.guard_trigger = HoldTrigger(on_seconds=2.0, off_seconds=self.guard_off)
        # Owner recognized alone for 1.5 s while a blackout is up -> close it.
        self.owner_clear_trigger = HoldTrigger(on_seconds=1.5, off_seconds=0.0)
        self.auto_close_owner = bool(self.settings.get("auto_close_owner", True))
        self.guard_snapshot = bool(self.settings.get("guard_snapshot", True))
        self.auto_merge = bool(self.settings.get("auto_merge", True))
        self.merge_bridge = MergeBridge()
        self.merge_bridge.done.connect(self.on_merge_done)
        self.merge_queue = MergeQueue(on_done=self.merge_bridge.done.emit)
        self.merge_count = 0
        self.merge_note = ""
        self._manual_results = []
        self._auto_closed = False
        self.owner_features = storage.load_owner()
        self.owner_present = None
        self.manual_recording = False
        self.enrolling = False
        self.enroll_samples = []

        self.auto_record_2p = bool(self.settings.get("auto_record_2p", True))
        self.record_screen_on_2p = bool(self.settings.get("record_screen_on_2p", False))
        self.guard_enabled = bool(self.settings.get("guard_enabled", False)) and bool(self.owner_features)
        self.rearm_seconds = float(self.settings.get("rearm_seconds", 60.0))
        self.record_audio = bool(self.settings.get("record_audio", False))
        self.snapshot_2p = bool(self.settings.get("snapshot_2p", True))
        self.snapshot_screen = bool(self.settings.get("snapshot_screen", True))
        self.snapshot_count = 0
        self.last_snapshot = ""
        self.paths_revealed = False  # file paths are hidden until unlocked
        self._io_threads = []
        # A hand-edited or stale profile must never merge the two folders.
        for key in ("snapshots_dir", "recordings_dir"):
            if storage.validate_dirs(self.recordings_base(), self.snapshots_base()):
                self.settings[key] = ""

        self.setWindowTitle("隐私卫士 · Privacy Guard")
        self.setWindowIcon(make_icon())
        self.resize(1180, 840)
        self.setMinimumSize(860, 560)
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        shell = QHBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(196)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(20, 30, 20, 24)
        brand = label("隐私卫士", "brand")
        side.addWidget(brand)
        side.addWidget(label("PRIVACY GUARD", "eyebrow"))
        side.addSpacing(37)
        self.nav_monitor = QPushButton("实时监测")
        self.nav_media = QPushButton("录像与设置")
        self.nav_help = QPushButton("使用说明")
        self.nav_buttons = [self.nav_monitor, self.nav_media, self.nav_help]
        for button in self.nav_buttons:
            button.setObjectName("nav")
            button.setCheckable(True)
            side.addWidget(button)
        self.nav_monitor.setChecked(True)
        side.addStretch()
        side.addWidget(label("●  离线检测", "eyebrow"))
        side.addSpacing(8)
        side.addWidget(label("画面仅在本机处理\n录像只存本机，不上传", "small", True))
        if storage.PORTABLE:
            side.addSpacing(8)
            side.addWidget(label("●  便携模式", "eyebrow"))
            side.addWidget(label("数据保存在程序目录的\ndata 文件夹", "small", True))
        side.addSpacing(20)
        side.addWidget(label("v2.7 · YuNet + SFace", "small"))
        shell.addWidget(sidebar)
        self.pages = QStackedWidget()
        shell.addWidget(self.pages, 1)
        for page in (self.build_monitor(), self.build_media(), self.build_help()):
            page.setObjectName("page")
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidget(page)
            self.pages.addWidget(scroll)
        for index, button in enumerate(self.nav_buttons):
            button.clicked.connect(lambda _=False, i=index: self.navigate(i))
        self.build_tray()
        app = QApplication.instance()
        app.screenAdded.connect(self.on_screen_added)
        app.screenRemoved.connect(self.on_screen_removed)

        self.arm_timer = QTimer(self)
        self.arm_timer.setInterval(500)
        self.arm_timer.timeout.connect(self.arm_tick)
        self.arm_timer.start()
        self.enroll_timer = QTimer(self)
        self.enroll_timer.setSingleShot(True)
        self.enroll_timer.timeout.connect(lambda: self.finish_enroll())
        self.refresh_security_ui()

    def navigate(self, index):
        self.pages.setCurrentIndex(index)
        for position, button in enumerate(self.nav_buttons):
            button.setChecked(position == index)

    def build_monitor(self):
        page = QWidget()
        content = QVBoxLayout(page)
        content.setContentsMargins(30, 27, 30, 22)
        content.setSpacing(19)
        header = QHBoxLayout()
        headings = QVBoxLayout()
        headings.addWidget(label("让屏幕上的隐私，多一份守护", "heading"))
        headings.addSpacing(5)
        headings.addWidget(label("多人时全屏「注意隐私」，并可无感录像、录音与抓拍取证。", "muted"))
        header.addLayout(headings)
        header.addStretch()
        self.tray_button = QPushButton("收起到托盘")
        self.tray_button.setObjectName("quiet")
        self.tray_button.clicked.connect(self.hide_to_tray)
        header.addWidget(self.tray_button)
        content.addLayout(header)

        metrics = QHBoxLayout()
        metrics.setSpacing(13)
        status_card = card()
        status_layout = QVBoxLayout(status_card)
        status_layout.setContentsMargins(20, 16, 20, 16)
        status_layout.addWidget(label("监测状态", "muted"))
        self.status_label = label("待开启", "status")
        status_layout.addWidget(self.status_label)
        self.status_hint = label("准备好后，开启摄像头", "small", True)
        status_layout.addWidget(self.status_hint)
        self.rec_label = label("", "rec")
        status_layout.addWidget(self.rec_label)
        metrics.addWidget(status_card, 2)
        for heading, value, note, attr in [
            ("当前人脸", "—", "两张及以上触发", "count_label"),
            ("本次提醒", "0", "全屏黑屏提示次数", "alerts_label"),
        ]:
            item = card()
            layout = QVBoxLayout(item)
            layout.setContentsMargins(20, 12, 20, 12)
            layout.addWidget(label(heading, "muted"))
            number = label(value, "number")
            setattr(self, attr, number)
            layout.addWidget(number)
            layout.addWidget(label(note, "small"))
            metrics.addWidget(item, 1)
        content.addLayout(metrics)

        middle = QHBoxLayout()
        middle.setSpacing(17)
        preview_card = card()
        preview_layout = QVBoxLayout(preview_card)
        preview_layout.setContentsMargins(16, 15, 16, 13)
        row = QHBoxLayout()
        row.addWidget(label("摄像头预览"))
        row.addStretch()
        row.addWidget(label("LOCAL ONLY", "eyebrow"))
        preview_layout.addLayout(row)
        preview_layout.addSpacing(5)
        self.camera_view = CameraView()
        preview_layout.addWidget(self.camera_view, 1)
        preview_layout.addWidget(label("绿框为本人、红框为陌生人（开启卫兵模式后）。预览本身不保存。", "small", True))
        middle.addWidget(preview_card, 3)
        middle.addWidget(self.build_controls())
        content.addLayout(middle, 1)

        foot = card()
        foot_layout = QHBoxLayout(foot)
        foot_layout.setContentsMargins(17, 13, 17, 13)
        foot_layout.addWidget(label("i", "eyebrow"))
        foot_layout.addSpacing(7)
        foot_layout.addWidget(label("黑屏时按 Esc 撤防（需手动重新布防），按其他任意键暂离、到时自动布防。录像为无感模式，文件带时间戳，仅存本机。", "muted", True), 1)
        content.addWidget(foot)
        return page

    def build_controls(self):
        controls = card()
        controls.setFixedWidth(300)
        box = QVBoxLayout(controls)
        box.setContentsMargins(20, 18, 20, 16)
        box.setSpacing(10)

        box.addWidget(label("监测", "section"))
        self.camera_combo = QComboBox()
        for i in range(5):
            self.camera_combo.addItem(f"摄像头 {i}" + ("（默认）" if i == 0 else ""), i)
        self.camera_combo.setCurrentIndex(int(self.settings.get("camera_index", 0)) % 5)
        box.addWidget(self.camera_combo)
        self.start_button = QPushButton("开始监测")
        self.start_button.setObjectName("primary")
        self.start_button.setMinimumHeight(46)
        self.start_button.clicked.connect(self.toggle_monitoring)
        box.addWidget(self.start_button)

        # Arm state and its one action share a row; the button only shows
        # when there is something to do (disarmed or away).
        box.addSpacing(4)
        box.addWidget(divider())
        arm_row = QHBoxLayout()
        arm_text = QVBoxLayout()
        arm_text.setSpacing(2)
        arm_text.addWidget(label("布防", "rowtitle"))
        self.arm_label = label("布防中", "small", True)
        arm_text.addWidget(self.arm_label)
        arm_row.addLayout(arm_text, 1)
        self.rearm_button = QPushButton("重新布防")
        self.rearm_button.setObjectName("chip")
        self.rearm_button.clicked.connect(self.manual_arm)
        arm_row.addWidget(self.rearm_button, 0, Qt.AlignmentFlag.AlignVCenter)
        box.addLayout(arm_row)

        # Guard mode: one switch, with enrolling as a small link beside it.
        box.addWidget(divider())
        guard_row = QHBoxLayout()
        guard_text = QVBoxLayout()
        guard_text.setSpacing(2)
        guard_title = QHBoxLayout()
        guard_title.setSpacing(4)
        guard_title.addWidget(label("卫兵模式", "rowtitle"))
        self.enroll_button = QPushButton("录入面孔")
        self.enroll_button.setObjectName("link")
        self.enroll_button.setToolTip("录入本人面孔（需先开始监测，约 15 秒）")
        self.enroll_button.clicked.connect(self.start_enroll)
        guard_title.addWidget(self.enroll_button)
        guard_title.addStretch()
        guard_text.addLayout(guard_title)
        self.enroll_status = label("", "small", True)
        guard_text.addWidget(self.enroll_status)
        guard_row.addLayout(guard_text, 1)
        self.guard_toggle = Switch()
        self.guard_toggle.setToolTip("只有一个非本人独自在屏幕前时，先抓拍再录摄像头＋屏幕")
        self.guard_toggle.clicked.connect(self.on_guard_toggled)
        guard_row.addWidget(self.guard_toggle, 0, Qt.AlignmentFlag.AlignVCenter)
        box.addLayout(guard_row)

        box.addWidget(divider())
        box.addWidget(label("快捷操作", "rowtitle"))
        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.manual_rec_toggle = QPushButton("手动录像")
        self.manual_rec_toggle.setObjectName("action")
        self.manual_rec_toggle.setCheckable(True)
        self.manual_rec_toggle.setToolTip("摄像头＋屏幕，再点一次停止")
        self.manual_rec_toggle.toggled.connect(self._refresh_manual_rec_text)
        self.manual_rec_toggle.clicked.connect(self.on_manual_rec_toggled)
        actions.addWidget(self.manual_rec_toggle, 1)
        self.snap_button = QPushButton("立即抓拍")
        self.snap_button.setObjectName("action")
        self.snap_button.setToolTip("摄像头照片（监测中）＋屏幕截图")
        self.snap_button.clicked.connect(self.manual_snapshot)
        actions.addWidget(self.snap_button, 1)
        box.addLayout(actions)
        self.test_button = QPushButton("预览黑屏效果")
        self.test_button.setObjectName("link")
        self.test_button.setToolTip("显示一次全屏黑屏提示，按任意键关闭")
        self.test_button.clicked.connect(lambda: self.show_alert(2, is_test=True))
        box.addWidget(self.test_button, 0, Qt.AlignmentFlag.AlignLeft)
        box.addStretch()
        return controls

    def _refresh_manual_rec_text(self, checked):
        self.manual_rec_toggle.setText("停止录像" if checked else "手动录像")

    def _spin(self, value, low, high, step, decimals, handler, suffix=""):
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.setValue(value)
        if suffix:
            spin.setSuffix(suffix)
        spin.valueChanged.connect(handler)
        return spin

    def _stepper(self, spin):
        """Wrap a spin box with large − / + buttons (replaces tiny arrows)."""
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        spin.setFixedWidth(104)
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        for text, step in (("−", spin.stepDown), ("+", spin.stepUp)):
            button = QPushButton(text)
            button.setObjectName("step")
            button.setAutoRepeat(True)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            button.clicked.connect(step)
            if text == "−":
                row.addWidget(button)
                row.addWidget(spin)
            else:
                row.addWidget(button)
        spin.holder = holder
        return holder

    def _combo(self, items, handler, width=200):
        combo = QComboBox()
        for text, value in items:
            combo.addItem(text, value)
        combo.setFixedWidth(width)
        combo.activated.connect(handler)  # user choice only, not programmatic
        return combo

    def _section(self, parent_layout, title, subtitle="", action=None):
        """A settings card with a header; returns the layout rows go into."""
        frame = card()
        outer = QVBoxLayout(frame)
        outer.setContentsMargins(22, 18, 22, 10)
        outer.setSpacing(0)
        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(3)
        titles.addWidget(label(title, "section"))
        if subtitle:
            titles.addWidget(label(subtitle, "small", True))
        head.addLayout(titles, 1)
        if action is not None:
            head.addWidget(action, 0, Qt.AlignmentFlag.AlignTop)
        outer.addLayout(head)
        outer.addSpacing(8)
        rows = QVBoxLayout()
        rows.setSpacing(0)
        outer.addLayout(rows)
        parent_layout.addWidget(frame)
        rows._count = 0
        return rows

    def _row(self, rows, title, hint="", control=None, hint_label=None):
        """Title + one-line hint on the left, the control on the right."""
        row = QFrame()
        row.setObjectName("row" if rows._count else "rowfirst")
        rows._count += 1
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 12, 0, 12)
        line.setSpacing(18)
        texts = QVBoxLayout()
        texts.setSpacing(3)
        texts.addWidget(label(title, "rowtitle"))
        if hint_label is not None:
            texts.addWidget(hint_label)
        elif hint:
            texts.addWidget(label(hint, "small", True))
        line.addLayout(texts, 1)
        if control is not None:
            line.addWidget(control, 0, Qt.AlignmentFlag.AlignVCenter)
        rows.addWidget(row)
        return row

    def build_media(self):
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(30, 27, 30, 26)
        box.setSpacing(16)
        box.addWidget(label("录像与设置", "heading"))
        box.addWidget(label("所有可调参数都在这里；录像和抓拍分开存放，全部只保存在本机。", "muted"))
        box.addSpacing(2)

        # --- detection & blackout ---
        rows = self._section(box, "检测与黑屏", "置信度与提示时长在下次「开始监测」时生效，其余即时生效。")
        self.duration_combo = self._combo(
            [("0.8 秒 · 灵敏", 0.8), ("1.5 秒 · 标准", 1.5), ("2.5 秒 · 稳定", 2.5)],
            lambda *_: self.save_current_settings())
        target = float(self.settings.get("confirm_seconds", 0.8))
        for index in range(self.duration_combo.count()):
            if abs(self.duration_combo.itemData(index) - target) < 1e-6:
                self.duration_combo.setCurrentIndex(index)
        self._row(rows, "多人持续多久后提示", "两张及以上人脸持续这么久才黑屏", self.duration_combo)
        self.confidence = self._spin(
            float(self.settings.get("confidence", 0.80)), 0.60, 0.95, 0.05, 2, self.on_confidence_changed)
        self.confidence.setToolTip("数值越高，误报越少，也可能漏检。默认 0.80。")
        self._row(rows, "检测置信度", "越高越不易误报，也更可能漏检；默认 0.80",
                  self._stepper(self.confidence))
        self.rearm_spin = self._spin(self.rearm_seconds, 5.0, 1800.0, 10.0, 0, self.on_rearm_changed, " 秒")
        self._row(rows, "暂离后自动布防", "黑屏时按 Esc 以外的键暂离，过这么久自动恢复",
                  self._stepper(self.rearm_spin))
        self.autoclose_toggle = Switch()
        self.autoclose_toggle.clicked.connect(self.on_autoclose_toggled)
        self._row(rows, "人走后只剩本人时自动关闭黑屏",
                  "需已录入本人面孔；只剩本人约 1.5 秒后关闭，只剩陌生人或无人时保持",
                  self.autoclose_toggle)

        # --- recording ---
        rows = self._section(box, "无感录像", "卫兵模式与手动录像始终录摄像头＋屏幕；录像期间桌面不显示任何提示。")
        self.rec2p_combo = self._combo(
            [("关闭", "off"), ("仅摄像头", "camera"), ("摄像头＋屏幕", "camera_screen")],
            self.on_rec2p_mode_changed)
        self._row(rows, "检测到两人时自动录像", "人数达到两人约 0.6 秒后开始", self.rec2p_combo)
        self.audio_toggle = Switch()
        self.audio_toggle.clicked.connect(self.on_audio_toggled)
        self._row(rows, "录像时同时录音", "麦克风，保存为同一文件夹的 audio.wav；首次需在 Windows 设置中允许",
                  self.audio_toggle)
        self.rec2p_off_spin = self._spin(self.record_2p_off, 0.5, 60.0, 0.5, 1, self.on_rec2p_off_changed, " 秒")
        self._row(rows, "两人录像停止延迟", "人数少于两人持续这么久后停止",
                  self._stepper(self.rec2p_off_spin))
        self.guard_off_spin = self._spin(self.guard_off, 0.5, 120.0, 0.5, 1, self.on_guard_off_changed, " 秒")
        self._row(rows, "卫兵录像停止延迟", "独自陌生人消失持续这么久后停止",
                  self._stepper(self.guard_off_spin))
        self.max_seg_spin = self._spin(self.max_segment_min, 0.0, 240.0, 5.0, 0, self.on_max_segment_changed, " 分钟")
        self.max_seg_spin.setSpecialValueText("不限")
        self._row(rows, "单段最长录像", "超过后自动另起一个文件，避免单个文件过大",
                  self._stepper(self.max_seg_spin))
        self.manual_stop_spin = self._spin(self.manual_stop_min, 0.0, 240.0, 5.0, 0, self.on_manual_stop_changed, " 分钟")
        self.manual_stop_spin.setSpecialValueText("手动")
        self._row(rows, "手动录像自动停止", "「手动」为一直录到再次点击",
                  self._stepper(self.manual_stop_spin))

        # --- merging into one video ---
        rows = self._section(box, "合成一个视频",
                             "屏幕铺满、摄像头在右下角，按录制时间对齐录音；检查无误后原文件移入回收站"
                             "（U 盘、网络位置没有回收站，原文件保留）。")
        self.merge_toggle = Switch()
        self.merge_toggle.clicked.connect(self.on_merge_toggled)
        self._row(rows, "录像结束后自动合成", "在后台生成同一文件夹内的「合成.mp4」", self.merge_toggle)
        self.merge_status = label("", "small", True)
        self.merge_button = QPushButton("选择文件夹…")
        self.merge_button.setToolTip("选择一个录像文件夹，或整个录像保存位置一次补完。")
        self.merge_button.clicked.connect(self.choose_merge_folder)
        self._row(rows, "合成已有录像", control=self.merge_button, hint_label=self.merge_status)

        # --- snapshots ---
        rows = self._section(box, "抓拍", "照片不带检测框，均带时间戳；截屏在黑屏出现之前完成，撤防或暂离时照常抓拍。")
        self.snap2p_combo = self._combo(
            [("关闭", "off"), ("仅摄像头照片", "photo"), ("照片＋截屏", "photo_screen")],
            self.on_snap2p_mode_changed)
        self._row(rows, "检测到两人时自动抓拍", "每次两人事件抓拍一次", self.snap2p_combo)
        self.guardsnap_toggle = Switch()
        self.guardsnap_toggle.clicked.connect(self.on_guard_snapshot_toggled)
        self._row(rows, "卫兵触发时先抓拍再录像", "先拍摄像头照片并截屏，之后才开始录像", self.guardsnap_toggle)
        self.snap_status = label("本次尚未抓拍", "small", True)
        self._row(rows, "本次抓拍", hint_label=self.snap_status)

        # --- save locations ---
        self.reveal_button = QPushButton("显示路径")
        self.reveal_button.setObjectName("link")
        self.reveal_button.clicked.connect(self.toggle_reveal_paths)
        rows = self._section(box, "保存位置",
                             "两个文件夹必须不同；更改后新的录像与抓拍写入新位置，正在进行的录像仍写入原位置。",
                             action=self.reveal_button)
        for title, attr, choose, opener in [
            ("录像（摄像头 / 屏幕 / 录音）", "rec_path_label", self.choose_recordings_dir, self.open_recordings_folder),
            ("抓拍（照片 / 截屏）", "snap_path_label", self.choose_snapshots_dir, self.open_snapshots_folder),
        ]:
            path_label = label("", "path", True)
            path_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            setattr(self, attr, path_label)
            manage = QToolButton()
            manage.setText("管理…")
            manage.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            menu = QMenu(manage)
            menu.addAction("打开文件夹", opener)
            menu.addAction("更改位置…", choose)
            manage.setMenu(menu)
            row = self._row(rows, title, control=manage, hint_label=path_label)
            setattr(self, attr.replace("_path_label", "_manage_button"), manage)
        self.paths_status = label("", "error", True)
        rows.addWidget(self.paths_status)

        # --- security ---
        rows = self._section(box, "安全", "应用内保护，无法阻止直接访问磁盘文件的人；忘记密码需删除设置文件重置。")
        self.pw_status = label("", "small", True)
        self.pw_button = QPushButton("设置二级密码")
        self.pw_button.clicked.connect(self.set_or_change_password)
        self._row(rows, "二级密码", control=self.pw_button, hint_label=self.pw_status)
        self.clear_button = QPushButton("一键清理")
        self.clear_button.setObjectName("danger")
        self.clear_button.clicked.connect(self.clear_media_action)
        self._row(rows, "清理全部录像与截图",
                  "需二级密码＋本人人脸验证（须先开始监测）；永久删除，不可恢复", self.clear_button)

        rows = self._section(box, "外观")
        self.theme_combo = self._combo(
            [(palette["label"], name) for name, palette in THEMES.items()], self.on_theme_changed)
        self.theme_combo.setCurrentIndex(max(0, self.theme_combo.findData(current_theme())))
        self._row(rows, "配色", "即时生效；黑屏提示始终为纯黑", self.theme_combo)
        box.addStretch()
        return page

    def build_help(self):
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(34, 32, 34, 32)
        box.setSpacing(18)
        box.addWidget(label("使用说明", "heading"))
        for title, text in [
            ("01  开始监测", "选择摄像头并点击「开始监测」。确认摄像头面向使用者及身后的环境；首次使用请允许 Windows 桌面应用访问摄像头。"),
            ("02  两人触发全屏黑屏", "检测到两张或更多人脸并持续设定时长后，所有屏幕立即变为纯黑并显示「注意隐私」，不显示人数或任何画面内容。"),
            ("03  退出黑屏与布防", "已录入本人面孔时，其他人离开、画面中只剩被识别为本人的一人并持续约 1.5 秒后，黑屏自动关闭并保持布防（可在「录像与设置」关闭此功能）；只剩陌生人或无人时黑屏保持。也可手动：按 Esc 为撤防，之后需手动点击「重新布防」才会再次生效；按其他任意键为暂离，经设定时间（默认 60 秒，可调）后自动重新布防。"),
            ("04  无感录像", "在「录像与设置」把「检测到两人时自动录像」设为「仅摄像头」或「摄像头＋屏幕」，多人出现时自动录像。录像不在桌面显示任何提示，文件带时间戳并仅保存在本机。也可用「手动录像」随时开始。"),
            ("05  卫兵模式", "开始监测后点「卫兵模式」旁的「录入面孔」建立本人模板，再打开卫兵模式开关。当画面中只有一个非本人独自在屏幕前时（无人值守），先拍一张摄像头照片并截屏，再开始录制摄像头与屏幕，用于离开时取证。"),
            ("06  录音与抓拍", "在「录像与设置」页可开启录像时同时录音（audio.wav，与视频同一文件夹）；录像结束后可自动把摄像头、屏幕和录音合成一个「合成.mp4」（画中画）。两人时自动抓拍可选「仅摄像头照片」或「照片＋截屏」，截屏在黑屏出现前完成。也可点「立即抓拍」手动抓拍（总是包含截屏）。"),
            ("07  录像何时停止", "两人录像在人数少于两人持续设定秒数后停止，卫兵录像在独自陌生人消失持续设定秒数后停止，手动录像需再次点击（或设定自动停止时间）。可设「单段最长录像」在超时后自动分段，避免单个文件过大。以上均在「录像与设置」页调节。"),
            ("08  保存位置", "录像与抓拍分开存放，均可在「录像与设置」页更改，两个文件夹必须不同。默认位于用户目录下 PrivacyGuard\\recordings 与 PrivacyGuard\\snapshots。"),
            ("09  二级密码与一键清理", "在「录像与设置」页可设置二级密码。设置后：更改/查看保存路径、打开文件夹、重新录入本人、关闭卫兵模式都需要密码；路径正常状态下隐藏，点「显示路径」并验证后才显示。「一键清理」会永久删除全部录像与截图，需要密码＋人脸验证（须先开始监测、已录入本人）。此为应用内保护，不能阻止直接访问磁盘文件的人。"),
            ("10  后台与退出", "点击「收起到托盘」可继续后台运行。右键托盘图标可恢复窗口、停止监测或退出。"),
            ("隐私与边界", "使用 OpenCV Zoo 的 YuNet 检测与 SFace 识别，全部在本机离线运行。本人面孔仅保存为本地特征向量，不保存原图，不上传。录音会录下他人声音，请遵守当地关于录音的法律规定。侧脸、口罩、遮挡、暗光可能漏检或影响识别；软件提供隐私辅助，不能保证阻止窥视。"),
        ]:
            section = card()
            layout = QVBoxLayout(section)
            layout.setContentsMargins(20, 15, 20, 15)
            layout.addWidget(label(title, "eyebrow"))
            layout.addSpacing(4)
            layout.addWidget(label(text, "muted", True))
            box.addWidget(section)
        box.addStretch()
        self.source_link = QLabel()
        self.source_link.setOpenExternalLinks(True)
        self._refresh_source_link()
        box.addWidget(self.source_link)
        return page

    def _refresh_source_link(self):
        self.source_link.setText(
            f'<a style="color:{theme()["accent_fg"]}" href="https://github.com/opencv/opencv_zoo">'
            "识别项目：OpenCV Zoo / YuNet + SFace（MIT 许可证） ↗</a>")

    def on_theme_changed(self, *_):
        """Switch the colour theme live and remember it."""
        set_theme(self.theme_combo.currentData())
        self.apply_theme()
        self.save_current_settings()

    def apply_theme(self):
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(style_sheet())
        icon = make_icon()
        self.setWindowIcon(icon)
        if self.tray is not None:
            self.tray.setIcon(icon)
        self.camera_view.apply_theme()
        self._refresh_source_link()
        self.update()

    def build_tray(self):
        self.tray = None
        if not QSystemTrayIcon.isSystemTrayAvailable():
            self.tray_button.hide()
            return
        self.tray = QSystemTrayIcon(self.windowIcon(), self)
        self.tray.setToolTip("隐私卫士 · 已停止")
        menu = QMenu(self)
        menu.addAction("显示主窗口", self.restore)
        menu.addAction("停止监测", self.stop_monitoring)
        menu.addSeparator()
        menu.addAction("退出", self.close)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(lambda reason: self.restore() if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick) else None)
        self.tray.show()

    def hide_to_tray(self):
        if self.tray:
            self.hide()

    def restore(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def set_controls(self, monitoring):
        for control in (self.camera_combo, self.duration_combo, self.confidence.holder):
            control.setEnabled(not monitoring)

    # ---- settings persistence --------------------------------------------
    def save_current_settings(self):
        self.settings.update({
            "camera_index": int(self.camera_combo.currentData()),
            "confidence": float(self.confidence.value()),
            "confirm_seconds": float(self.duration_combo.currentData()),
            "auto_record_2p": bool(self.auto_record_2p),
            "record_screen_on_2p": bool(self.record_screen_on_2p),
            "guard_enabled": bool(self.guard_enabled),
            "rearm_seconds": float(self.rearm_seconds),
            "record_audio": bool(self.record_audio),
            "record_2p_off": float(self.record_2p_off),
            "guard_off": float(self.guard_off),
            "max_segment_min": float(self.max_segment_min),
            "manual_stop_min": float(self.manual_stop_min),
            "snapshot_2p": bool(self.snapshot_2p),
            "snapshot_screen": bool(self.snapshot_screen),
            "auto_close_owner": bool(self.auto_close_owner),
            "guard_snapshot": bool(self.guard_snapshot),
            "auto_merge": bool(self.auto_merge),
            "theme": current_theme(),
        })
        storage.save_settings(self.settings)

    # ---- monitoring lifecycle --------------------------------------------
    def toggle_monitoring(self):
        if self.worker is not None:
            self.stop_monitoring()
        else:
            self.start_monitoring()

    def start_monitoring(self):
        if self.worker is not None or self.closing:
            return
        if not MODEL.is_file() or hashlib.sha256(MODEL.read_bytes()).hexdigest() != MODEL_SHA256:
            self.on_error("识别模型缺失或校验失败。请重新解压完整软件包。")
            return
        self.dismiss_alert(mark_incident=False)
        self.policy = AlertPolicy(confirm_seconds=float(self.duration_combo.currentData()))
        self.record_2p_trigger.reset()
        self.guard_trigger.reset()
        self.error_message = ""
        self.active = True
        self.set_controls(True)
        self.start_button.setText("停止监测")
        self.start_button.setEnabled(True)
        self.status_label.setText("正在连接")
        self.status_hint.setText("正在打开摄像头，请稍候")
        self.camera_view.set_idle("正在连接摄像头…")
        recognizer_path = SFACE_MODEL if SFACE_MODEL.is_file() else None
        self.worker = CameraWorker(
            int(self.camera_combo.currentData()), MODEL, self.confidence.value(), recognizer_path
        )
        self.worker.set_guard(self.guard_enabled, self.owner_features, OWNER_MATCH_THRESHOLD)
        self.worker.opened.connect(self.on_opened)
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.analysis.connect(self.on_analysis)
        self.worker.owner_sample.connect(self.on_owner_sample)
        self.worker.snapshot_saved.connect(self.on_snapshot_saved)
        self.worker.failed.connect(self.on_error)
        self.worker.finished.connect(self.on_worker_finished)
        self.worker.start()
        self.save_current_settings()
        self.refresh_security_ui()

    def on_opened(self):
        if not self.active:
            return
        self.status_label.setText("监测中")
        self.status_hint.setText("画面仅在本机分析")
        if self.tray:
            self.tray.setToolTip("隐私卫士 · 正在监测")

    def on_frame(self, image, count, timestamp):
        if not self.active or time.monotonic() - timestamp > 1.0:
            return
        self.latest_count = count
        self.count_label.setText(str(count))
        self.camera_view.set_image(image)
        should_alert = self.policy.update(count, timestamp)
        if should_alert:
            if self.snapshot_2p:
                # Before the blackout opens, so the screenshot shows the real screen.
                self.take_snapshot("多人")
            if self.arm.armed:
                if self.overlays:
                    self.dismiss_alert(mark_incident=False)
                self.show_alert(count)
            else:
                # Disarmed or snoozed: acknowledge silently, no blackout shown.
                self.policy.dismiss()
        elif self.overlays and not self.overlay_is_test and self.auto_close_owner and self.owner_features:
            # The other person left and the one at the screen is the owner:
            # close the blackout once that holds steadily.
            owner_alone = count == 1 and self.owner_present is True
            if self.owner_clear_trigger.update(owner_alone, timestamp):
                self.auto_close_blackout()
        if self.auto_record_2p:
            self.record_2p_trigger.update(count >= 2, timestamp)
        self.update_recording()
        self.refresh_status_text()

    def on_analysis(self, owner_present, stranger_alone, timestamp):
        if not self.active or time.monotonic() - timestamp > 1.0:
            return
        self.owner_present = owner_present
        if self.guard_enabled:
            was_active = self.guard_trigger.active
            self.guard_trigger.update(bool(stranger_alone), timestamp)
            if self.guard_trigger.active and not was_active and self.guard_snapshot:
                # Unattended: photo + screenshot first, recording afterwards.
                self.take_snapshot("卫兵", screen=True)
            self.update_recording()
        self.refresh_status_text()

    def auto_close_blackout(self):
        """Close a live blackout because only the verified owner remains."""
        self.dismiss_alert(mark_incident=True)
        self.owner_clear_trigger.reset()
        self._auto_closed = True

    def on_owner_sample(self, feature):
        if not self.enrolling or feature is None:
            return
        self.enroll_samples.append(np.asarray(feature, dtype=np.float32).reshape(1, -1))
        self.enroll_status.setText(f"正在录入本人面孔… {len(self.enroll_samples)}/{ENROLL_TARGET}")
        if len(self.enroll_samples) >= ENROLL_TARGET:
            self.finish_enroll()

    def on_error(self, message):
        self.error_message = message
        self.active = False
        self.policy.reset()
        self.record_2p_trigger.reset()
        self.guard_trigger.reset()
        self.rec.stop()
        self.manual_recording = False
        self.dismiss_alert(mark_incident=False)
        self.count_label.setText("—")
        self.status_label.setText("监测未启动")
        self.status_hint.setText(message)
        self.status_hint.setToolTip(message)
        self.camera_view.set_idle(message)
        if self.tray:
            self.tray.setToolTip("隐私卫士 · 监测不可用")
            if not self.isVisible():
                self.restore()
        if self.worker:
            self.start_button.setEnabled(False)
            self.worker.stop()
        else:
            self.set_controls(False)
            self.start_button.setText("重新开始")
            self.start_button.setEnabled(True)
        self.refresh_security_ui()

    def stop_monitoring(self):
        self.active = False
        self.policy.reset()
        self.record_2p_trigger.reset()
        self.guard_trigger.reset()
        self.rec.stop()
        self.manual_recording = False
        self.dismiss_alert(mark_incident=False)
        if self.enrolling:
            self.finish_enroll()
        if self.worker is not None:
            if not self.error_message:
                self.status_label.setText("正在停止")
                self.status_hint.setText("正在释放摄像头，请稍候")
            self.start_button.setText("正在停止…")
            self.start_button.setEnabled(False)
            self.worker.stop()
        self.refresh_security_ui()

    def on_worker_finished(self):
        if self.worker:
            self.worker.deleteLater()
            self.worker = None
        self.active = False
        self.policy.reset()
        self.record_2p_trigger.reset()
        self.guard_trigger.reset()
        self.rec.stop()
        self.manual_recording = False
        self.dismiss_alert(mark_incident=False)
        self.set_controls(False)
        self.start_button.setText("重新开始" if self.error_message else "开始监测")
        self.start_button.setEnabled(True)
        self.count_label.setText("—")
        if not self.error_message:
            self.status_label.setText("已停止")
            self.status_hint.setText("摄像头已释放")
            self.camera_view.set_idle()
        if self.tray:
            self.tray.setToolTip("隐私卫士 · 已停止" if not self.error_message else "隐私卫士 · 监测不可用")
        self.refresh_security_ui()
        if self.closing:
            self.close()

    # ---- blackout overlay -------------------------------------------------
    def show_alert(self, count, is_test=False):
        if self.overlays:
            for overlay in self.overlays:
                overlay.raise_()
            return
        self.overlay_is_test = is_test
        if not is_test:
            self.alert_count += 1
            self.alerts_label.setText(str(self.alert_count))
            # Start fresh: identity must be re-confirmed after this blackout opens.
            self.owner_present = None
            self.owner_clear_trigger.reset()
            self._auto_closed = False
            if self.worker is not None and self.owner_features and self.auto_close_owner:
                self.worker.set_identify(True)
        for screen in QApplication.screens():
            self.add_overlay(screen)
        if self.overlays:
            self.overlays[0].present()

    def add_overlay(self, screen):
        overlay = BlackoutOverlay(self, screen.geometry())
        screen.geometryChanged.connect(overlay.setGeometry)
        self.overlays.append(overlay)
        overlay.present()

    def on_screen_added(self, screen):
        if self.overlays:
            self.add_overlay(screen)

    def on_screen_removed(self, screen):
        if self.overlays:
            is_test = self.overlay_is_test
            self.dismiss_alert(mark_incident=False)
            self.overlay_is_test = is_test
            for remaining in QApplication.screens():
                self.add_overlay(remaining)

    def handle_blackout_key(self, key):
        is_test = self.overlay_is_test
        if not is_test:
            now = time.monotonic()
            if key == Qt.Key.Key_Escape:
                self.arm.disarm()
            else:
                self.arm.snooze(now, self.rearm_seconds)
        self.dismiss_alert(mark_incident=not is_test)
        self.refresh_arm_status()

    def dismiss_alert(self, mark_incident=True):
        if mark_incident and not self.overlay_is_test:
            self.policy.dismiss()
        for overlay in self.overlays:
            overlay.release()
            overlay.hide()
            overlay.deleteLater()
        self.overlays.clear()
        self.overlay_is_test = False
        if self.worker is not None:
            self.worker.set_identify(False)

    # ---- arming -----------------------------------------------------------
    def manual_arm(self):
        self.arm.arm()
        self.refresh_arm_status()

    def arm_tick(self):
        self.arm.tick(time.monotonic())
        self.refresh_arm_status()
        self.maintain_recording()

    def on_rearm_changed(self, value):
        self.rearm_seconds = float(value)
        self.save_current_settings()

    def on_confidence_changed(self, value):
        self.save_current_settings()

    # ---- recording stop / segmentation settings ---------------------------
    def on_rec2p_off_changed(self, value):
        self.record_2p_off = float(value)
        self.record_2p_trigger.off_seconds = self.record_2p_off
        self.save_current_settings()

    def on_guard_off_changed(self, value):
        self.guard_off = float(value)
        self.guard_trigger.off_seconds = self.guard_off
        self.save_current_settings()

    def on_max_segment_changed(self, value):
        self.max_segment_min = float(value)
        self.save_current_settings()

    def on_manual_stop_changed(self, value):
        self.manual_stop_min = float(value)
        self.save_current_settings()

    def maintain_recording(self):
        """Enforce the max-length split and the manual auto-stop (timer-driven)."""
        if not self.rec.active:
            return
        now = time.monotonic()
        elapsed = self.rec.elapsed(now)
        if (
            self.manual_recording
            and self.rec.reason == "手动"
            and self.manual_stop_min > 0
            and elapsed >= self.manual_stop_min * 60
        ):
            self.manual_recording = False
            if hasattr(self, "manual_rec_toggle"):
                self.manual_rec_toggle.setChecked(False)
            self.update_recording()
            return
        if self.max_segment_min > 0 and elapsed >= self.max_segment_min * 60:
            want, reason, camera, screen = self.desired_recording()
            if want:
                self.rec.split(reason, camera, screen, audio=self.record_audio)
                self.refresh_record_status()

    # ---- recording orchestration -----------------------------------------
    def desired_recording(self):
        if self.manual_recording:
            return True, "手动", True, True
        if self.guard_enabled and self.guard_trigger.active:
            return True, "卫兵", True, True
        if self.auto_record_2p and self.record_2p_trigger.active:
            return True, "多人", True, self.record_screen_on_2p
        return False, None, False, False

    def update_recording(self):
        want, reason, camera, screen = self.desired_recording()
        self.rec.ensure(want, reason, camera, screen, audio=self.record_audio)
        self.refresh_record_status()

    def on_audio_toggled(self):
        self.record_audio = self.audio_toggle.isChecked()
        self.update_recording()
        self.save_current_settings()

    # ---- snapshots --------------------------------------------------------
    def take_snapshot(self, reason, screen=None):
        """Photograph the camera (via the worker) and optionally the screen.

        ``screen`` forces the screenshot on/off; ``None`` follows the
        two-person snapshot mode (照片＋截屏 or 仅照片). Returns whether anything was captured. The
        screen is grabbed right here, synchronously, so a blackout or a
        recording started afterwards comes strictly later; only the JPEG
        encoding and disk write run on a background thread.
        """
        camera_path, screen_path = storage.snapshot_paths(reason, self.snapshots_base())
        took = False
        if self.worker is not None and self.active:
            self.worker.request_snapshot(camera_path, "CAM")
            took = True
        if self.snapshot_screen if screen is None else screen:
            try:
                image = (self.screen_grab_fn or grab_screen_gdi)()
            except Exception:
                image = None
            if image is not None:
                self._run_io(save_image, screen_path, image, "SCREEN")
                took = True
        if took:
            self.snapshot_count += 1
            self.last_snapshot = datetime.now().strftime("%H:%M:%S")
        self.refresh_snapshot_status()
        return took

    def manual_snapshot(self):
        # An explicit snapshot always includes the screen.
        if not self.take_snapshot("手动", screen=True):
            self.snap_status.setText("未抓拍：截屏失败，请重试。")

    def on_snapshot_saved(self, path, ok):
        if not ok:
            self.snap_status.setText("摄像头照片保存失败，请检查抓拍文件夹是否可写。")

    def on_snap2p_mode_changed(self, *_):
        """关闭 / 仅照片 / 照片＋截屏 for two-person snapshots."""
        mode = self.snap2p_combo.currentData()
        self.snapshot_2p = mode != "off"
        if mode != "off":
            self.snapshot_screen = mode == "photo_screen"
        self.save_current_settings()

    def on_guard_snapshot_toggled(self):
        self.guard_snapshot = self.guardsnap_toggle.isChecked()
        self.save_current_settings()

    # ---- merging camera + screen + audio into one video ---------------------
    def on_merge_toggled(self):
        self.auto_merge = self.merge_toggle.isChecked()
        self.save_current_settings()
        self.refresh_merge_status()

    def on_session_finished(self, folder):
        """A recording session closed: merge it in the background if enabled."""
        if self.auto_merge:
            self.merge_queue.submit(Path(folder))
            self.refresh_merge_status()

    def choose_merge_folder(self):
        if not self.require_password("合成录像 · 请输入二级密码"):
            return
        folder = QFileDialog.getExistingDirectory(
            self, "选择要合成的录像文件夹（可选整个录像保存位置）", str(self.recordings_base()))
        if folder:
            self.merge_folder(Path(folder))

    def merge_folder(self, folder):
        """Queue a chosen session folder, or every unmerged session inside it."""
        folder = Path(folder)
        active = Path(self.rec.dir).resolve() if self.rec.active and self.rec.dir else None
        sessions = [p for p in find_sessions(folder) if p.resolve() != active]
        if not sessions:
            if active is not None and folder.resolve() == active:
                self._info("这个文件夹正在录像，录像结束后才能合成。")
            else:
                self._info("这里没有需要合成的录像（需要同一文件夹内至少两个文件，且尚未合成过）。")
            return 0
        if len(sessions) > 1 and not self._confirm(
                f"找到 {len(sessions)} 段尚未合成的录像，全部合成吗？\n"
                "合成成功后，各段原文件会移入回收站。"):
            return 0
        queued = sum(1 for p in sessions if self.merge_queue.submit(p, manual=True, delay=0.0))
        self.refresh_merge_status()
        return queued

    def on_merge_done(self, result, manual):
        if result.ok:
            self.merge_count += 1
            self.merge_note = ""
        elif not result.skipped:
            self.merge_note = f"{result.folder.name}：{result.message}"
        self.refresh_merge_status()
        if not manual:
            return
        self._manual_results.append(result)
        if self.merge_queue.pending:
            return
        results, self._manual_results = self._manual_results, []
        if len(results) == 1:
            self._info(results[0].message)
            return
        ok = sum(1 for r in results if r.ok)
        failed = [r for r in results if not r.ok]
        text = f"合成完成：成功 {ok} 段"
        if failed:
            text += f"，未成功 {len(failed)} 段。\n" + "\n".join(
                f"{r.folder.name}：{r.message}" for r in failed[:5])
        self._info(text)

    def refresh_merge_status(self):
        if not hasattr(self, "merge_status"):
            return
        pending = self.merge_queue.pending
        parts = []
        if pending:
            parts.append(f"正在合成 {pending} 段…")
        if self.merge_count:
            parts.append(f"本次已合成 {self.merge_count} 段")
        if self.merge_note:
            parts.append(self.merge_note)
        self.merge_status.setText(" · ".join(parts) if parts else
                                  ("选一个录像文件夹，或整个保存位置一次补完" if self.auto_merge
                                   else "自动合成已关闭，可在这里手动合成"))

    def on_autoclose_toggled(self):
        self.auto_close_owner = self.autoclose_toggle.isChecked()
        if self.worker is not None and self.overlays and not self.overlay_is_test:
            self.worker.set_identify(self.auto_close_owner and bool(self.owner_features))
        self.owner_clear_trigger.reset()
        self.save_current_settings()

    def refresh_snapshot_status(self):
        if not hasattr(self, "snap_status"):
            return
        if self.snapshot_count:
            self.snap_status.setText(f"本次已抓拍 {self.snapshot_count} 次 · 最近 {self.last_snapshot}")
        else:
            self.snap_status.setText("本次尚未抓拍")

    def _run_io(self, fn, *args):
        def job():
            try:
                fn(*args)
            except Exception:
                pass
        self._io_threads = [t for t in self._io_threads if t.is_alive()]
        thread = threading.Thread(target=job, name="snapshot-writer", daemon=True)
        thread.start()
        self._io_threads.append(thread)

    def wait_io(self, timeout=5.0):
        for thread in self._io_threads:
            thread.join(timeout)
        self._io_threads = []

    # ---- save locations ---------------------------------------------------
    def recordings_base(self):
        return Path(self.settings.get("recordings_dir") or storage.RECORDINGS_DIR)

    def snapshots_base(self):
        return Path(self.settings.get("snapshots_dir") or storage.SNAPSHOTS_DIR)

    def set_recordings_dir(self, folder):
        return self._set_dir("recordings_dir", Path(folder), self.snapshots_base())

    def set_snapshots_dir(self, folder):
        return self._set_dir("snapshots_dir", Path(folder), self.recordings_base())

    def _set_dir(self, key, folder, other):
        error = storage.validate_dirs(folder, other) or storage.check_writable(folder)
        if error:
            self.paths_status.setText(error)
            return False
        self.settings[key] = str(folder)
        self.paths_status.setText("")
        self.save_current_settings()
        self.refresh_paths()
        return True

    def choose_recordings_dir(self):
        if not self.require_password("更改保存位置 · 请输入二级密码"):
            return
        folder = QFileDialog.getExistingDirectory(self, "选择录像保存位置", str(self.recordings_base()))
        if folder:
            self.set_recordings_dir(folder)

    def choose_snapshots_dir(self):
        if not self.require_password("更改保存位置 · 请输入二级密码"):
            return
        folder = QFileDialog.getExistingDirectory(self, "选择抓拍保存位置", str(self.snapshots_base()))
        if folder:
            self.set_snapshots_dir(folder)

    def refresh_paths(self):
        if not hasattr(self, "rec_path_label"):
            return
        for path_label, base in ((self.rec_path_label, self.recordings_base()),
                                 (self.snap_path_label, self.snapshots_base())):
            if not self.paths_revealed:
                path_label.setText("●●●●●●（已隐藏）")
                path_label.setToolTip("")
                continue
            text = str(base)
            # Zero-width spaces let long paths wrap at separators.
            path_label.setText(text.replace("\\", "\\​").replace("/", "/​"))
            path_label.setToolTip(text)
        if hasattr(self, "reveal_button"):
            self.reveal_button.setText("隐藏路径" if self.paths_revealed else "显示路径")

    def toggle_reveal_paths(self):
        if self.paths_revealed:
            self.paths_revealed = False
        else:
            if not self.require_password("显示保存路径 · 请输入二级密码"):
                return
            self.paths_revealed = True
        self.refresh_paths()

    # ---- secondary password & protected actions ---------------------------
    def _info(self, message, title="隐私卫士"):
        QMessageBox.information(self, title, message)

    def _confirm(self, message, title="请确认"):
        reply = QMessageBox.question(
            self, title, message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return reply == QMessageBox.StandardButton.Yes

    def has_password(self):
        return storage.has_password(self.settings)

    def ask_password(self, title):
        text, ok = QInputDialog.getText(
            self, "二级密码", title, QLineEdit.EchoMode.Password)
        return text if ok else None

    def require_password(self, reason):
        """Gate a sensitive action behind the secondary password."""
        if not self.has_password():
            self._info("此操作受二级密码保护。请先在「录像与设置」页设置二级密码。")
            return False
        password = self.ask_password(reason)
        if password is None:
            return False
        if not storage.verify_password(self.settings, password):
            self._info("二级密码错误。")
            return False
        return True

    def set_or_change_password(self):
        if self.has_password():
            current = self.ask_password("修改二级密码 · 请输入当前密码")
            if current is None:
                return
            if not storage.verify_password(self.settings, current):
                self._info("当前密码错误。")
                return
        first, ok = QInputDialog.getText(
            self, "二级密码", "请输入新的二级密码（至少 4 位）：", QLineEdit.EchoMode.Password)
        if not ok:
            return
        if len(first) < 4:
            self._info("密码至少需要 4 位。")
            return
        second, ok = QInputDialog.getText(
            self, "二级密码", "请再次输入新密码：", QLineEdit.EchoMode.Password)
        if not ok:
            return
        if first != second:
            self._info("两次输入不一致。")
            return
        storage.set_password(self.settings, first)
        self.save_current_settings()
        self.refresh_security_ui()
        self._info("二级密码已设置。敏感操作（更改/查看路径、录入本人、关闭卫兵、一键清理）将需要此密码。")

    def verify_owner_live(self, timeout_ms=6000):
        """Confirm the enrolled owner is on camera now; None if it can't run."""
        if self.worker is None or not self.active or not self.owner_features:
            return None
        loop = QEventLoop()
        outcome = {"ok": None}

        def on_verified(ok):
            outcome["ok"] = bool(ok)
            loop.quit()

        self.worker.owner_verified.connect(on_verified)
        self.worker.request_verify()
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        timer.start(timeout_ms)
        loop.exec()
        try:
            self.worker.owner_verified.disconnect(on_verified)
        except Exception:
            pass
        return outcome["ok"]

    def clear_media_action(self):
        """One-click clear of all recordings and snapshots (password + face)."""
        if not self.require_password("一键清理 · 请输入二级密码"):
            return
        verified = self.verify_owner_live()
        if verified is None:
            self._info("一键清理需要人脸验证：请先「开始监测」并确认已录入本人面孔。")
            return
        if not verified:
            self._info("人脸验证未通过，已取消清理。")
            return
        if not self._confirm("将永久删除全部录像与截图，且无法恢复。确定清理吗？"):
            return
        self.manual_recording = False
        if hasattr(self, "manual_rec_toggle"):
            self.manual_rec_toggle.setChecked(False)
        self.rec.stop()
        removed, failed = storage.clear_media(self.recordings_base(), self.snapshots_base())
        message = f"已清理 {removed} 项录像/截图。"
        if failed:
            message += f"（{failed} 项删除失败，可能正被占用）"
        self._info(message)

    def on_rec2p_mode_changed(self, *_):
        """关闭 / 仅摄像头 / 摄像头＋屏幕 for two-person recording."""
        mode = self.rec2p_combo.currentData()
        self.auto_record_2p = mode != "off"
        if mode != "off":
            self.record_screen_on_2p = mode == "camera_screen"
        else:
            self.record_2p_trigger.reset()
        self.update_recording()
        self.save_current_settings()

    def on_manual_rec_toggled(self):
        self.manual_recording = self.manual_rec_toggle.isChecked()
        self.update_recording()

    def open_recordings_folder(self):
        if not self.require_password("打开录像文件夹 · 请输入二级密码"):
            return
        self.open_folder(self.recordings_base())

    def open_snapshots_folder(self):
        if not self.require_password("打开抓拍文件夹 · 请输入二级密码"):
            return
        self.open_folder(self.snapshots_base())

    def open_folder(self, folder):
        storage.ensure_dirs(folder)
        path = str(folder)
        try:
            if sys.platform == "win32":
                os.startfile(path)  # noqa: S606
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception:
            pass

    # ---- guard enrollment -------------------------------------------------
    def start_enroll(self):
        if not SFACE_MODEL.is_file():
            self.enroll_status.setText("缺少人脸识别模型，无法使用卫兵模式。")
            return
        if self.worker is None or not self.active:
            self.enroll_status.setText("请先「开始监测」，再录入本人面孔。")
            return
        # Re-enrolling replaces the owner template, so protect it once a
        # password exists (an intruder must not swap in their own face).
        if self.owner_features and self.has_password():
            if not self.require_password("重新录入本人面孔 · 请输入二级密码"):
                return
        self.enrolling = True
        self.enroll_samples = []
        self.worker.set_enrolling(True)
        self.enroll_status.setText("正在录入本人面孔…请正对摄像头，缓慢转动头部。")
        self.enroll_button.setEnabled(False)
        self.enroll_timer.start(15000)

    def finish_enroll(self):
        if not self.enrolling:
            return
        self.enrolling = False
        self.enroll_timer.stop()
        if self.worker is not None:
            self.worker.set_enrolling(False)
        if len(self.enroll_samples) >= 3:
            self.owner_features = self.enroll_samples[-ENROLL_TARGET:]
            storage.save_owner(self.owner_features)
            if self.worker is not None:
                self.worker.set_guard(self.guard_enabled, self.owner_features, OWNER_MATCH_THRESHOLD)
            self.enroll_status.setText(f"本人面孔已录入（{len(self.owner_features)} 张特征）。")
        else:
            self.enroll_status.setText("录入失败：未能稳定检测到正脸，请在光线良好处重试。")
        self.enroll_samples = []
        self.enroll_button.setEnabled(True)
        self.refresh_security_ui()

    def on_guard_toggled(self):
        want = self.guard_toggle.isChecked()
        if want and not self.owner_features:
            self.guard_toggle.setChecked(False)
            self.enroll_status.setText("请先「录入本人面孔」，再开启卫兵模式。")
            return
        # Turning protection off is sensitive: gate it behind the password.
        if not want and self.guard_enabled and self.has_password():
            if not self.require_password("关闭卫兵模式 · 请输入二级密码"):
                self.guard_toggle.setChecked(True)
                return
        self.guard_enabled = want
        if self.worker is not None:
            self.worker.set_guard(want, self.owner_features, OWNER_MATCH_THRESHOLD)
        if not want:
            self.guard_trigger.reset()
            self.update_recording()
        self.save_current_settings()
        self.refresh_security_ui()

    # ---- status refresh ---------------------------------------------------
    def refresh_arm_status(self):
        if not hasattr(self, "arm_label"):
            return
        if self.arm.state == ArmState.ARMED:
            self.arm_label.setText("布防中 · 多人将触发黑屏")
            self.rearm_button.setEnabled(False)
        elif self.arm.state == ArmState.DISARMED:
            self.arm_label.setText("已撤防 · 需手动重新布防")
            self.rearm_button.setEnabled(True)
        else:
            remaining = int(round(self.arm.remaining(time.monotonic())))
            self.arm_label.setText(f"暂离 · 约 {remaining} 秒后自动布防")
            self.rearm_button.setEnabled(True)
        self.rearm_button.setVisible(self.rearm_button.isEnabled())

    def refresh_record_status(self):
        if not hasattr(self, "rec_label"):
            return
        if self.rec.active:
            parts = [self.rec.reason]
            audio = self.rec.audio
            if audio is not None:
                parts.append("录音不可用" if audio.error else "录音")
            self.rec_label.setText(f"● 正在无感录像（{'·'.join(parts)}）")
            self.rec_label.setToolTip(audio.error if audio is not None and audio.error else "")
        else:
            self.rec_label.setText("")
            self.rec_label.setToolTip("")

    def refresh_status_text(self):
        if not self.active:
            return
        if self.guard_enabled and self.guard_trigger.active:
            self.status_label.setText("卫兵取证中")
            self.status_hint.setText("检测到非本人独自在前，正在录像")
        elif self.policy.alert_visible:
            self.status_label.setText("多人提醒")
        else:
            self.status_label.setText("监测中")
            if self.policy.incident_latched and self._auto_closed:
                self.status_hint.setText("本人已在场 · 黑屏已自动关闭")
            elif self.policy.incident_latched:
                self.status_hint.setText("本次已关闭 · 等待人数恢复")
            elif self.latest_count >= 2:
                self.status_hint.setText("发现多张人脸，请留意隐私")
            else:
                self.status_hint.setText("画面仅在本机分析")

    def refresh_security_ui(self):
        has_owner = bool(self.owner_features)
        if hasattr(self, "guard_toggle"):
            self.guard_toggle.setChecked(self.guard_enabled)
            self.guard_toggle.setEnabled(has_owner or self.guard_enabled)
            self.enroll_button.setText("重新录入" if has_owner else "录入面孔")
            if not has_owner and not self.enroll_status.text():
                self.enroll_status.setText("尚未录入本人面孔。")
            elif has_owner and self.enroll_status.text() in ("", "尚未录入本人面孔。"):
                self.enroll_status.setText(f"已录入本人面孔（{len(self.owner_features)} 张特征）。")
        if hasattr(self, "rec2p_combo"):
            rec_mode = ("off" if not self.auto_record_2p else
                        "camera_screen" if self.record_screen_on_2p else "camera")
            self.rec2p_combo.setCurrentIndex(self.rec2p_combo.findData(rec_mode))
            snap_mode = ("off" if not self.snapshot_2p else
                         "photo_screen" if self.snapshot_screen else "photo")
            self.snap2p_combo.setCurrentIndex(self.snap2p_combo.findData(snap_mode))
            self.audio_toggle.setChecked(self.record_audio)
            self.guardsnap_toggle.setChecked(self.guard_snapshot)
            self.merge_toggle.setChecked(self.auto_merge)
            self.refresh_merge_status()
            self.autoclose_toggle.setChecked(self.auto_close_owner)
            self.manual_rec_toggle.setChecked(self.manual_recording)
        if hasattr(self, "pw_button"):
            if self.has_password():
                self.pw_button.setText("修改二级密码")
                self.pw_status.setText("已设置二级密码 · 敏感操作受保护。")
            else:
                self.pw_button.setText("设置二级密码")
                self.pw_status.setText("尚未设置。设置后可保护路径、清理等敏感操作。")
        self.refresh_arm_status()
        self.refresh_record_status()
        self.refresh_paths()

    def closeEvent(self, event: QCloseEvent):
        if self.worker is not None:
            self.closing = True
            self.stop_monitoring()
            event.ignore()
            return
        self.rec.stop()
        self.wait_io()
        self.save_current_settings()
        self.dismiss_alert(mark_incident=False)
        if self.tray:
            self.tray.hide()
        event.accept()
        QApplication.instance().quit()


def main(argv=None):
    parser = argparse.ArgumentParser(description="隐私卫士 / 本地摄像头多人提醒与无感录像")
    parser.add_argument("--screenshot", type=Path, help="渲染主界面到 PNG 后退出；不会打开摄像头")
    parser.add_argument("--page", type=int, default=0, help="配合 --screenshot：0 实时监测，1 录像与设置，2 使用说明")
    parser.add_argument("--alert-screenshot", type=Path, help="渲染全屏黑屏提示到 PNG 后退出；不会打开摄像头")
    parser.add_argument("--smoke-test", action="store_true", help="加载识别模型和界面后退出；不会打开摄像头")
    parser.add_argument("--merge-selftest", action="store_true",
                        help="在临时文件夹合成一段测试录像（H.264+AAC）后退出；成功返回 0")
    args = parser.parse_args(argv)
    if args.merge_selftest:
        from .merge import selftest
        return 0 if selftest().ok else 1
    app = QApplication(sys.argv[:1])
    if not QFontDatabase.families() and sys.platform == "win32":
        # Qt's headless platform does not enumerate installed Windows fonts.
        fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for name in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf"):
            QFontDatabase.addApplicationFont(str(fonts / name))
    app.setApplicationName("PrivacyGuard")
    app.setApplicationDisplayName("隐私卫士")
    app.setStyle("Fusion")
    set_theme(storage.load_settings().get("theme", DEFAULT_THEME))
    app.setStyleSheet(style_sheet())
    app.setFont(QFont("Microsoft YaHei UI", 10))
    window = MainWindow()
    window.show()
    if args.smoke_test:
        from .detection import FaceCounter
        if hashlib.sha256(MODEL.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError("Model checksum failed")
        faces = FaceCounter(MODEL).detect(np.zeros((480, 640, 3), dtype=np.uint8))
        if len(faces) != 0:
            raise AssertionError("Blank frame must contain no faces")
        QTimer.singleShot(100, window.close)
    if args.screenshot or args.alert_screenshot:
        def save_screenshot():
            target = args.screenshot or args.alert_screenshot
            target.parent.mkdir(parents=True, exist_ok=True)
            if args.alert_screenshot:
                window.show_alert(2, is_test=True)
                app.processEvents()
                shot = window.overlays[0].grab()
            else:
                window.navigate(max(0, min(args.page, window.pages.count() - 1)))
                app.processEvents()
                shot = window.grab()
            ok = shot.save(str(target))
            window.close()
            if not ok:
                app.exit(1)
        QTimer.singleShot(200, save_screenshot)
    return app.exec()
