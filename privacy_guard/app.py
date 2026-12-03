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
from PySide6.QtCore import Qt, QTimer, QSize, QEventLoop, QObject, Signal, QRectF, QRect, QPoint
from PySide6.QtGui import (
    QGuiApplication,
    QColor, QPainter, QPen, QPixmap, QIcon, QFont, QFontDatabase, QCloseEvent,
    QTextOption,
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QFrame, QLabel, QPushButton,
    QHBoxLayout, QVBoxLayout, QComboBox, QDoubleSpinBox, QAbstractButton,
    QAbstractSpinBox, QToolButton,
    QSystemTrayIcon, QMenu, QStackedWidget, QSizePolicy, QScrollArea, QFileDialog,
    QInputDialog, QLineEdit, QMessageBox, QButtonGroup, QColorDialog, QSizeGrip,
)

from .detection import CameraWorker, OWNER_MATCH_THRESHOLD, NEAR_FACE_PRESETS, LOOK_HOLD_SECONDS

# What two or more faces do: cover right away, or only record and cover once
# someone other than you is looking at the screen.
MULTI_MODES = (("多人就遮挡", "cover"), ("看屏幕才遮挡", "gaze"))
from .policy import AlertPolicy, HoldTrigger, ArmState
from .recording import AudioRecorder, ScreenRecorder, grab_screen, save_image
from . import macos
from .merge import MergeQueue, find_sessions
from . import storage
from . import mailer
from .intruder import IntruderWatch, IDLE, WAIT_UNLOCK, VERIFY

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
MODEL = ROOT / "assets" / "face_detection_yunet_2023mar.onnx"
MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
SFACE_MODEL = ROOT / "assets" / "face_recognition_sface_2021dec.onnx"

# Owner enrollment collects front and both side views, so a turned head is
# still recognized. Yaw comes from detection.face_yaw (negative = nose towards
# the left of the mirrored preview, i.e. the owner's own left).
ENROLL_PLAN = (("front", "正脸", 6), ("left", "向左", 3), ("right", "向右", 3))
ENROLL_TARGET = sum(count for _, _, count in ENROLL_PLAN)
ENROLL_FRONT_YAW = 0.25   # |yaw| up to this is a front view
ENROLL_MAX_YAW = 1.6      # beyond this the eyes overlap and the crop is unusable
ENROLL_MIN_FRONT = 3      # fewest front samples for a usable template
ENROLL_SECONDS = 25

# ---- colour themes ------------------------------------------------------------
# Every colour in the UI comes from one of these palettes; ``$name`` tokens in
# STYLE are replaced by :func:`style_sheet`. The blackout overlay stays pure
# black in every theme.
THEMES = {
    "light": {
        "ok": "#15803d", "ok_bg": "#ecfdf3", "ok_border": "#b7e4c7",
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
        "ok": "#4ade80", "ok_bg": "#17261d", "ok_border": "#2c5a3c",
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
        "ok": "#6ccb5f", "ok_bg": "#233023", "ok_border": "#3d5a3a",
        "label": "深色 · 午夜蓝",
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


UI_FONT = "PingFang SC" if sys.platform == "darwin" else "Microsoft YaHei UI"


def _no_mail_in_tests(*_args, **_kwargs):
    raise mailer.MailError("测试环境不发信")


def _native_mac() -> bool:
    """True only on a real macOS desktop (not the offscreen test platform)."""
    return sys.platform == "darwin" and QGuiApplication.platformName() == "cocoa"


# Optional user-picked accent colour ("" = the theme's own). It recolours
# buttons, switches, links, selection and the status pill in any theme.
ACCENT_PRESETS = (
    ("蓝", "#2563eb"), ("靛", "#4f46e5"), ("紫", "#7c3aed"), ("粉", "#db2777"),
    ("红", "#dc2626"), ("橙", "#ea580c"), ("琥珀", "#d97706"), ("绿", "#16a34a"),
    ("青", "#0d9488"), ("天蓝", "#0284c7"), ("石墨", "#475569"),
)
_accent = ""


def _mix(a: str, b: str, t: float) -> str:
    """Blend colour a toward b by t (0 = a, 1 = b)."""
    ca, cb = QColor(a), QColor(b)
    return QColor(
        round(ca.red() + (cb.red() - ca.red()) * t),
        round(ca.green() + (cb.green() - ca.green()) * t),
        round(ca.blue() + (cb.blue() - ca.blue()) * t)).name()


def _luma(color: str) -> float:
    c = QColor(color)
    return (0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()) / 255


def accent_palette(base: dict, color: str) -> dict:
    """The accent-dependent colours of ``base`` rebuilt around ``color``."""
    c = QColor(color)
    if not c.isValid():
        return {}
    color = c.name()
    dark = _luma(base["bg"]) < 0.5
    if dark:
        fg = color if _luma(color) > 0.55 else _mix(color, "#ffffff", 0.35)
        out = {
            "accent": color, "accent_hover": _mix(color, "#ffffff", 0.15), "accent_fg": fg,
            "accent_soft": _mix(base["card"], color, 0.20), "accent_soft_border": _mix(base["card"], color, 0.45),
            "menu_sel": _mix(base["menu"], color, 0.22),
        }
    else:
        fg = color if _luma(color) < 0.55 else _mix(color, "#000000", 0.35)
        out = {
            "accent": color, "accent_hover": _mix(color, "#000000", 0.12), "accent_fg": fg,
            "accent_soft": _mix("#ffffff", color, 0.09), "accent_soft_border": _mix("#ffffff", color, 0.30),
            "menu_sel": _mix("#ffffff", color, 0.07),
        }
    out["status"] = fg
    out["on_accent"] = "#111111" if _luma(color) > 0.62 else "#ffffff"
    return out


def theme() -> dict:
    palette = THEMES[_theme_name]
    if _accent:
        palette = {**palette, **accent_palette(palette, _accent)}
    return palette


def current_accent() -> str:
    return _accent


def set_accent(color: str) -> str:
    """Use a custom accent colour; "" (or an invalid colour) = theme default."""
    global _accent
    c = QColor(color) if color else QColor()
    _accent = c.name() if c.isValid() else ""
    return _accent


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
QLabel#title { color: $strong; font-size: 20px; font-weight: 700; }
QFrame#vdivider { background: $row_line; border: 0; }
QFrame#pill { background: $accent_soft; border: 1px solid $accent_soft_border; border-radius: 13px; }
QFrame#pill[tone="ok"] { background: $ok_bg; border-color: $ok_border; }
QFrame#pill[tone="alert"], QFrame#pill[tone="error"] { background: $rec_bg; border-color: $rec_border; }
QLabel#dot { color: $small; font-size: 10px; }
QFrame#pill[tone="ok"] QLabel#dot { color: $ok; }
QFrame#pill[tone="alert"] QLabel#dot, QFrame#pill[tone="error"] QLabel#dot { color: $rec; }
QLabel#status { color: $text; font-size: 13px; font-weight: 600; }
QFrame#hud { background: rgba(0, 0, 0, 150); border-radius: 11px; }
QLabel#hudcap { color: rgba(255, 255, 255, 170); font-size: 12px; }
QLabel#hudnum { color: #ffffff; font-size: 14px; font-weight: 700; }
QLabel#recchip { background: rgba(180, 35, 24, 220); color: #ffffff; border-radius: 11px; padding: 4px 10px; font-size: 12px; font-weight: 600; }
QPushButton#tool { background: transparent; border: 1px solid transparent; color: $muted; padding: 6px 10px; font-weight: 500; }
QPushButton#tool:hover { background: $button_hover; border-color: $button_border; color: $text; }
QPushButton#tool:checked { background: $rec_bg; border-color: $rec_border; color: $rec; }
QLabel#rec { color: $rec; font-size: 13px; font-weight: 600; }
QFrame#mini { background: $card; border: 1px solid $card_border; border-radius: 14px; }
QLabel#minicap { color: $muted; font-size: 12px; }
QLabel#minirec { color: $rec; font-size: 12px; font-weight: 600; }
QPushButton#minibtn { background: transparent; border: 1px solid transparent; border-radius: 6px; color: $muted; padding: 3px 7px; font-size: 12px; font-weight: 500; }
QPushButton#minibtn:hover { background: $button_hover; border-color: $button_border; color: $text; }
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
    if sys.platform == "darwin":
        sheet = sheet.replace("'Microsoft YaHei UI', 'Segoe UI'", "'PingFang SC', '.AppleSystemUIFont'")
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


class Swatch(QAbstractButton):
    """A round colour choice; a ring marks the selected one. ``color`` ""
    draws the theme's own accent, None draws a "+" for a custom colour."""

    def __init__(self, color, tip, parent=None):
        super().__init__(parent)
        self.color = color
        self.setCheckable(True)
        self.setToolTip(tip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(28, 28)

    def sizeHint(self):
        return QSize(28, 28)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = theme()
        if self.color is None:  # "custom": a dashed circle with a plus
            p.setPen(QPen(QColor(palette["small"]), 1.4, Qt.PenStyle.DashLine))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QRectF(5, 5, 18, 18))
            p.setPen(QPen(QColor(palette["muted"]), 1.6))
            p.drawLine(14, 9, 14, 19)
            p.drawLine(9, 14, 19, 14)
        else:
            fill = self.color or THEMES[current_theme()]["accent"]
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(fill))
            p.drawEllipse(QRectF(5, 5, 18, 18))
        if self.isChecked():
            p.setPen(QPen(QColor(palette["strong"]), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QRectF(1.5, 1.5, 25, 25))
        p.end()


class StatusLabel(QLabel):
    """Status text inside a pill; the pill's colour follows the state."""

    TONES = {"监测中": "ok", "多人提醒": "alert", "有人在看屏幕": "alert", "卫兵取证中": "alert",
             "监测未启动": "error",
             "正在重连": "alert"}

    def __init__(self, text, pill, dot):
        super().__init__()
        self.setObjectName("status")
        self.pill, self.dot = pill, dot
        self.setText(text)

    def setText(self, text):
        super().setText(text)
        listener = getattr(self, "listener", None)
        if listener is not None:
            listener(text)
        tone = self.TONES.get(text, "idle")
        if self.pill.property("tone") != tone:
            self.pill.setProperty("tone", tone)
            for widget in (self.pill, self.dot, self):
                widget.style().unpolish(widget)
                widget.style().polish(widget)


def vdivider() -> QFrame:
    line = QFrame()
    line.setObjectName("vdivider")
    line.setFixedWidth(1)
    return line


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
        # Selector-scoped, so the floating chips on top keep their own style.
        self.setObjectName("camera")
        self.setStyleSheet(
            f"QLabel#camera {{ background: {palette['camera']}; border: 1px solid {palette['camera_border']}; "
            f"border-radius: 14px; color: {palette['camera_text']}; }}")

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


def draw_study_page(width: int, height: int) -> QPixmap:
    """A plain "reading lecture notes" screen used as the built-in disguise."""
    width, height = max(320, int(width)), max(240, int(height))
    pix = QPixmap(width, height)
    pix.fill(QColor("#e8e8eb"))
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    bar = max(38, height // 22)
    p.fillRect(0, 0, width, bar, QColor("#f6f6f7"))
    p.setPen(QColor("#d4d4d8"))
    p.drawLine(0, bar, width, bar)
    small = QFont(UI_FONT)
    small.setPixelSize(max(12, bar // 3))
    p.setFont(small)
    p.setPen(QColor("#3c3c43"))
    p.drawText(QRectF(0, 0, width, bar), Qt.AlignmentFlag.AlignCenter, "高等数学讲义（第四章）.pdf")
    p.setPen(QColor("#8e8e93"))
    p.drawText(QRectF(0, 0, width - 20, bar), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
               "第 37 / 112 页   100%")
    page_w = int(min(width * 0.62, height * 0.95))
    left = (width - page_w) // 2
    top = bar + max(16, height // 40)
    p.fillRect(left + 3, top + 3, page_w, height - top, QColor(0, 0, 0, 25))
    p.fillRect(left, top, page_w, height - top, QColor("#ffffff"))
    margin = page_w // 11
    x, y, w = left + margin, top + margin, page_w - 2 * margin
    unit = max(13, page_w // 46)

    def block(text, size, color="#1c1c1e", bold=False, gap=0.9):
        nonlocal y
        font = QFont(UI_FONT)
        font.setPixelSize(int(size))
        font.setBold(bold)
        p.setFont(font)
        p.setPen(QColor(color))
        option = QTextOption()
        option.setWrapMode(QTextOption.WrapMode.WordWrap)
        rect = p.boundingRect(QRectF(x, y, w, 10000), text, option)
        p.drawText(QRectF(x, y, w, rect.height() + 4), text, option)
        y += rect.height() + size * gap

    block("第四章  不定积分", unit * 1.9, bold=True, gap=0.6)
    block("§4.2  换元积分法", unit * 1.35, "#2c2c2e", True, 0.8)
    block("定理 1（第一类换元法）设 f(u) 具有原函数 F(u)，u = φ(x) 可导，则有换元公式"
          "  ∫ f[φ(x)] φ′(x) dx = [∫ f(u) du]_{u=φ(x)} = F[φ(x)] + C。", unit)
    block("这个方法的关键是把被积表达式凑成 f[φ(x)] dφ(x) 的形式，因此也叫“凑微分法”。"
          "使用时先观察被积函数中哪一部分的导数也出现在被积式中。", unit)
    block("例 1  求 ∫ 2cos 2x dx。", unit, bold=True, gap=0.4)
    block("解  被积函数中 cos 2x 是复合函数，令 u = 2x，则 du = 2 dx，于是"
          "  ∫ 2cos 2x dx = ∫ cos u du = sin u + C = sin 2x + C。", unit)
    block("例 2  求 ∫ x / (1 + x²) dx。", unit, bold=True, gap=0.4)
    block("解  因为 d(1 + x²) = 2x dx，所以"
          "  ∫ x / (1 + x²) dx = ½ ∫ d(1 + x²) / (1 + x²) = ½ ln(1 + x²) + C。", unit)
    block("注  熟练以后可以不写出中间变量 u，直接凑微分计算。常用的凑微分形式有："
          "dx = (1/a) d(ax + b)，x dx = ½ d(x²)，(1/x) dx = d(ln x)，eˣ dx = d(eˣ)，"
          "cos x dx = d(sin x)，sec²x dx = d(tan x) 等。", unit, "#3a3a3c")
    block("例 3  求 ∫ tan x dx。", unit, bold=True, gap=0.4)
    block("解  ∫ tan x dx = ∫ sin x / cos x dx = −∫ d(cos x) / cos x = −ln|cos x| + C。", unit)
    p.end()
    return pix


class BlackoutOverlay(QWidget):
    """A full-screen opaque blackout showing only the four characters 注意隐私.

    It reveals nothing about the scene (no count, no identity). Esc disarms
    until the user re-arms; any other key dismisses and leaves re-arming to the
    owner's policy. Keyboard input is grabbed so a key always reaches it.
    """

    def __init__(self, owner, geometry):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.owner = owner
        self.retired = False
        self.setObjectName("overlay")
        self.setGeometry(geometry)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        # Disguise mode: a believable "studying" screen, no text that gives it away.
        self.disguise = None
        if getattr(owner, "cover_mode", "black") == "disguise":
            self.disguise = owner.cover_pixmap(geometry.width(), geometry.height())
        if self.disguise is not None:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        self.setCursor(Qt.CursorShape.BlankCursor)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 24)
        outer.addStretch()
        title = QLabel("注意隐私")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        size = max(72, min(geometry.width(), geometry.height()) // 6)
        font = QFont(UI_FONT)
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
        hint = QLabel("Esc 撤防（需手动重新布防） · 其他任意键暂离"
                      + (" · 按键没反应时先点一下黑屏" if sys.platform == "darwin" else ""))
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint.setStyleSheet("color: #39434d; font-size: 13px; background: transparent;")
        outer.addWidget(hint)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(0, 0, 0))
        if self.disguise is not None:
            scaled = getattr(self, "_scaled", None)
            if scaled is None or getattr(self, "_scaled_for", None) != self.size():
                # Scale once per size, not on every repaint.
                scaled = self.disguise.scaled(
                    self.size(), Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation)
                self._scaled, self._scaled_for = scaled, self.size()
            p.drawPixmap((self.width() - scaled.width()) // 2,
                         (self.height() - scaled.height()) // 2, scaled)

    def present(self):
        if _native_mac():
            # Never activate the app (see macos.raise_blackout_window): the
            # video app stays in front and Stage Manager does not switch.
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            if not self.isVisible():
                macos.prepare_cover_window(self)
            self.show()
            macos.raise_blackout_window(self)
        else:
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

    def retire(self):
        """Stop reacting to keys and clicks; the cover may linger briefly."""
        self.retired = True
        self.release()

    def discard(self):
        self.hide()
        self.deleteLater()

    # Modifier keys alone never dismiss: pressing ⌃ / ⌘ on the way to the
    # cover shortcut (or by accident) must not close the cover.
    MODIFIER_KEYS = (
        Qt.Key.Key_Shift, Qt.Key.Key_Control, Qt.Key.Key_Meta, Qt.Key.Key_Alt,
        Qt.Key.Key_AltGr, Qt.Key.Key_CapsLock, Qt.Key.Key_NumLock, Qt.Key.Key_unknown,
    )

    def keyPressEvent(self, event):
        if self.retired:
            return
        if event.isAutoRepeat() or event.key() in self.MODIFIER_KEYS:
            return
        if event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier):
            return  # a shortcut such as ⌃⌘B is handled by the global hot key
        self.owner.handle_blackout_key(event.key())

    def mousePressEvent(self, event):
        # If a key ever misses the cover, a click makes it the key window
        # again (still without activating the app).
        if _native_mac() and not self.retired:
            macos.raise_blackout_window(self)
            try:
                self.grabKeyboard()
            except Exception:
                pass

    def closeEvent(self, event):
        event.ignore()
        if not self.retired:
            self.owner.handle_blackout_key(Qt.Key.Key_Space)


class MiniWindow(QWidget):
    """Mini mode: a small floating preview with the live status.

    It floats above other windows on every Space (and over full-screen apps),
    never activates the app when clicked or dragged, and stays below the cover.
    Drag it anywhere; drag the corner to resize; double-click to go back to the
    main window. The preview can be folded away to leave just the status bar.
    """

    IDLE = "未在监测"
    DEFAULT_SIZE = QSize(320, 228)

    def __init__(self, owner):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint)
        self.owner = owner
        self.prepared = False
        self._drag = None
        self._full_height = self.DEFAULT_SIZE.height()
        self.setWindowTitle("隐私卫士 · 小窗")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow, True)
        self.setToolTip("拖动移动 · 拖右下角改大小 · 双击回到主窗口")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.frame = QFrame()
        self.frame.setObjectName("mini")
        outer.addWidget(self.frame)
        box = QVBoxLayout(self.frame)
        box.setContentsMargins(10, 8, 8, 10)
        box.setSpacing(8)

        bar = QHBoxLayout()
        bar.setSpacing(6)
        pill = QFrame()
        pill.setObjectName("pill")
        pill_row = QHBoxLayout(pill)
        pill_row.setContentsMargins(8, 2, 10, 2)
        pill_row.setSpacing(5)
        dot = label("●", "dot")
        pill_row.addWidget(dot)
        self.status = StatusLabel(owner.status_label.text(), pill, dot)
        pill_row.addWidget(self.status)
        bar.addWidget(pill, 0, Qt.AlignmentFlag.AlignVCenter)
        self.count = label("人脸 —", "minicap")
        bar.addWidget(self.count)
        self.rec = label("● 录像", "minirec")
        self.rec.hide()
        bar.addWidget(self.rec)
        bar.addStretch()
        self.fold_button = QPushButton("隐藏画面")
        self.fold_button.setToolTip("只留状态条（不画预览，更省电）")
        self.fold_button.clicked.connect(lambda: self.set_preview(not self.preview_on))
        self.expand_button = QPushButton("主窗口")
        self.expand_button.setToolTip("回到主窗口")
        self.expand_button.clicked.connect(owner.exit_mini_mode)
        for button in (self.fold_button, self.expand_button):
            button.setObjectName("minibtn")
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            bar.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        box.addLayout(bar)

        self.view = CameraView()
        self.view.setMinimumSize(200, 112)
        self.view.set_idle(self.IDLE)
        grip_row = QVBoxLayout(self.view)
        grip_row.setContentsMargins(0, 0, 2, 2)
        grip_row.addStretch()
        self.grip = QSizeGrip(self)
        self.grip.setFixedSize(14, 14)
        self.grip.setToolTip("拖动改大小")
        grip_row.addWidget(self.grip, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
        box.addWidget(self.view, 1)

        self.preview_on = bool(owner.settings.get("mini_preview", True))
        self.set_preview(self.preview_on, remember=False)

    # ---- appearance ----------------------------------------------------------
    def apply_theme(self):
        self.view.apply_theme()

    def set_preview(self, on, remember=True):
        on = bool(on)
        if not on and self.preview_on and self.isVisible():
            self._full_height = self.height()  # come back to the same size
        self.preview_on = on
        self.view.setVisible(on)
        self.fold_button.setText("隐藏画面" if on else "显示画面")
        if on:
            self.setMinimumSize(240, 170)
            self.setMaximumSize(16777215, 16777215)
            if self.isVisible():
                self.resize(self.width(), max(self._full_height, 170))
        else:
            self.view.set_idle(self.IDLE if not self.owner.active else "")
            self.frame.layout().activate()
            self.setMinimumWidth(240)
            self.setMaximumWidth(16777215)
            self.setFixedHeight(self.frame.sizeHint().height())
        if remember:
            self.owner.settings["mini_preview"] = on

    def sync(self):
        """Mirror the main window's status, face count and recording state."""
        owner = self.owner
        self.status.setText(owner.status_label.text())
        self.status.setToolTip(owner.status_hint.text())
        self.count.setText(f"人脸 {owner.count_label.text()}")
        self.rec.setVisible(bool(owner.rec.active))
        self.rec.setToolTip(owner.rec_label.text())

    # ---- placement -----------------------------------------------------------
    def place(self):
        """Restore the remembered spot, or the top-right corner of the screen."""
        saved = self.owner.settings.get("mini_geometry") or []
        rect = None
        if isinstance(saved, (list, tuple)) and len(saved) == 4:
            try:
                rect = QRect(*(int(v) for v in saved))
            except (TypeError, ValueError):
                rect = None
        screens = [screen.availableGeometry() for screen in QApplication.screens()]
        if rect is not None and rect.width() > 0 and any(area.intersects(rect) for area in screens):
            if self.preview_on:
                self.resize(rect.size())
                self._full_height = rect.height()
            else:
                self.resize(rect.width(), self.height())
            self.move(rect.topLeft())
            return
        self.resize(self.DEFAULT_SIZE if self.preview_on else QSize(self.DEFAULT_SIZE.width(), self.height()))
        screen = QApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            self.move(area.right() - self.width() - 16, area.top() + 16)

    def remember(self):
        geo = self.geometry()
        height = geo.height() if self.preview_on else self._full_height
        self.owner.settings["mini_geometry"] = [geo.x(), geo.y(), geo.width(), height]

    def present(self):
        if _native_mac() and not self.prepared:
            macos.prepare_mini_window(self)  # must precede the first show()
        self.prepared = True
        self.show()

    # ---- mouse ---------------------------------------------------------------
    def mousePressEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return
        handle = self.windowHandle()
        if handle is not None and handle.startSystemMove():
            self._drag = None
            return
        self._drag = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event):
        if self._drag is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, event):
        self._drag = None
        self.remember()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.owner.exit_mini_mode()

    def moveEvent(self, event):
        super().moveEvent(event)
        if self.isVisible():
            self.remember()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.isVisible():
            self.remember()


class MergeBridge(QObject):
    """Carry merge results from the merge thread to the GUI thread."""

    done = Signal(object, bool)  # MergeResult, manual


class MailBridge(QObject):
    """Carry a finished mail send from its thread back to the GUI thread."""

    done = Signal(bool, str, object)  # sent, message, callback(sent)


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
        set_accent(str(self.settings.get("accent_color", "") or ""))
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
        self.screen_grab_fn = None  # None -> system screen capture (ScreenCaptureKit on macOS)
        self.record_2p_off = float(self.settings.get("record_2p_off", 3.0))
        self.guard_off = float(self.settings.get("guard_off", 5.0))
        self.max_segment_min = float(self.settings.get("max_segment_min", 0.0))
        self.manual_stop_min = float(self.settings.get("manual_stop_min", 0.0))
        self.record_2p_trigger = HoldTrigger(on_seconds=0.6, off_seconds=self.record_2p_off)
        self.guard_trigger = HoldTrigger(on_seconds=2.0, off_seconds=self.guard_off)
        # Owner recognized alone for 1.5 s while a blackout is up -> close it.
        self.owner_clear_trigger = HoldTrigger(on_seconds=1.5, off_seconds=0.0)
        self.auto_close_owner = bool(self.settings.get("auto_close_owner", True))
        self.mute_on_blackout = bool(self.settings.get("mute_on_blackout", True))
        # Real system mute only on a real macOS desktop (never in tests).
        self.system_mute = macos.SystemMute() if _native_mac() else None
        self.cover_mode = self.settings.get("cover_mode", "black")
        if self.cover_mode not in ("black", "disguise"):
            self.cover_mode = "black"
        self.disguise_image = str(self.settings.get("disguise_image", "") or "")
        self.near_face_ratio = float(self.settings.get("near_face_ratio", 0.0) or 0.0)
        self.multi_mode = self.settings.get("multi_mode", "cover")
        if self.multi_mode not in dict((v, t) for t, v in MULTI_MODES):
            self.multi_mode = "cover"
        self.last_peek = None  # time someone other than the owner last looked
        self.latest_peekers = 0
        self.gaze_action = None
        self.hide_mirroring = bool(self.settings.get("hide_mirroring", True))
        self.hotkey_name = self.settings.get("hotkey", macos.DEFAULT_HOTKEY)
        if self.hotkey_name not in macos.HOTKEYS:
            self.hotkey_name = macos.DEFAULT_HOTKEY
        # Real app hiding / global shortcut only on a real macOS desktop.
        self.app_hider = macos.AppHider() if _native_mac() else None
        self.hotkey = None
        if _native_mac():
            try:
                self.hotkey = macos.GlobalHotKey(lambda: QTimer.singleShot(0, self.toggle_cover))
            except Exception:
                self.hotkey = None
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
        # 防动电脑: mail evidence and sleep when someone else uses the Mac.
        self.intruder_enabled = bool(self.settings.get("intruder_enabled", False)) and bool(self.owner_features)
        self.mail_to = str(self.settings.get("mail_to", "") or "")
        self.mail_from = str(self.settings.get("mail_from", "") or "")
        self.smtp_host = str(self.settings.get("smtp_host", "") or "")
        self.smtp_port = int(self.settings.get("smtp_port", 0) or 0)
        self.autostart = bool(self.settings.get("autostart", False))
        self.auto_monitor = bool(self.settings.get("auto_monitor", False))
        self.lockdown_pending = bool(self.settings.get("lockdown_pending", False))
        self.lockdown_sleeps = int(self.settings.get("lockdown_sleeps", 0) or 0)
        self.intruder = IntruderWatch()
        self._intruding = False  # evidence / mail / sleep in progress
        self._evidence = {}  # camera path -> (files, done) while waiting for the photo
        self._unlock_mail_due = False
        self._mail_password = None  # cached after the first keychain read
        self.mail_note = ""
        self.mail_bridge = MailBridge()
        self.mail_bridge.done.connect(self.on_mail_done)
        native = _native_mac()
        self.input_age_fn = macos.seconds_since_input if native else (lambda: None)
        self.locked_fn = macos.screen_locked if native else (lambda: False)
        self.sleep_fn = macos.sleep_now if native else None  # tests set a fake
        self.keychain = mailer if native else None  # tests set a fake
        self.login_agent = macos if native else None  # never touch LaunchAgents in tests
        self._quiet_until = 0.0  # see quiet_start
        self.send_fn = mailer.send if native else _no_mail_in_tests
        self.outbox_flush_fn = mailer.flush_outbox if native else None
        self.sleep_watcher = macos.SleepWatcher()
        self.owner_present = None
        self.manual_recording = False
        self.enrolling = False
        self.enroll_samples = []
        self.enroll_buckets = {key: [] for key, _, _ in ENROLL_PLAN}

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
        self.mini = None  # mini mode window, created on first use
        self._io_threads = []
        # A hand-edited or stale profile must never merge the two folders.
        for key in ("snapshots_dir", "recordings_dir"):
            if storage.validate_dirs(self.recordings_base(), self.snapshots_base()):
                self.settings[key] = ""

        self.setWindowTitle("隐私卫士 · Privacy Guard")
        self.setWindowIcon(make_icon())
        self.resize(1160, 760)
        self.setMinimumSize(920, 600)
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        shell = QHBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(176)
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
        offline = label("●  本机离线处理", "eyebrow")
        offline.setToolTip("画面只在本机分析，录像只存本机，不上传")
        side.addWidget(offline)
        if storage.PORTABLE:
            side.addSpacing(8)
            side.addWidget(label("●  便携模式", "eyebrow"))
            side.addWidget(label("数据保存在程序目录的\ndata 文件夹", "small", True))
        side.addSpacing(6)
        side.addWidget(label("v2.14 Mac", "small"))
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
        self.status_label.listener = lambda _text: self.sync_mini()
        self.build_tray()
        QApplication.instance().applicationStateChanged.connect(self.on_app_state)
        app = QApplication.instance()
        app.screenAdded.connect(self.on_screen_added)
        app.screenRemoved.connect(self.on_screen_removed)

        # Automatic camera reconnect (after sleep/wake or a busy camera).
        self.reconnecting = False
        self.reconnect_attempt = 0
        self.reconnect_timer = QTimer(self)
        self.reconnect_timer.setSingleShot(True)
        self.reconnect_timer.timeout.connect(self.retry_camera)
        self.arm_timer = QTimer(self)
        self.arm_timer.setInterval(500)
        self.arm_timer.timeout.connect(self.arm_tick)
        self.arm_timer.start()
        self.enroll_timer = QTimer(self)
        self.enroll_timer.setSingleShot(True)
        self.enroll_timer.timeout.connect(lambda: self.finish_enroll())
        # Sleep / wake, lock screen and the mail outbox, every 2 s.
        self.system_timer = QTimer(self)
        self.system_timer.setInterval(2000)
        self.system_timer.timeout.connect(self.poll_system)
        self.system_timer.start()
        self._last_flush = 0.0
        self.refresh_security_ui()

    def navigate(self, index):
        self.pages.setCurrentIndex(index)
        if index == 1:
            self.refresh_permissions()
        for position, button in enumerate(self.nav_buttons):
            button.setChecked(position == index)

    def build_monitor(self):
        """Live view: a slim status bar, a large camera preview, one control bar."""
        page = QWidget()
        content = QVBoxLayout(page)
        content.setContentsMargins(28, 22, 28, 22)
        content.setSpacing(14)

        # Header: page title, status pill, hint; quick tools on the right.
        header = QHBoxLayout()
        header.setSpacing(12)
        header.addWidget(label("实时监测", "title"))
        pill = QFrame()
        pill.setObjectName("pill")
        pill_row = QHBoxLayout(pill)
        pill_row.setContentsMargins(10, 3, 12, 3)
        pill_row.setSpacing(6)
        dot = label("●", "dot")
        pill_row.addWidget(dot)
        self.status_label = StatusLabel("待开启", pill, dot)
        pill_row.addWidget(self.status_label)
        header.addWidget(pill, 0, Qt.AlignmentFlag.AlignVCenter)
        self.status_hint = label("准备好后，开启摄像头", "small", True)
        header.addWidget(self.status_hint, 1)
        self.manual_rec_toggle = QPushButton("手动录像")
        self.manual_rec_toggle.setObjectName("tool")
        self.manual_rec_toggle.setCheckable(True)
        self.manual_rec_toggle.setToolTip("摄像头＋屏幕，再点一次停止")
        self.manual_rec_toggle.toggled.connect(self._refresh_manual_rec_text)
        self.manual_rec_toggle.clicked.connect(self.on_manual_rec_toggled)
        self.snap_button = QPushButton("抓拍")
        self.snap_button.setToolTip("摄像头照片（监测中）＋屏幕截图")
        self.snap_button.clicked.connect(self.manual_snapshot)
        self.test_button = QPushButton("预览遮挡")
        self.test_button.setToolTip("显示一次遮挡效果，按任意键关闭")
        self.test_button.clicked.connect(lambda: self.show_alert(2, is_test=True))
        self.mini_button = QPushButton("小窗")
        self.mini_button.setToolTip("缩成一个浮在最上面的小预览窗，可以边看视频边看状态")
        self.mini_button.clicked.connect(self.enter_mini_mode)
        self.tray_button = QPushButton("收起")
        self.tray_button.setToolTip("收起窗口，继续在后台监测。点程序坞里的图标、再打开一次本程序，或点菜单栏图标都能叫回来")
        self.tray_button.clicked.connect(self.hide_to_tray)
        for button in (self.manual_rec_toggle, self.snap_button, self.test_button,
                       self.mini_button, self.tray_button):
            button.setObjectName("tool")
            header.addWidget(button, 0, Qt.AlignmentFlag.AlignVCenter)
        content.addLayout(header)

        # The preview gets almost all the room; live numbers float on it.
        self.camera_view = CameraView()
        self.camera_view.setToolTip("开启卫兵模式后：绿框本人、红框陌生人、黄框侧脸看不清（不算陌生人）；灰框太远不计。预览本身不保存。")
        hud = QVBoxLayout(self.camera_view)
        hud.setContentsMargins(14, 14, 14, 14)
        top = QHBoxLayout()
        top.setSpacing(8)
        for caption, value, attr in (("人脸", "—", "count_label"), ("提醒", "0", "alerts_label")):
            chip = QFrame()
            chip.setObjectName("hud")
            chip_row = QHBoxLayout(chip)
            chip_row.setContentsMargins(10, 4, 10, 4)
            chip_row.setSpacing(6)
            chip_row.addWidget(label(caption, "hudcap"))
            number = label(value, "hudnum")
            setattr(self, attr, number)
            chip_row.addWidget(number)
            top.addWidget(chip)
        top.addStretch()
        self.rec_label = label("", "recchip")
        self.rec_label.hide()
        top.addWidget(self.rec_label)
        hud.addLayout(top)
        hud.addStretch()
        content.addWidget(self.camera_view, 1)
        content.addWidget(self.build_controls())
        return page

    def build_controls(self):
        """One horizontal bar: camera + start | arming | guard mode."""
        controls = card()
        bar = QHBoxLayout(controls)
        bar.setContentsMargins(16, 12, 16, 12)
        bar.setSpacing(14)

        self.camera_combo = QComboBox()
        names = macos.camera_names()
        for i in range(max(5, len(names))):
            text = f"{i} · {names[i]}" if i < len(names) else (
                f"摄像头 {i}" + ("（默认）" if i == 0 else ""))
            self.camera_combo.addItem(text, i)
        self.camera_combo.setCurrentIndex(int(self.settings.get("camera_index", 0)) % self.camera_combo.count())
        self.camera_combo.setMinimumWidth(170)
        self.camera_combo.setMaximumWidth(230)
        bar.addWidget(self.camera_combo)
        self.start_button = QPushButton("开始监测")
        self.start_button.setObjectName("primary")
        self.start_button.setMinimumSize(124, 40)
        self.start_button.clicked.connect(self.toggle_monitoring)
        bar.addWidget(self.start_button)

        bar.addWidget(vdivider())
        arm_text = QVBoxLayout()
        arm_text.setSpacing(1)
        arm_text.addWidget(label("布防", "rowtitle"))
        self.arm_label = label("布防中", "small", True)
        arm_text.addWidget(self.arm_label)
        bar.addLayout(arm_text, 1)
        # Only shows when there is something to do (disarmed or away).
        self.rearm_button = QPushButton("重新布防")
        self.rearm_button.setObjectName("chip")
        self.rearm_button.clicked.connect(self.manual_arm)
        bar.addWidget(self.rearm_button, 0, Qt.AlignmentFlag.AlignVCenter)

        bar.addWidget(vdivider())
        mode_text = QVBoxLayout()
        mode_text.setSpacing(3)
        mode_text.addWidget(label("多人时", "rowtitle"))
        self.mode_combo = QComboBox()
        for text, value in MULTI_MODES:
            self.mode_combo.addItem(text, value)
        self.mode_combo.setToolTip(
            "多人就遮挡：两张人脸就黑屏。\n"
            "看屏幕才遮挡：两个人时只录像（按录像设置），除你之外有人看屏幕才黑屏；"
            "预览里在看屏幕的人脸下方有红色眼睛标记。")
        self.mode_combo.activated.connect(
            lambda *_: self.set_multi_mode(self.mode_combo.currentData()))
        mode_text.addWidget(self.mode_combo)
        bar.addLayout(mode_text)

        bar.addWidget(vdivider())
        guard_text = QVBoxLayout()
        guard_text.setSpacing(1)
        guard_title = QHBoxLayout()
        guard_title.setSpacing(2)
        guard_title.addWidget(label("卫兵模式", "rowtitle"))
        self.enroll_button = QPushButton("录入面孔")
        self.enroll_button.setObjectName("link")
        self.enroll_button.setToolTip("录入本人面孔：先正对摄像头，再慢慢左右转头（需先开始监测，最多 25 秒）")
        self.enroll_button.clicked.connect(self.start_enroll)
        guard_title.addWidget(self.enroll_button)
        guard_title.addStretch()
        guard_text.addLayout(guard_title)
        self.enroll_status = label("", "small", True)
        guard_text.addWidget(self.enroll_status)
        bar.addLayout(guard_text, 1)
        self.guard_toggle = Switch()
        self.guard_toggle.setToolTip("只有一个非本人独自在屏幕前时，先抓拍再录摄像头＋屏幕")
        self.guard_toggle.clicked.connect(self.on_guard_toggled)
        bar.addWidget(self.guard_toggle, 0, Qt.AlignmentFlag.AlignVCenter)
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
        rows = self._section(box, "检测与遮挡", "置信度与提示时长在下次「开始监测」时生效，其余即时生效。")
        self.duration_combo = self._combo(
            [("0.8 秒 · 灵敏", 0.8), ("1.5 秒 · 标准", 1.5), ("2.5 秒 · 稳定", 2.5)],
            lambda *_: self.save_current_settings())
        target = float(self.settings.get("confirm_seconds", 0.8))
        for index in range(self.duration_combo.count()):
            if abs(self.duration_combo.itemData(index) - target) < 1e-6:
                self.duration_combo.setCurrentIndex(index)
        self.mode_setting_combo = self._combo(
            list(MULTI_MODES),
            lambda *_: self.set_multi_mode(self.mode_setting_combo.currentData()))
        self._row(rows, "多人时",
                  "看屏幕才遮挡：两个人时只录像，除你之外有人看屏幕才黑屏（主界面底部也能随时切换）",
                  self.mode_setting_combo)
        self._row(rows, "多人持续多久后提示",
                  "两张及以上人脸（看屏幕模式下是有人看屏幕）持续这么久才遮挡", self.duration_combo)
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
        self.cover_combo = self._combo(
            [("黑屏「注意隐私」", "black"), ("伪装画面", "disguise")], self.on_cover_mode_changed)
        self._row(rows, "遮挡方式", "伪装画面看起来像在看学习资料，不会让人一眼看出你在躲", self.cover_combo)
        self.disguise_label = label("", "small", True)
        disguise_button = QToolButton()
        disguise_button.setText("更换…")
        disguise_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        disguise_menu = QMenu(disguise_button)
        disguise_menu.addAction("选择图片…", self.choose_disguise_image)
        disguise_menu.addAction("用内置的学习资料", self.use_builtin_disguise)
        disguise_menu.addAction("预览遮挡效果", self.preview_cover)
        disguise_button.setMenu(disguise_menu)
        self._row(rows, "伪装图片", control=disguise_button, hint_label=self.disguise_label)
        self.near_combo = self._combo(list(NEAR_FACE_PRESETS), self.on_near_changed)
        self._row(rows, "只算靠近的人脸",
                  "太远的人不算（预览里画灰框）；距离按笔记本摄像头估算，可在预览里看灰框调整",
                  self.near_combo)
        self.hotkey_status = label("", "small", True)
        self.hotkey_combo = self._combo(
            [(text, name) for name, (text, _, _) in macos.HOTKEYS.items()], self.on_hotkey_changed, 120)
        self._row(rows, "一键遮挡快捷键", control=self.hotkey_combo, hint_label=self.hotkey_status)
        QTimer.singleShot(0, self.apply_hotkey)
        self.mute_toggle = Switch()
        self.mute_toggle.clicked.connect(self.on_mute_toggled)
        self._row(rows, "遮挡时静音",
                  "遮挡期间把 Mac 静音（如 iPhone 镜像里的视频声音），恢复后放回；原本就静音则不动",
                  self.mute_toggle)
        self.hide_mirroring_toggle = Switch()
        self.hide_mirroring_toggle.clicked.connect(self.on_hide_mirroring_toggled)
        self._row(rows, "遮挡时收起 iPhone 镜像",
                  "遮挡时把 iPhone 镜像窗口藏起来，恢复后放回并回到它，可以接着看",
                  self.hide_mirroring_toggle)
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
        self._row(rows, "录像时同时录音", "麦克风，保存为同一文件夹的 audio.wav；首次会弹出 macOS 麦克风授权",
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
                             "屏幕铺满、摄像头在右下角，按录制时间对齐录音；检查无误后原文件移入废纸篓"
                             "（可还原；网络位置没有废纸篓，原文件保留）。")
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

        # --- someone else using the Mac ---
        rows = self._section(
            box, "防动电脑",
            "确定不是你的人在用键盘或触控板约 4 秒：先截屏和拍照发到你的邮箱，再让电脑休眠。"
            "全程没有任何提示。再打开电脑时会先发一封邮件，20 秒内认出是你就照常使用，否则再次休眠。")
        self.intruder_toggle = Switch()
        self.intruder_toggle.clicked.connect(self.on_intruder_toggled)
        self._row(rows, "有人动电脑时发邮件并休眠",
                  "只认正脸认出来的陌生人；侧脸、看不清、你也在的时候都不算，不会把你自己关掉。"
                  "打开后，重启或唤醒时如果隐私卫士没在运行，处在「动过电脑」状态就会在后台把它启动起来"
                  "（和「开机自动启动」共用一个启动项）",
                  self.intruder_toggle)
        self.mail_to_edit = QLineEdit(self.mail_to)
        self.mail_to_edit.setPlaceholderText("你的邮箱")
        self.mail_to_edit.setFixedWidth(240)
        self.mail_to_edit.editingFinished.connect(self.on_mail_fields_changed)
        self._row(rows, "收件邮箱", "照片和截屏发到这里", self.mail_to_edit)
        self.mail_from_edit = QLineEdit(self.mail_from)
        self.mail_from_edit.setPlaceholderText("例如 123456@qq.com")
        self.mail_from_edit.setFixedWidth(240)
        self.mail_from_edit.editingFinished.connect(self.on_mail_fields_changed)
        self._row(rows, "发件邮箱",
                  "用来发信的邮箱，可以和收件邮箱相同；国内建议 QQ 或 163 邮箱（Gmail 要开代理才发得出去）",
                  self.mail_from_edit)
        mail_buttons = QWidget()
        mail_line = QHBoxLayout(mail_buttons)
        mail_line.setContentsMargins(0, 0, 0, 0)
        mail_line.setSpacing(8)
        code_button = QPushButton("设置授权码…")
        code_button.clicked.connect(self.set_mail_password)
        test_button = QPushButton("发测试邮件")
        test_button.clicked.connect(self.send_test_mail)
        self.release_button = QPushButton("解除")
        self.release_button.setToolTip("结束「动过电脑」状态（设置了二级密码时要输入）")
        self.release_button.clicked.connect(self.release_lockdown)
        for button in (code_button, test_button, self.release_button):
            mail_line.addWidget(button)
        self.mail_status = label("", "small", True)
        self._row(rows, "授权码和状态", control=mail_buttons, hint_label=self.mail_status)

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
        rows = self._section(box, "启动")
        self.autostart_toggle = Switch()
        self.autostart_toggle.setChecked(self.autostart)
        self.autostart_toggle.clicked.connect(self.on_autostart_toggled)
        self._row(rows, "开机自动启动",
                  "登录后在后台启动（不弹窗口，点程序坞图标打开）；电脑休眠唤醒时如果隐私卫士没在运行，也会启动它",
                  self.autostart_toggle)
        self.auto_monitor_toggle = Switch()
        self.auto_monitor_toggle.setChecked(self.auto_monitor)
        self.auto_monitor_toggle.clicked.connect(self.on_auto_monitor_toggled)
        self._row(rows, "打开软件就开始监测",
                  "启动后自动连接摄像头开始监测，不用再点「开始监测」（摄像头灯会亮）",
                  self.auto_monitor_toggle)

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

        if sys.platform == "darwin":
            rows = self._section(box, "macOS 权限",
                                 "在「系统设置 → 隐私与安全性」里授权；没有录屏权限时，录屏和截屏会跳过，摄像头录像不受影响。")
            self.perm_labels = {}
            for key, title in (("camera", "摄像头"), ("mic", "麦克风（录音时需要）"),
                               ("screen", "录屏与系统录音（录屏、截屏时需要）")):
                status = label("", "small", True)
                button = QPushButton("打开系统设置")
                button.clicked.connect(lambda _=False, k=key: self.open_permission(k))
                self._row(rows, title, control=button, hint_label=status)
                self.perm_labels[key] = status
            self.refresh_permissions()

        rows = self._section(box, "外观")
        self.theme_combo = self._combo(
            [(palette["label"], name) for name, palette in THEMES.items()], self.on_theme_changed)
        self.theme_combo.setCurrentIndex(max(0, self.theme_combo.findData(current_theme())))
        self._row(rows, "配色", "即时生效；黑屏提示始终为纯黑", self.theme_combo)
        holder = QWidget()
        swatch_row = QHBoxLayout(holder)
        swatch_row.setContentsMargins(0, 0, 0, 0)
        swatch_row.setSpacing(2)
        self.accent_group = QButtonGroup(self)
        self.accent_group.setExclusive(True)
        self.accent_swatches = [Swatch("", "跟随配色（默认）")]
        self.accent_swatches += [Swatch(color, name) for name, color in ACCENT_PRESETS]
        self.custom_swatch = Swatch(None, "自定义颜色…")
        for swatch in self.accent_swatches + [self.custom_swatch]:
            self.accent_group.addButton(swatch)
            swatch_row.addWidget(swatch)
        for swatch in self.accent_swatches:
            swatch.clicked.connect(lambda _=False, c=swatch.color: self.set_accent_color(c))
        self.custom_swatch.clicked.connect(self.choose_accent_color)
        self.accent_hint = label("", "small", True)
        self._row(rows, "主题色", control=holder, hint_label=self.accent_hint)
        self.refresh_accent_ui()
        box.addStretch()
        return page

    def set_accent_color(self, color):
        set_accent(color)
        self.apply_theme()
        self.refresh_accent_ui()
        self.save_current_settings()

    def choose_accent_color(self):
        start = QColor(current_accent() or theme()["accent"])
        color = QColorDialog.getColor(start, self, "选一个主题色")
        if color.isValid():
            self.set_accent_color(color.name())
        else:
            self.refresh_accent_ui()  # cancelled: put the ring back

    def refresh_accent_ui(self):
        if not hasattr(self, "accent_swatches"):
            return
        accent = current_accent()
        match = next((sw for sw in self.accent_swatches if sw.color == accent), None)
        custom = match is None
        self.custom_swatch.color = accent if custom else None
        self.custom_swatch.setToolTip(f"自定义：{accent}（点击换一个）" if custom else "自定义颜色…")
        (self.custom_swatch if custom else match).setChecked(True)
        name = dict((c, n) for n, c in ACCENT_PRESETS).get(accent)
        self.accent_hint.setText(
            "按钮、开关、链接和选中项的颜色，即时生效" if not accent else
            f"当前：{name or '自定义 ' + accent}，即时生效；最左边是跟随配色")
        for swatch in self.accent_swatches + [self.custom_swatch]:
            swatch.update()

    def build_help(self):
        page = QWidget()
        box = QVBoxLayout(page)
        box.setContentsMargins(34, 32, 34, 32)
        box.setSpacing(18)
        box.addWidget(label("使用说明", "heading"))
        for title, text in [
            ("01  开始监测", "选择摄像头并点击「开始监测」。确认摄像头面向使用者及身后的环境；首次使用 macOS 会询问是否允许访问摄像头，请点「允许」。"),
            ("02  两人触发全屏黑屏", "检测到两张或更多人脸并持续设定时长后，所有屏幕立即变为纯黑并显示「注意隐私」，不显示人数或任何画面内容。"),
            ("03  退出黑屏与布防", "已录入本人面孔时，其他人离开、画面中只剩被识别为本人的一人并持续约 1.5 秒后，黑屏自动关闭并保持布防（可在「录像与设置」关闭此功能）；只剩陌生人或无人时黑屏保持。也可手动：按 Esc 为撤防，之后需手动点击「重新布防」才会再次生效；按其他任意键为暂离，经设定时间（默认 60 秒，可调）后自动重新布防。"),
            ("04  无感录像", "在「录像与设置」把「检测到两人时自动录像」设为「仅摄像头」或「摄像头＋屏幕」，多人出现时自动录像。录像不在桌面显示任何提示，文件带时间戳并仅保存在本机。也可用「手动录像」随时开始。"),
            ("05  卫兵模式", "开始监测后点「卫兵模式」旁的「录入面孔」建立本人模板，再打开卫兵模式开关。当画面中只有一个非本人独自在屏幕前时（无人值守），先拍一张摄像头照片并截屏，再开始录制摄像头与屏幕，用于离开时取证。"),
            ("06  录音与抓拍", "在「录像与设置」页可开启录像时同时录音（audio.wav，与视频同一文件夹）；录像结束后可自动把摄像头、屏幕和录音合成一个「合成.mp4」（画中画）。两人时自动抓拍可选「仅摄像头照片」或「照片＋截屏」，截屏在黑屏出现前完成。也可点「立即抓拍」手动抓拍（总是包含截屏）。"),
            ("07  录像何时停止", "两人录像在人数少于两人持续设定秒数后停止，卫兵录像在独自陌生人消失持续设定秒数后停止，手动录像需再次点击（或设定自动停止时间）。可设「单段最长录像」在超时后自动分段，避免单个文件过大。以上均在「录像与设置」页调节。"),
            ("08  保存位置", "录像与抓拍分开存放，均可在「录像与设置」页更改，两个文件夹必须不同。默认位于用户目录下 PrivacyGuard\\recordings 与 PrivacyGuard\\snapshots。"),
            ("09  二级密码与一键清理", "在「录像与设置」页可设置二级密码。设置后：更改/查看保存路径、打开文件夹、重新录入本人、关闭卫兵模式都需要密码；路径正常状态下隐藏，点「显示路径」并验证后才显示。「一键清理」会永久删除全部录像与截图，需要密码＋人脸验证（须先开始监测、已录入本人）。此为应用内保护，不能阻止直接访问磁盘文件的人。"),
            ("10  后台与退出", "点「收起」可继续后台运行。要叫回窗口：点程序坞里的隐私卫士图标、再打开一次本程序，或点屏幕顶部菜单栏里的隐私卫士图标（菜单里还能停止监测或退出）。有刘海的 Mac 或装了 Ice / Bartender 时，菜单栏图标可能被藏起来，用程序坞图标就行。"),
            ("11  一键遮挡与伪装", "在任何程序里按快捷键（默认 ⌃⌘B）立刻遮挡屏幕，再按一次或按任意键恢复，不开监测也能用。「录像与设置」里可把遮挡方式改成「伪装画面」：显示一页学习资料（或你自己选的截图），看起来像在学习；还可以设置遮挡时静音、收起 iPhone 镜像，以及只算靠近的人脸（太远的人不触发）。"),
            ("12  看屏幕才遮挡", "主界面底部「多人时」可在「多人就遮挡」和「看屏幕才遮挡」之间随时切换（菜单栏图标里也能切）。看屏幕才遮挡：两个人时只录像，除你之外有人看屏幕（按头的朝向和眼珠位置判断，视线离摄像头约 18° 以内）持续设定时长才遮挡；疑罪从有：看不清眼睛、拿不准的都当在看，只有头明显转开或低头才不算。那人不看了约 1.5 秒自动关闭，再看再遮挡。预览里在看屏幕的人脸下方有红色眼睛标记。录入过面孔按人脸认你，否则把离屏幕最近的那个人当成你。"),
            ("13  防动电脑", "在「录像与设置 → 防动电脑」填好收件邮箱、发件邮箱并设置授权码后打开开关（需已录入本人面孔）。确定不是你的人在用键盘或触控板约 4 秒，会先截屏和拍照、悄悄发邮件给你，再让电脑休眠，全程没有任何提示。之后再打开电脑，会先发一封「电脑被打开了」的邮件，20 秒内认出是你就照常使用，否则再次休眠；连续 3 次没认出你就停止自动休眠（防止光线不好把你自己锁在外面）。邮件发不出去会存着，联网后自动补发。"),
            ("14  开机自启与自动监测", "「录像与设置 → 启动」里有两个开关，默认都关：开机自动启动（登录后在后台启动，不弹窗口，点程序坞图标打开；电脑休眠唤醒时如果隐私卫士没在运行也会启动它）；打开软件就开始监测（启动后自动连接摄像头）。两个一起开，就是开机和唤醒后自动开始监测。"),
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
        self.refresh_accent_ui()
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
        if self.mini is not None:
            self.mini.apply_theme()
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
        menu.addAction("小窗模式", self.enter_mini_mode)
        self.gaze_action = menu.addAction("有人看屏幕才遮挡")
        self.gaze_action.setCheckable(True)
        self.gaze_action.setChecked(self.multi_mode == "gaze")
        self.gaze_action.triggered.connect(
            lambda on: self.set_multi_mode("gaze" if on else "cover"))
        menu.addAction("停止监测", self.stop_monitoring)
        menu.addSeparator()
        menu.addAction("退出", self.close)
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(lambda reason: self.restore() if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick) else None)
        self.tray.show()

    def hide_to_tray(self):
        if self.tray:
            self.hide()

    def quiet_start(self, seconds=5.0):
        """Started in the background: ignore start-up activation for a moment."""
        self._quiet_until = time.monotonic() + seconds

    def on_app_state(self, state):
        """Dock icon clicked or the app opened again: bring the window back.

        macOS reports a reopen (Dock click, double-clicking the app, Spotlight)
        as the app becoming active, even when it already is. The menu bar icon
        can be hidden behind the notch or by a menu bar manager (Ice,
        Bartender), so this is the way back from 收起. Mini mode, a cover and
        quitting are left alone.
        """
        if state != Qt.ApplicationState.ApplicationActive:
            return
        if time.monotonic() < self._quiet_until:
            return  # started at login / wake: macOS activating the new app is not a Dock click
        if getattr(self, "closing", False) or self.overlays or self.mini_showing():
            return
        if self.isVisible() and not self.isMinimized():
            return
        self.restore()

    def restore(self):
        if self.mini_showing():
            self.mini.remember()
            self.mini.hide()
        self.showNormal()
        self.raise_()
        self.activateWindow()

    # ---- mini mode --------------------------------------------------------
    def enter_mini_mode(self):
        """Swap the main window for the small floating preview."""
        if self.mini is None:
            self.mini = MiniWindow(self)
        self.sync_mini()
        if not self.mini.isVisible():
            self.mini.place()
        self.mini.present()
        self.hide()

    def exit_mini_mode(self):
        self.restore()
        storage.save_settings(self.settings)

    def mini_showing(self):
        return self.mini is not None and self.mini.isVisible()

    def sync_mini(self):
        if self.mini is not None:
            self.mini.sync()

    def set_preview_idle(self, message=None):
        if message is None:
            self.camera_view.set_idle()
        else:
            self.camera_view.set_idle(message)
        if self.mini is not None and self.mini.preview_on:
            self.mini.view.set_idle(message or MiniWindow.IDLE)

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
            "mute_on_blackout": bool(self.mute_on_blackout),
            "cover_mode": self.cover_mode,
            "multi_mode": self.multi_mode,
            "intruder_enabled": bool(self.intruder_enabled),
            "autostart": bool(self.autostart),
            "auto_monitor": bool(self.auto_monitor),
            "mail_to": self.mail_to,
            "mail_from": self.mail_from,
            "smtp_host": self.smtp_host,
            "smtp_port": int(self.smtp_port),
            "lockdown_pending": bool(self.lockdown_pending),
            "lockdown_sleeps": int(self.lockdown_sleeps),
            "disguise_image": self.disguise_image,
            "near_face_ratio": float(self.near_face_ratio),
            "hide_mirroring": bool(self.hide_mirroring),
            "hotkey": self.hotkey_name,
            "guard_snapshot": bool(self.guard_snapshot),
            "auto_merge": bool(self.auto_merge),
            "theme": current_theme(),
            "accent_color": current_accent(),
        })
        storage.save_settings(self.settings)

    # ---- monitoring lifecycle --------------------------------------------
    def toggle_monitoring(self):
        if self.worker is not None or self.reconnecting:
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
        self.set_preview_idle("正在连接摄像头…")
        recognizer_path = SFACE_MODEL if SFACE_MODEL.is_file() else None
        self.worker = CameraWorker(
            int(self.camera_combo.currentData()), MODEL, self.confidence.value(), recognizer_path
        )
        self.worker.set_guard(self.recognition_wanted(), self.owner_features, OWNER_MATCH_THRESHOLD)
        self.worker.set_min_face_ratio(self.near_face_ratio)
        self.last_peek = None
        self.latest_peekers = 0
        self.worker.set_gaze(self.multi_mode == "gaze")
        self.worker.gaze.connect(self.on_gaze)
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
        if self.reconnecting:  # the camera is back
            self.reconnecting = False
            self.reconnect_attempt = 0
        self.latest_count = count
        self.count_label.setText(str(count))
        if image is not None:
            if self.mini_showing() and self.mini.preview_on:
                self.mini.view.set_image(image)
            if self.isVisible():
                self.camera_view.set_image(image)
        self.sync_mini()
        setter = getattr(self.worker, "set_preview", None)
        if setter is not None:
            setter(self.preview_on_screen())
        if self.intruder.phase == VERIFY and not self._intruding:
            if self._unlock_mail_due:
                self._unlock_mail_due = False
                self.capture_and_mail("电脑被打开了",
                                      "上次有人动过电脑后自动休眠了，现在电脑又被打开。"
                                      f"如果 {int(self.intruder.grace)} 秒内认出是你，就不会再休眠。")
            if self.intruder.frame(timestamp):
                self.lockdown_grace_over()
        gaze_mode = self.multi_mode == "gaze"
        peeking = gaze_mode and self.peeking_at(timestamp)
        # Look mode: only "someone else is looking" counts as an incident.
        incident_count = (2 if peeking else min(count, 1)) if gaze_mode else count
        should_alert = self.policy.update(incident_count, timestamp)
        if should_alert:
            if self.snapshot_2p:
                # Before the blackout opens, so the screenshot shows the real screen.
                self.take_snapshot("偷看" if gaze_mode else "多人")
            if self.arm.armed:
                self.show_alert(count)
            else:
                # Disarmed or snoozed: acknowledge silently, no blackout shown.
                self.policy.dismiss()
        elif (self.overlays and not self.overlay_is_test and self.auto_close_owner
              and (self.owner_features or gaze_mode)):
            if gaze_mode:
                # Nobody else is looking any more (and you are still there).
                safe = not peeking and (self.owner_present is True
                                        if self.owner_features else count >= 1)
            else:
                # The other person left and the one at the screen is the owner.
                safe = count == 1 and self.owner_present is True
            # Close the blackout once that holds steadily.
            if self.owner_clear_trigger.update(safe, timestamp):
                self.auto_close_blackout()
        if self.auto_record_2p:
            self.record_2p_trigger.update(count >= 2, timestamp)
        self.update_recording()
        self.refresh_status_text()

    def on_gaze(self, peekers, lookers, timestamp):
        """Worker report for one frame (sent just before its ``frame_ready``)."""
        if not self.active or time.monotonic() - timestamp > 1.0:
            return
        self.latest_peekers = int(peekers)
        if peekers > 0:
            self.last_peek = timestamp

    def peeking_at(self, timestamp):
        """Someone other than the owner looked at the screen just now."""
        return (self.last_peek is not None
                and 0.0 <= timestamp - self.last_peek <= LOOK_HOLD_SECONDS)

    def set_multi_mode(self, mode):
        """Switch what two or more faces do; works while monitoring."""
        if mode not in ("cover", "gaze"):
            return
        changed = mode != self.multi_mode
        self.multi_mode = mode
        if self.worker is not None:
            setter = getattr(self.worker, "set_gaze", None)
            if setter is not None:
                setter(mode == "gaze")
        if changed:
            self.last_peek = None
            self.latest_peekers = 0
            self.owner_clear_trigger.reset()
            if not self.overlays:
                # Count the current scene afresh under the new rule.
                self.policy.reset()
        self.save_current_settings()
        self.refresh_multi_mode_ui()
        self.refresh_arm_status()
        self.refresh_status_text()

    def refresh_multi_mode_ui(self):
        for combo in (getattr(self, "mode_combo", None), getattr(self, "mode_setting_combo", None)):
            if combo is not None:
                combo.setCurrentIndex(max(0, combo.findData(self.multi_mode)))
        if self.gaze_action is not None:
            self.gaze_action.setChecked(self.multi_mode == "gaze")

    def preview_on_screen(self):
        """Is the live preview visible to anyone right now?"""
        if self.overlays:
            return False  # the cover hides it
        if self.mini_showing() and self.mini.preview_on:
            return macos.window_on_screen(self.mini) if _native_mac() else True
        if not self.isVisible() or self.isMinimized() or self.pages.currentIndex() != 0:
            return False
        if _native_mac():
            return macos.window_on_screen(self)
        return True

    def on_analysis(self, owner_present, stranger_alone, timestamp):
        if not self.active or time.monotonic() - timestamp > 1.0:
            return
        self.owner_present = owner_present
        if self.intruder_enabled and self.owner_features and not self._intruding:
            if self.intruder.phase == VERIFY and owner_present is True:
                self.end_lockdown()  # it's you: one sure match is enough
            elif self.intruder.check(owner_present, stranger_alone, self.input_age_fn(), timestamp):
                self.intrude("有人在用你的电脑", "检测到不是你的人正在用键盘或触控板。")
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
        if self.multi_mode == "gaze":
            # Nobody is looking now, so the next look is a new incident: cover
            # again as soon as it holds, not only after 3 s of looking away.
            self.policy.reset()
            self.last_peek = None

    @staticmethod
    def enroll_bucket(yaw):
        """Which ENROLL_PLAN bucket a sample with this head turn belongs to."""
        if yaw is None or abs(yaw) <= ENROLL_FRONT_YAW:
            return "front"
        if abs(yaw) > ENROLL_MAX_YAW:
            return None
        return "left" if yaw < 0 else "right"

    def on_owner_sample(self, sample):
        if not self.enrolling or sample is None:
            return
        feature, yaw = sample if isinstance(sample, tuple) else (sample, None)
        if feature is None:
            return
        bucket = self.enroll_bucket(yaw)
        plan = {key: count for key, _, count in ENROLL_PLAN}
        if yaw is None:
            # No landmarks to tell the angle: fill whatever is still missing.
            bucket = next((key for key, _, count in ENROLL_PLAN
                           if len(self.enroll_buckets[key]) < count), None)
        if bucket is None or len(self.enroll_buckets[bucket]) >= plan[bucket]:
            return
        self.enroll_buckets[bucket].append(np.asarray(feature, dtype=np.float32).reshape(1, -1))
        self.enroll_samples = [f for key, _, _ in ENROLL_PLAN for f in self.enroll_buckets[key]]
        self.enroll_status.setText(self.enroll_progress_text())
        if len(self.enroll_samples) >= ENROLL_TARGET:
            self.finish_enroll()

    def enroll_progress_text(self):
        done = {key: len(self.enroll_buckets[key]) for key, _, _ in ENROLL_PLAN}
        counts = " · ".join(f"{name} {done[key]}/{count}" for key, name, count in ENROLL_PLAN)
        front = ENROLL_PLAN[0][2]
        if done["front"] < front:
            step = "请正对摄像头"
        else:
            step = "现在慢慢把头转向左边，再转向右边（像左右看一眼）"
        return f"正在录入本人面孔…{step}。{counts}"

    # Waits between automatic reconnects: about 1.5 minutes in all.
    RECONNECT_DELAYS = (2, 3, 5, 10, 10, 10, 10, 10, 10, 10)

    def on_error(self, message):
        if (self.worker is not None and getattr(self.worker, "recoverable", False)
                and not self.closing and self.reconnect_attempt < len(self.RECONNECT_DELAYS)):
            self.begin_reconnect(message)
            return
        self.reconnecting = False
        self.reconnect_attempt = 0
        self.reconnect_timer.stop()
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
        self.set_preview_idle(message)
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

    def begin_reconnect(self, message):
        """Camera lost: release it quietly and try again shortly (no pop-up)."""
        delay = self.RECONNECT_DELAYS[self.reconnect_attempt]
        self.reconnect_attempt += 1
        self.reconnecting = True
        self.active = False
        self.policy.reset()
        self.record_2p_trigger.reset()
        self.guard_trigger.reset()
        self.rec.stop()
        self.manual_recording = False
        self.dismiss_alert(mark_incident=False)
        self.count_label.setText("—")
        self.status_label.setText("正在重连")
        self.status_hint.setText(
            f"摄像头暂时没有画面（可能刚唤醒或被占用），{delay} 秒后自动重连"
            f" · 第 {self.reconnect_attempt}/{len(self.RECONNECT_DELAYS)} 次")
        self.status_hint.setToolTip(message)
        self.set_preview_idle("摄像头断开了，正在自动重连…")
        if self.tray:
            self.tray.setToolTip("隐私卫士 · 正在重连摄像头")
        self.start_button.setText("停止监测")
        self.start_button.setEnabled(True)
        self._reconnect_delay = delay
        if self.worker is not None:
            self.worker.stop()  # on_worker_finished starts the countdown
        else:
            self.reconnect_timer.start(delay * 1000)

    def retry_camera(self):
        if self.reconnecting and self.worker is None and not self.closing:
            self.start_monitoring()

    def stop_monitoring(self):
        was_waiting = self.reconnecting and self.worker is None
        self.reconnecting = False
        self.reconnect_attempt = 0
        self.reconnect_timer.stop()
        if was_waiting:  # between reconnect attempts: nothing is running
            self.error_message = ""
            self.on_worker_finished()
            return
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
        if self.reconnecting and not self.closing:
            self.reconnect_timer.start(int(getattr(self, "_reconnect_delay", 2) * 1000))
            self.start_button.setText("停止监测")
            self.start_button.setEnabled(True)
            self.refresh_security_ui()
            return
        self.set_controls(False)
        self.start_button.setText("重新开始" if self.error_message else "开始监测")
        self.start_button.setEnabled(True)
        self.count_label.setText("—")
        if not self.error_message:
            self.status_label.setText("已停止")
            self.status_hint.setText("摄像头已释放")
            self.set_preview_idle()
        if self.tray:
            self.tray.setToolTip("隐私卫士 · 已停止" if not self.error_message else "隐私卫士 · 监测不可用")
        self.refresh_security_ui()
        if self.closing:
            self.close()

    # ---- blackout overlay -------------------------------------------------
    def show_alert(self, count, is_test=False):
        already_covered = bool(self.overlays)
        if already_covered and is_test:
            for overlay in self.overlays:
                overlay.present()  # raise again, never activating the app
            return
        # A real alert while a cover is already up (e.g. the shortcut cover)
        # keeps that cover, so iPhone Mirroring does not flash back in view,
        # but is counted and makes keys snooze / disarm as usual.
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
        if already_covered:
            for overlay in self.overlays:
                overlay.present()
            return
        if self.app_hider is not None:
            self.app_hider.remember_front()  # before the cover takes focus
        for screen in QApplication.screens():
            self.add_overlay(screen)
        if self.overlays:
            self.overlays[0].present()
            if self.mute_on_blackout and self.system_mute is not None:
                self.system_mute.mute()
            if self.hide_mirroring and self.app_hider is not None:
                self.app_hider.hide()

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
            if self.overlays and self.mute_on_blackout and self.system_mute is not None:
                self.system_mute.mute()
            if self.overlays and self.hide_mirroring and self.app_hider is not None:
                self.app_hider.hide()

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

    # How long the cover stays up after iPhone Mirroring is put back, so Stage
    # Manager's window-switch animation happens behind it, not in view.
    RESTORE_SETTLE_MS = 700

    def dismiss_alert(self, mark_incident=True):
        if mark_incident and not self.overlay_is_test:
            self.policy.dismiss()
        overlays, self.overlays = self.overlays, []
        self.overlay_is_test = False
        moved = False
        if overlays and self.app_hider is not None:
            # Unhide iPhone Mirroring and refocus the video first, still covered.
            moved = bool(self.app_hider.restore())
        for overlay in overlays:
            overlay.retire()
            if moved:
                QTimer.singleShot(self.RESTORE_SETTLE_MS, overlay.discard)
            else:
                overlay.discard()
        if overlays and self.system_mute is not None:
            self.system_mute.unmute()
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
                image = (self.screen_grab_fn or grab_screen)()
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
        waiting = self._evidence.pop(Path(path), None)
        if waiting is not None:
            files, done = waiting
            done(([Path(path)] if ok else []) + files)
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
                "合成成功后，各段原文件会移入废纸篓。"):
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

    def refresh_permissions(self):
        labels = getattr(self, "perm_labels", None)
        if not labels:
            return
        text = {"authorized": "已允许", "denied": "已拒绝，请到系统设置中打开",
                "restricted": "被限制（家长控制或公司管理）", "undetermined": "尚未询问，首次使用时会弹出授权"}
        labels["camera"].setText(text[macos.media_status("camera")])
        labels["mic"].setText(text[macos.media_status("mic")])
        labels["screen"].setText("已允许" if macos.screen_capture_allowed()
                                 else "未允许：点右侧按钮，在列表里打开隐私卫士，然后重启本程序")

    def open_permission(self, key):
        if key == "screen" and not macos.screen_capture_allowed():
            macos.request_screen_capture()  # adds the app to the list (system prompt)
        macos.open_privacy_settings(key)

    def toggle_cover(self):
        """Global shortcut: cover now (works even when not monitoring); again to uncover."""
        if self.overlays:
            self.handle_blackout_key(Qt.Key.Key_Space)
        else:
            self.show_alert(0, is_test=True)

    def cover_pixmap(self, width, height):
        if self.disguise_image:
            pix = QPixmap(self.disguise_image)
            if not pix.isNull():
                return pix
        return draw_study_page(width, height)

    def on_cover_mode_changed(self, *_):
        self.cover_mode = self.cover_combo.currentData()
        self.refresh_disguise_label()
        self.save_current_settings()

    def choose_disguise_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择伪装图片（建议用一张学习/工作界面的截图）", str(Path.home()),
            "图片 (*.png *.jpg *.jpeg *.heic *.bmp)")
        if not path:
            return
        if QPixmap(path).isNull():
            self.disguise_label.setText("这张图片打不开，请换一张 PNG 或 JPG")
            return
        self.disguise_image = path
        self.refresh_disguise_label()
        self.save_current_settings()

    def use_builtin_disguise(self):
        self.disguise_image = ""
        self.refresh_disguise_label()
        self.save_current_settings()

    def preview_cover(self):
        self.show_alert(0, is_test=True)

    def refresh_disguise_label(self):
        if not hasattr(self, "disguise_label"):
            return
        if self.disguise_image and not QPixmap(self.disguise_image).isNull():
            text = f"当前：{Path(self.disguise_image).name}"
        elif self.disguise_image:
            text = "原来选的图片找不到了，暂用内置的高数讲义"
        else:
            text = "当前：内置的「高等数学讲义」页面；可换成你自己的截图"
        if self.cover_mode != "disguise":
            text += "（遮挡方式选「伪装画面」后生效）"
        self.disguise_label.setText(text)

    def on_near_changed(self, *_):
        self.near_face_ratio = float(self.near_combo.currentData())
        if self.worker is not None:
            self.worker.set_min_face_ratio(self.near_face_ratio)
        self.save_current_settings()

    def on_hide_mirroring_toggled(self):
        self.hide_mirroring = self.hide_mirroring_toggle.isChecked()
        self.save_current_settings()

    def on_hotkey_changed(self, *_):
        self.hotkey_name = self.hotkey_combo.currentData()
        self.apply_hotkey()
        self.save_current_settings()

    def apply_hotkey(self):
        label_text = macos.HOTKEYS[self.hotkey_name][0]
        if self.hotkey is None:
            message = "仅在 macOS 上可用" if sys.platform != "darwin" else ""
            if _native_mac():
                message = "快捷键组件加载失败"
        else:
            message = self.hotkey.set(self.hotkey_name)
        if not hasattr(self, "hotkey_status"):
            return
        if message:
            self.hotkey_status.setText(message)
        elif self.hotkey_name == "off":
            self.hotkey_status.setText("已关闭")
        else:
            self.hotkey_status.setText(f"在任何程序里按 {label_text} 立刻遮挡，再按一次（或任意键）恢复；不监测时也能用")

    def on_mute_toggled(self):
        self.mute_on_blackout = self.mute_toggle.isChecked()
        if not self.mute_on_blackout and self.system_mute is not None:
            self.system_mute.unmute()
        self.save_current_settings()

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
        self.enroll_buckets = {key: [] for key, _, _ in ENROLL_PLAN}
        self.worker.set_enrolling(True)
        self.enroll_status.setText(self.enroll_progress_text())
        self.enroll_button.setEnabled(False)
        self.enroll_timer.start(ENROLL_SECONDS * 1000)

    def finish_enroll(self):
        if not self.enrolling:
            return
        self.enrolling = False
        self.enroll_timer.stop()
        if self.worker is not None:
            self.worker.set_enrolling(False)
        buckets = getattr(self, "enroll_buckets", {}) or {}
        front = len(buckets.get("front", []))
        sides = sum(len(buckets.get(key, [])) for key in ("left", "right"))
        if front >= ENROLL_MIN_FRONT:
            self.owner_features = self.enroll_samples[-ENROLL_TARGET:]
            storage.save_owner(self.owner_features)
            if self.worker is not None:
                self.worker.set_guard(self.recognition_wanted(), self.owner_features, OWNER_MATCH_THRESHOLD)
            text = f"本人面孔已录入（{len(self.owner_features)} 张特征，其中侧脸 {sides} 张）。"
            missing = [name for key, name, count in ENROLL_PLAN[1:] if len(buckets.get(key, [])) < count]
            if missing:
                text += f"{'、'.join(missing)}的侧脸没录够，侧着时可能显示黄框（看不清，不会当成陌生人），可以重新录入补上。"
            self.enroll_status.setText(text)
        else:
            self.enroll_status.setText("录入失败：未能稳定检测到正脸，请在光线良好处重试。")
        self.enroll_samples = []
        self.enroll_buckets = {key: [] for key, _, _ in ENROLL_PLAN}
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
            self.worker.set_guard(self.recognition_wanted(), self.owner_features, OWNER_MATCH_THRESHOLD)
        if not want:
            self.guard_trigger.reset()
            self.update_recording()
        self.save_current_settings()
        self.refresh_security_ui()

    # ---- 防动电脑: mail evidence and sleep ----------------------------------
    def recognition_wanted(self):
        """Owner recognition runs for guard mode and for 防动电脑."""
        return bool(self.guard_enabled or self.intruder_enabled)

    def mail_ready(self):
        return mailer.valid_address(self.mail_to) and mailer.valid_address(self.mail_from)

    def mail_password(self):
        if self._mail_password is None and self.keychain is not None and self.mail_from:
            try:
                self._mail_password = self.keychain.load_password(self.mail_from) or None
            except Exception:
                self._mail_password = None
        return self._mail_password or ""

    def outbox_dir(self):
        return storage.DATA_DIR / "outbox"

    def capture_evidence(self, reason, done):
        """Screenshot now, camera photo from the next frame; ``done(files)``.

        Never asks for anything: no screen permission means no screenshot.
        """
        camera_path, screen_path = storage.snapshot_paths(reason, self.snapshots_base())
        files = []
        try:
            image = (self.screen_grab_fn or grab_screen)()
        except Exception:
            image = None
        if image is not None:
            try:
                if save_image(screen_path, image, "SCREEN"):
                    files.append(screen_path)
            except Exception:
                pass
        if self.worker is not None and self.active:
            key = Path(camera_path)
            self._evidence[key] = (files, done)
            self.worker.request_snapshot(camera_path, "CAM")

            def give_up():
                if self._evidence.pop(key, None) is not None:
                    done(files)  # no photo in 3 s: mail what we have
            QTimer.singleShot(3000, give_up)
        else:
            done(files)

    def send_mail(self, subject, body, files, then=None, queue=True):
        """Send in the background; failures go to the outbox. No UI at all."""
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if not self.mail_ready():
            self.mail_bridge.done.emit(False, "没有设置邮箱，这封没发", then)
            return
        message = mailer.build_message(
            self.mail_from, self.mail_to, f"隐私卫士：{subject}（{stamp}）",
            f"{body}\n\n时间：{stamp}\n附件：摄像头照片和截屏（有权限时）。\n\n—— 隐私卫士自动发送", files)
        password, host, port, outbox = self.mail_password(), self.smtp_host, self.smtp_port, self.outbox_dir()
        sender, send = self.mail_from, self.send_fn

        def job():
            try:
                send(message, sender, password, host, port)
                self.mail_bridge.done.emit(True, "", then)
            except Exception as exc:
                note = str(exc) or type(exc).__name__
                if queue:
                    try:
                        mailer.queue_message(message, outbox)
                        note += "（已存着，联网后自动补发）"
                    except Exception:
                        pass
                self.mail_bridge.done.emit(False, note, then)
        threading.Thread(target=job, name="mail-sender", daemon=True).start()

    def on_mail_done(self, sent, message, then):
        stamp = datetime.now().strftime("%H:%M:%S")
        self.mail_note = f"{stamp} 邮件已发出" if sent else f"{stamp} 没发出去：{message}"
        self.refresh_mail_status()
        if then is not None:
            then(sent)

    def capture_and_mail(self, subject, body, then=None):
        self.capture_evidence(subject, lambda files: self.send_mail(subject, body, files, then))

    def intrude(self, subject, body, count_sleep=False):
        """Someone else is using the Mac: evidence by mail, then sleep."""
        if self._intruding:
            return
        self._intruding = True
        self.lockdown_pending = True
        if count_sleep:
            self.lockdown_sleeps += 1
        self.save_current_settings()  # survives a reboot
        done = {"slept": False}

        def go(_sent=None):
            if not done["slept"]:
                done["slept"] = True
                self.go_to_sleep()
        # Sleep after the mail, or after 25 s whatever happens.
        QTimer.singleShot(25000, go)
        self.capture_and_mail(subject, body + "\n电脑马上自动休眠。", go)

    def go_to_sleep(self):
        # Guard / two-person recording must not start again in the second
        # before the Mac is asleep; close the files properly first.
        self.guard_trigger.reset()
        self.record_2p_trigger.reset()
        self.rec.stop()
        self.wait_io()
        self._intruding = False
        self.intruder.wait_unlock()
        self.refresh_mail_status()
        if self.sleep_fn is not None:
            self.sleep_fn()

    def lockdown_grace_over(self):
        """Opened again and you were not recognized in time."""
        if self.lockdown_sleeps >= self.intruder.max_sleeps:
            sleeps = self.lockdown_sleeps
            self.end_lockdown()
            self.send_mail("已停止自动休眠",
                           f"电脑连续 {sleeps} 次打开都没认出是你，为了不把你自己锁在外面，"
                           "已停止自动休眠。如果不是你在用，请尽快处理。", [])
            return
        self.intrude("打开电脑的不是你",
                     f"电脑打开后 {int(self.intruder.grace)} 秒内没认出是你。", count_sleep=True)

    def end_lockdown(self):
        self.lockdown_pending = False
        self.lockdown_sleeps = 0
        self._unlock_mail_due = False
        self.intruder.finish()
        self.save_current_settings()
        self.refresh_mail_status()

    def resume_lockdown(self, already_woke=False):
        """Lockdown still on (after a wake or a relaunch): watch for the next opening."""
        if not (self.lockdown_pending and self.intruder_enabled and self.owner_features):
            return False
        if self.intruder.phase == IDLE:
            self.intruder.wait_unlock(already_woke)
        if not self.active and self.worker is None and not self.reconnecting:
            self.start_monitoring()
        return True

    def poll_system(self):
        woke = self.sleep_watcher.woke()
        if woke:
            self.resume_lockdown(already_woke=True)
        if self.intruder.phase == WAIT_UNLOCK:
            if self.intruder.poll(woke, bool(self.locked_fn())):
                self._unlock_mail_due = True
                QTimer.singleShot(10000, self._unlock_mail_fallback)
        now = time.monotonic()
        if (woke or now - self._last_flush > 60) and self.mail_ready():
            self._last_flush = now
            if mailer.outbox_count(self.outbox_dir()):
                self.flush_outbox()

    def _unlock_mail_fallback(self):
        """No camera frame 10 s after the opening: mail the screenshot anyway."""
        if self._unlock_mail_due and self.intruder.phase == VERIFY:
            self._unlock_mail_due = False
            self.capture_and_mail("电脑被打开了", "上次有人动过电脑后自动休眠了，现在电脑又被打开（摄像头还没就绪）。")

    def flush_outbox(self):
        flush = self.outbox_flush_fn
        if flush is None:
            return
        args = (self.outbox_dir(), self.mail_from, self.mail_password(), self.smtp_host, self.smtp_port)
        threading.Thread(target=lambda: flush(*args), name="mail-outbox", daemon=True).start()

    # ---- 防动电脑 settings UI ----------------------------------------------
    def on_intruder_toggled(self):
        want = self.intruder_toggle.isChecked()
        if want and not self.owner_features:
            self.intruder_toggle.setChecked(False)
            self.mail_status.setText("请先在主界面「录入本人面孔」，再打开这个功能。")
            return
        if not want and self.intruder_enabled and self.has_password():
            if not self.require_password("关闭防动电脑 · 请输入二级密码"):
                self.intruder_toggle.setChecked(True)
                return
        self.intruder_enabled = want
        self.sync_login_agent()
        if not want:
            if self.lockdown_pending:
                self.end_lockdown()
        if self.worker is not None:
            self.worker.set_guard(self.recognition_wanted(), self.owner_features, OWNER_MATCH_THRESHOLD)
        self.intruder.trigger.reset()
        self.save_current_settings()
        self.refresh_mail_status()

    # ---- start-up options ---------------------------------------------------
    def sync_login_agent(self):
        """One login / wake item serves 开机自启 and 防动电脑; none when both are off."""
        if self.login_agent is None:
            return
        if self.autostart or self.intruder_enabled:
            self.login_agent.install_launch_agent(settings=storage.SETTINGS_FILE)
        else:
            self.login_agent.remove_launch_agent()

    def on_autostart_toggled(self):
        self.autostart = self.autostart_toggle.isChecked()
        self.sync_login_agent()
        self.save_current_settings()

    def on_auto_monitor_toggled(self):
        self.auto_monitor = self.auto_monitor_toggle.isChecked()
        self.save_current_settings()

    def launched(self, at_login=False):
        """After start-up: 自动开始监测, and pick up a pending lockdown."""
        # Keep the login / wake item in step with this version and app location.
        self.sync_login_agent()
        if self.intruder_enabled and self.mail_from:
            self.mail_password()
        if self.resume_lockdown(already_woke=True):
            return  # starts monitoring itself
        if self.auto_monitor and self.worker is None and not self.active:
            self.start_monitoring()

    def on_mail_fields_changed(self):
        sender = self.mail_from_edit.text().strip()
        if sender != self.mail_from:
            self._mail_password = None  # another account: read its code again
        self.mail_to = self.mail_to_edit.text().strip()
        self.mail_from = sender
        self.save_current_settings()
        self.refresh_mail_status()

    def set_mail_password(self):
        self.on_mail_fields_changed()
        if not mailer.valid_address(self.mail_from):
            self.mail_status.setText("先填好发件邮箱，再设置授权码。")
            return
        code, ok = QInputDialog.getText(
            self, "邮箱授权码",
            f"{self.mail_from} 的 SMTP 授权码（不是登录密码；QQ/163 邮箱在网页版"
            "「设置 → 账户 → POP3/SMTP 服务」里开启后生成，Gmail 叫「应用专用密码」）：",
            QLineEdit.EchoMode.Password)
        if not ok or not code.strip():
            return
        code = code.strip().replace(" ", "") if " " in code.strip() and len(code.strip()) == 19 else code.strip()
        if self.keychain is None or not self.keychain.save_password(self.mail_from, code):
            self.mail_status.setText("授权码没存进钥匙串（只能是字母、数字和符号）。")
            return
        self._mail_password = code
        self.mail_note = "授权码已存进钥匙串"
        self.refresh_mail_status()

    def send_test_mail(self):
        self.on_mail_fields_changed()
        if not self.mail_ready():
            self.mail_status.setText("先填好收件邮箱和发件邮箱。")
            return
        self.mail_note = "正在发送测试邮件…"
        self.refresh_mail_status()
        self.send_mail("测试邮件", "这是一封测试邮件。以后有人动你的电脑时，会这样把照片和截屏发给你。", [],
                       queue=False)

    def release_lockdown(self):
        if self.has_password() and not self.require_password("解除防动电脑的休眠状态 · 请输入二级密码"):
            return
        self.end_lockdown()

    def refresh_mail_status(self):
        if not hasattr(self, "mail_status"):
            return
        server = mailer.smtp_server(self.mail_from, self.smtp_host, self.smtp_port) if self.mail_from else None
        parts = []
        if not self.owner_features:
            parts.append("需先录入本人面孔")
        if not self.mail_ready():
            parts.append("还没填好邮箱（不发邮件也会休眠）")
        elif server:
            parts.append(f"发件服务器 {server[0]}:{server[1]}")
        if self.lockdown_pending:
            parts.append("· 现在处于「动过电脑」状态：下次打开电脑要先认出你")
        if self.mail_note:
            parts.append("· " + self.mail_note)
        waiting = mailer.outbox_count(self.outbox_dir())
        if waiting:
            parts.append(f"· 有 {waiting} 封待补发")
        self.mail_status.setText("  ".join(parts))
        self.release_button.setVisible(self.lockdown_pending)
        self.intruder_toggle.setChecked(self.intruder_enabled)

    # ---- status refresh ---------------------------------------------------
    def refresh_arm_status(self):
        if not hasattr(self, "arm_label"):
            return
        if self.arm.state == ArmState.ARMED:
            self.arm_label.setText("布防中 · 有人看屏幕才遮挡" if self.multi_mode == "gaze"
                                   else "布防中 · 多人将触发黑屏")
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
            self.rec_label.show()
        else:
            self.rec_label.setText("")
            self.rec_label.setToolTip("")
            self.rec_label.hide()
        self.sync_mini()

    def refresh_status_text(self):
        if not self.active:
            return
        if self.guard_enabled and self.guard_trigger.active:
            self.status_label.setText("卫兵取证中")
            self.status_hint.setText("检测到非本人独自在前，正在录像")
        elif self.policy.alert_visible:
            self.status_label.setText("有人在看屏幕" if self.multi_mode == "gaze" else "多人提醒")
        else:
            gaze_mode = self.multi_mode == "gaze"
            self.status_label.setText("监测中")
            if gaze_mode and self._auto_closed and self.latest_count >= 2:
                self.status_hint.setText("没人看屏幕了 · 黑屏已自动关闭，再看会再遮挡")
            elif self.policy.incident_latched and self._auto_closed:
                self.status_hint.setText("本人已在场 · 黑屏已自动关闭")
            elif self.policy.incident_latched:
                self.status_hint.setText("本次已关闭 · 移开视线约 3 秒后重新计算" if gaze_mode
                                         else "本次已关闭 · 等待人数恢复")
            elif gaze_mode and self.latest_count >= 2:
                self.status_hint.setText("多人在场 · 只录像，有人看屏幕才遮挡")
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
            self.mute_toggle.setChecked(self.mute_on_blackout)
            self.hide_mirroring_toggle.setChecked(self.hide_mirroring)
            self.cover_combo.setCurrentIndex(max(0, self.cover_combo.findData(self.cover_mode)))
            self.refresh_multi_mode_ui()
            self.refresh_mail_status()
            near = min(range(self.near_combo.count()),
                       key=lambda i: abs(self.near_combo.itemData(i) - self.near_face_ratio))
            self.near_combo.setCurrentIndex(near)
            self.hotkey_combo.setCurrentIndex(max(0, self.hotkey_combo.findData(self.hotkey_name)))
            self.refresh_disguise_label()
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
        if self.mini is not None:
            self.mini.hide()
        if self.tray:
            self.tray.hide()
        event.accept()
        QApplication.instance().quit()


def should_stay_at_login(settings):
    """Started by the login / wake item: keep running, or quit at once?"""
    return bool(settings.get("autostart") or (
        settings.get("lockdown_pending") and settings.get("intruder_enabled")))


def main(argv=None):
    parser = argparse.ArgumentParser(description="隐私卫士 / 本地摄像头多人提醒与无感录像")
    parser.add_argument("--screenshot", type=Path, help="渲染主界面到 PNG 后退出；不会打开摄像头")
    parser.add_argument("--page", type=int, default=0, help="配合 --screenshot：0 实时监测，1 录像与设置，2 使用说明")
    parser.add_argument("--alert-screenshot", type=Path, help="渲染全屏黑屏提示到 PNG 后退出；不会打开摄像头")
    parser.add_argument("--smoke-test", action="store_true", help="加载识别模型和界面后退出；不会打开摄像头")
    parser.add_argument(macos.LOGIN_ARG, dest="login", action="store_true",
                        help="登录或唤醒时由系统启动：开了开机自启或处在「动过电脑」状态才在后台继续，否则直接退出")
    parser.add_argument("--merge-selftest", action="store_true",
                        help="在临时文件夹合成一段测试录像（H.264+AAC）后退出；成功返回 0")
    args, _unknown = parser.parse_known_args(argv)
    if args.merge_selftest:
        from .merge import selftest
        return 0 if selftest().ok else 1
    if args.login and not should_stay_at_login(storage.load_settings()):
        return 0  # 开机自启 off and no lockdown: quit before any window or Dock icon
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
    set_accent(str(storage.load_settings().get("accent_color", "") or ""))
    app.setStyleSheet(style_sheet())
    app.setFont(QFont(UI_FONT, 10))
    window = MainWindow()
    if args.login:
        window.quiet_start()  # at login / wake it starts quietly in the background
    else:
        window.show()
    if not (args.smoke_test or args.screenshot or args.alert_screenshot):
        QTimer.singleShot(300, lambda: window.launched(at_login=args.login))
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
