"""Offscreen UI integration tests; fakes stand in for camera, screen and disk."""

import os
import tempfile
import time
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import unittest
from unittest.mock import patch

import numpy as np
import shiboken6
from PySide6.QtCore import QEvent, QObject, QPointF, QRect, Qt, Signal
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from privacy_guard import app as app_module
from privacy_guard import storage as storage_module


class FakeCameraWorker(QObject):
    """Expose the real worker's signals and setters without a thread or device."""

    opened = Signal()
    frame_ready = Signal(object, int, float)
    analysis = Signal(bool, bool, float)
    owner_sample = Signal(object)
    snapshot_saved = Signal(str, bool)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, camera_index, model_path, confidence, recognizer_path=None):
        super().__init__()
        self.camera_index = camera_index
        self.model_path = model_path
        self.confidence = confidence
        self.recognizer_path = recognizer_path
        self.started = False
        self.stop_calls = 0
        self.guard = None
        self.enrolling = False
        self.recording = []  # list of (on, dir)
        self.snapshots = []  # requested camera snapshot paths

    def request_snapshot(self, path, label="CAM"):
        self.snapshots.append(Path(path))

    identify = False

    def set_identify(self, on):
        self.identify = bool(on)

    min_face_ratio = 0.0

    def set_min_face_ratio(self, ratio):
        self.min_face_ratio = float(ratio)

    gaze = Signal(int, int, float)
    gaze_on = None

    def set_gaze(self, on):
        self.gaze_on = bool(on)

    preview = None

    def set_preview(self, on):
        self.preview = bool(on)

    def start(self):
        self.started = True

    def stop(self):
        self.stop_calls += 1

    def set_guard(self, enabled, owner_features=None, threshold=None):
        self.guard = (enabled, list(owner_features or []), threshold)

    def set_enrolling(self, enrolling):
        self.enrolling = enrolling

    def set_camera_recording(self, on, session_dir=None):
        self.recording.append((bool(on), session_dir))


class FakeScreenRecorder:
    instances = []

    def __init__(self, path, fps=8.0, grab_fn=None, label="屏幕"):
        self.path = path
        self.grab_fn = grab_fn
        self.started = False
        self.stopped = False
        FakeScreenRecorder.instances.append(self)

    def start(self):
        self.started = True

    def stop(self, timeout=3.0):
        self.stopped = True

    @property
    def active(self):
        return self.started and not self.stopped


class FakeAudioRecorder:
    instances = []
    default_error = ""

    def __init__(self, path, sample_rate=16000, channels=1, source_factory=None):
        self.path = Path(path)
        self.error = FakeAudioRecorder.default_error
        self.started = False
        self.stopped = False
        FakeAudioRecorder.instances.append(self)

    def start(self):
        self.started = True

    def stop(self, timeout=3.0):
        self.stopped = True


class FakeMergeQueue:
    """Record merge submissions; never touches files or starts a thread."""

    instances = []

    def __init__(self, merge_fn=None, on_done=None, delay=3.0):
        self.on_done = on_done
        self.submitted = []
        self._pending = set()
        FakeMergeQueue.instances.append(self)

    def submit(self, folder, manual=False, delay=None):
        if str(folder) in self._pending:
            return False
        self._pending.add(str(folder))
        self.submitted.append((Path(folder), manual, delay))
        return True

    @property
    def pending(self):
        return len(self._pending)

    def finish(self, result, manual):
        self._pending.discard(str(result.folder))
        self.on_done(result, manual)


class FakeScreen(QObject):
    geometryChanged = Signal(QRect)

    def __init__(self, x=0):
        super().__init__()
        self.rect = QRect(x, 0, 800, 600)

    def geometry(self):
        return self.rect


class MainWindowIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qt_app = QApplication.instance() or QApplication([])
        cls.qt_app.setQuitOnLastWindowClosed(False)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        for name, value in {
            "DATA_DIR": base,
            "RECORDINGS_DIR": base / "recordings",
            "SNAPSHOTS_DIR": base / "snapshots",
            "OWNER_FILE": base / "owner.npy",
            "SETTINGS_FILE": base / "settings.json",
        }.items():
            patcher = patch.object(storage_module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

        # Safety net: no modal dialog may block the offscreen suite.
        for name in ("information", "warning", "critical"):
            p = patch.object(app_module.QMessageBox, name, return_value=None)
            p.start(); self.addCleanup(p.stop)
        q = patch.object(app_module.QMessageBox, "question",
                         return_value=app_module.QMessageBox.StandardButton.No)
        q.start(); self.addCleanup(q.stop)
        g = patch.object(app_module.QInputDialog, "getText", return_value=("", False))
        g.start(); self.addCleanup(g.stop)
        d = patch.object(app_module.QFileDialog, "getExistingDirectory", return_value="")
        d.start(); self.addCleanup(d.stop)
        FakeMergeQueue.instances = []
        m = patch.object(app_module, "MergeQueue", FakeMergeQueue)
        m.start(); self.addCleanup(m.stop)

        self.camera_guard = patch(
            "privacy_guard.detection.cv2.VideoCapture",
            side_effect=AssertionError("UI tests must never access a camera"),
        )
        self.camera_guard.start()
        self.addCleanup(self.camera_guard.stop)
        self.worker_patch = patch.object(app_module, "CameraWorker", FakeCameraWorker)
        self.worker_patch.start()
        self.addCleanup(self.worker_patch.stop)
        FakeScreenRecorder.instances = []
        self.screen_patch = patch.object(app_module, "ScreenRecorder", FakeScreenRecorder)
        self.screen_patch.start()
        self.addCleanup(self.screen_patch.stop)
        FakeAudioRecorder.instances = []
        FakeAudioRecorder.default_error = ""
        self.audio_patch = patch.object(app_module, "AudioRecorder", FakeAudioRecorder)
        self.audio_patch.start()
        self.addCleanup(self.audio_patch.stop)

        def no_system_tray(window):
            window.tray = None
            window.tray_button.hide()

        self.tray_patch = patch.object(app_module.MainWindow, "build_tray", no_system_tray)
        self.tray_patch.start()
        self.addCleanup(self.tray_patch.stop)
        self.window = self.make_window()
        self.image = QImage(64, 48, QImage.Format.Format_RGB888)
        self.image.fill(Qt.GlobalColor.black)

    def set_rec2p(self, mode):
        combo = self.window.rec2p_combo
        combo.setCurrentIndex(combo.findData(mode))
        self.window.on_rec2p_mode_changed()

    def set_snap2p(self, mode):
        combo = self.window.snap2p_combo
        combo.setCurrentIndex(combo.findData(mode))
        self.window.on_snap2p_mode_changed()

    def make_window(self):
        window = app_module.MainWindow()
        # Synthetic screen: record whether a blackout already existed at grab time.
        self.grabs = []
        self.rec_at_grab = []

        def fake_grab():
            self.grabs.append(bool(window.overlays))
            self.rec_at_grab.append(window.rec.active)
            return np.full((90, 160, 3), 60, np.uint8)

        window.screen_grab_fn = fake_grab
        window.show()
        self.qt_app.processEvents()
        return window

    def tearDown(self):
        self.window.wait_io()
        if self.window.worker is not None:
            worker = self.window.worker
            self.window.stop_monitoring()
            worker.finished.emit()
        self.window.dismiss_alert(mark_incident=False)
        self.window.close()
        if self.window.mini is not None:
            self.window.mini.deleteLater()
        self.window.deleteLater()
        self.qt_app.processEvents()

    # ---- helpers ----------------------------------------------------------
    def start(self):
        self.window.start_monitoring()
        self.assertIsInstance(self.window.worker, FakeCameraWorker)
        self.assertTrue(self.window.active)
        self.window.worker.opened.emit()
        self.assertEqual(self.window.status_label.text(), "监测中")
        return self.window.worker

    def frame(self, count, timestamp):
        with patch("privacy_guard.app.time.monotonic", return_value=timestamp):
            self.window.worker.frame_ready.emit(self.image, count, timestamp)

    def analysis(self, owner_present, stranger_alone, timestamp):
        with patch("privacy_guard.app.time.monotonic", return_value=timestamp):
            self.window.worker.analysis.emit(owner_present, stranger_alone, timestamp)

    def trigger(self, start=0.0):
        self.frame(2, start)
        self.assertFalse(self.window.overlays)
        self.frame(2, start + 0.8)
        self.assertTrue(self.window.overlays)

    def overlay_text(self):
        return "\n".join(
            lbl.text()
            for overlay in self.window.overlays
            for lbl in overlay.findChildren(QLabel)
        )

    def press(self, key):
        overlay = self.window.overlays[0]
        QTest.keyClick(overlay, key)

    # ---- blackout ---------------------------------------------------------
    def test_two_people_show_blackout_with_only_four_characters(self):
        self.start()
        self.trigger()
        self.assertEqual(self.window.alert_count, 1)
        self.assertIn("注意隐私", self.overlay_text())
        self.assertNotIn("2", self.overlay_text())  # no count leaked
        self.assertTrue(self.window.policy.alert_visible)

    # ---- macOS: mute while blacked out -----------------------------------
    class FakeMute:
        def __init__(self):
            self.calls = []

        def mute(self, background=True):
            self.calls.append("mute")

        def unmute(self, background=True):
            self.calls.append("unmute")

    def test_offscreen_tests_never_touch_real_system_sound(self):
        self.assertIsNone(self.window.system_mute)

    def test_blackout_mutes_and_key_restores_sound(self):
        fake = self.FakeMute()
        self.window.system_mute = fake
        self.window.mute_on_blackout = True
        self.start()
        self.trigger()
        self.assertEqual(fake.calls, ["mute"])
        self.press(Qt.Key.Key_Escape)
        self.assertFalse(self.window.overlays)
        self.assertEqual(fake.calls, ["mute", "unmute"])

    def test_mute_switch_off_keeps_sound_and_is_saved(self):
        fake = self.FakeMute()
        self.window.system_mute = fake
        self.window.mute_toggle.setChecked(False)
        self.window.on_mute_toggled()
        self.assertFalse(storage_module.load_settings()["mute_on_blackout"])
        self.start()
        self.trigger()
        self.assertNotIn("mute", fake.calls)
        fresh = app_module.MainWindow()
        try:
            self.assertFalse(fresh.mute_toggle.isChecked())
        finally:
            fresh.close()
            fresh.deleteLater()

    def test_main_page_is_mostly_preview_with_live_chips(self):
        pill = self.window.status_label.pill
        self.assertEqual(pill.property("tone"), "idle")
        self.start()
        self.assertEqual(pill.property("tone"), "ok")
        self.assertFalse(self.window.rec_label.isVisibleTo(self.window))  # no empty red chip
        self.assertIs(self.window.count_label.parent().parent(), self.window.camera_view)
        self.trigger()
        self.assertEqual(self.window.count_label.text(), "2")
        self.assertEqual(self.window.alerts_label.text(), "1")

    def test_preview_is_only_drawn_while_someone_can_see_it(self):
        worker = self.start()
        self.window.show()
        self.frame(0, 0.0)
        self.assertTrue(worker.preview)
        self.window.navigate(1)  # settings page: preview hidden
        self.frame(0, 0.2)
        self.assertFalse(worker.preview)
        self.window.navigate(0)
        self.window.toggle_cover()  # covered: nobody sees the preview
        self.frame(0, 0.4)
        self.assertFalse(worker.preview)
        self.window.toggle_cover()
        self.window.hide()  # collapsed to the menu bar
        self.frame(1, 0.6)
        self.assertFalse(worker.preview)
        with patch("privacy_guard.app.time.monotonic", return_value=0.8):
            worker.frame_ready.emit(None, 2, 0.8)  # a frame without picture still counts
        self.assertEqual(self.window.count_label.text(), "2")

    # ---- mini mode ---------------------------------------------------------
    def test_mini_mode_swaps_windows_and_mirrors_live_status(self):
        worker = self.start()
        self.window.mini_button.click()
        mini = self.window.mini
        self.assertTrue(mini.isVisible())
        self.assertFalse(self.window.isVisible())
        self.frame(1, 0.0)
        self.assertTrue(worker.preview)  # the small preview is on screen
        self.assertIsNotNone(mini.view.source)
        self.assertEqual(mini.count.text(), "人脸 1")
        self.assertEqual(mini.status.text(), "监测中")
        self.assertFalse(mini.rec.isVisible())
        self.trigger(1.0)
        self.assertEqual(mini.status.text(), "多人提醒")
        self.assertEqual(mini.status.pill.property("tone"), "alert")
        self.assertTrue(mini.rec.isVisible())  # two people -> silent recording
        self.frame(2, 2.0)
        self.assertFalse(worker.preview)  # the cover hides it
        self.window.dismiss_alert()
        self.window.exit_mini_mode()
        self.assertTrue(self.window.isVisible())
        self.assertFalse(mini.isVisible())
        self.assertEqual(len(storage_module.load_settings()["mini_geometry"]), 4)

    def test_mini_mode_status_bar_only_skips_the_preview(self):
        worker = self.start()
        self.window.enter_mini_mode()
        mini = self.window.mini
        full = mini.height()
        mini.fold_button.click()
        self.assertFalse(mini.preview_on)
        self.assertLess(mini.height(), full / 2)
        self.assertEqual(mini.fold_button.text(), "显示画面")
        self.frame(0, 0.0)
        self.assertFalse(worker.preview)
        self.assertEqual(mini.count.text(), "人脸 0")  # numbers still update
        mini.fold_button.click()
        self.assertEqual(mini.height(), full)
        self.frame(0, 0.2)
        self.assertTrue(worker.preview)
        mini.fold_button.click()
        self.window.exit_mini_mode()
        self.assertFalse(storage_module.load_settings()["mini_preview"])

    def test_mini_window_returns_to_its_spot_but_never_off_screen(self):
        area = QApplication.primaryScreen().availableGeometry()
        self.window.settings["mini_geometry"] = [area.left() + 40, area.top() + 50, 360, 250]
        self.window.enter_mini_mode()
        mini = self.window.mini
        self.assertEqual((mini.x(), mini.y(), mini.width(), mini.height()),
                         (area.left() + 40, area.top() + 50, 360, 250))
        self.window.exit_mini_mode()
        self.window.settings["mini_geometry"] = [area.right() + 5000, 9000, 360, 250]
        self.window.enter_mini_mode()
        self.assertTrue(area.contains(mini.geometry()))  # unplugged display: top-right corner
        self.assertGreater(mini.x(), area.center().x())

    def test_mini_mode_before_monitoring_and_back_from_the_menu_bar(self):
        self.window.enter_mini_mode()
        mini = self.window.mini
        self.assertEqual(mini.status.text(), "待开启")
        self.assertEqual(mini.view.text(), app_module.MiniWindow.IDLE)
        self.window.restore()  # menu bar 「显示主窗口」
        self.assertFalse(mini.isVisible())
        self.assertTrue(self.window.isVisible())
        self.window.enter_mini_mode()
        mini.mouseDoubleClickEvent(QMouseEvent(
            QEvent.Type.MouseButtonDblClick, QPointF(20, 20), QPointF(20, 20),
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier))
        self.assertTrue(self.window.isVisible())
        self.assertFalse(mini.isVisible())

    def test_mute_switch_defaults_on(self):
        self.assertTrue(self.window.mute_on_blackout)
        self.assertTrue(self.window.mute_toggle.isChecked())

    # ---- disguise, shortcut, near faces, hiding iPhone Mirroring ---------
    class FakeHider:
        def __init__(self):
            self.calls = []

        def remember_front(self):
            self.calls.append("front")

        def hide(self):
            self.calls.append("hide")

        def restore(self):
            self.calls.append("restore")

    def test_disguise_cover_shows_a_page_and_no_giveaway_text(self):
        self.window.cover_combo.setCurrentIndex(self.window.cover_combo.findData("disguise"))
        self.window.on_cover_mode_changed()
        self.start()
        self.trigger()
        overlay = self.window.overlays[0]
        self.assertIsNotNone(overlay.disguise)
        self.assertNotIn("注意隐私", self.overlay_text())
        self.assertNotIn("Esc", self.overlay_text())
        self.assertEqual(overlay.cursor().shape(), Qt.CursorShape.ArrowCursor)
        self.press(Qt.Key.Key_Escape)  # keys behave exactly as on the black cover
        self.assertEqual(self.window.arm.state, app_module.ArmState.DISARMED)
        self.assertEqual(storage_module.load_settings()["cover_mode"], "disguise")

    def test_black_cover_is_still_the_default(self):
        self.assertEqual(self.window.cover_mode, "black")
        self.window.preview_cover()
        self.assertIsNone(self.window.overlays[0].disguise)
        self.assertIn("注意隐私", self.overlay_text())

    def test_custom_disguise_image_is_used_and_bad_file_is_rejected(self):
        image = Path(self.tmp.name) / "学习截图.png"
        pix = app_module.QPixmap(40, 30)
        pix.fill(Qt.GlobalColor.red)
        self.assertTrue(pix.save(str(image)))
        with patch.object(app_module.QFileDialog, "getOpenFileName", return_value=(str(image), "")):
            self.window.choose_disguise_image()
        self.assertEqual(self.window.disguise_image, str(image))
        self.assertEqual(self.window.cover_pixmap(800, 600).width(), 40)
        self.assertIn("学习截图.png", self.window.disguise_label.text())
        bad = Path(self.tmp.name) / "bad.png"
        bad.write_bytes(b"not an image")
        with patch.object(app_module.QFileDialog, "getOpenFileName", return_value=(str(bad), "")):
            self.window.choose_disguise_image()
        self.assertEqual(self.window.disguise_image, str(image))
        self.window.use_builtin_disguise()
        self.assertEqual(self.window.disguise_image, "")
        self.assertEqual(self.window.cover_pixmap(800, 600).width(), 800)

    def test_builtin_study_page_fills_the_requested_size(self):
        pix = app_module.draw_study_page(1280, 832)
        self.assertEqual((pix.width(), pix.height()), (1280, 832))
        image = pix.toImage()
        self.assertEqual(image.pixelColor(640, 400).name(), "#ffffff")  # the paper

    def test_shortcut_toggles_cover_without_counting_or_disarming(self):
        self.start()
        self.window.toggle_cover()
        self.assertTrue(self.window.overlays)
        self.assertEqual(self.window.alert_count, 0)
        self.window.toggle_cover()
        self.assertFalse(self.window.overlays)
        self.assertEqual(self.window.arm.state, app_module.ArmState.ARMED)

    def test_modifier_keys_and_shortcut_chords_do_not_close_the_cover(self):
        self.start()
        self.trigger()
        overlay = self.window.overlays[0]
        for key in (Qt.Key.Key_Control, Qt.Key.Key_Meta, Qt.Key.Key_Shift, Qt.Key.Key_Alt):
            QTest.keyClick(overlay, key)
            self.assertTrue(self.window.overlays, key)
        QTest.keyClick(overlay, Qt.Key.Key_B,
                       Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
        self.assertTrue(self.window.overlays)
        self.press(Qt.Key.Key_Space)  # a real key still works
        self.assertFalse(self.window.overlays)

    def test_shortcut_works_when_not_monitoring(self):
        self.assertIsNone(self.window.worker)
        self.window.toggle_cover()
        self.assertTrue(self.window.overlays)
        self.press(Qt.Key.Key_Space)
        self.assertFalse(self.window.overlays)

    def test_shortcut_on_a_real_alert_counts_as_any_key(self):
        self.window.rearm_seconds = 60.0
        self.start()
        self.trigger()
        self.window.toggle_cover()
        self.assertFalse(self.window.overlays)
        self.assertEqual(self.window.arm.state, app_module.ArmState.SNOOZED)

    def test_offscreen_never_registers_a_real_shortcut_or_hides_apps(self):
        self.assertIsNone(self.window.hotkey)
        self.assertIsNone(self.window.app_hider)
        self.window.hotkey_combo.setCurrentIndex(self.window.hotkey_combo.findData("off"))
        self.window.on_hotkey_changed()
        self.assertEqual(storage_module.load_settings()["hotkey"], "off")

    def test_cover_hides_mirroring_and_restores_focus(self):
        hider = self.FakeHider()
        self.window.app_hider = hider
        self.start()
        self.trigger()
        self.assertEqual(hider.calls, ["front", "hide"])
        self.press(Qt.Key.Key_Space)
        self.assertEqual(hider.calls, ["front", "hide", "restore"])

    def test_cover_lingers_while_mirroring_is_put_back(self):
        hider = self.FakeHider()
        hider.restore = lambda: hider.calls.append("restore") or True  # windows move
        self.window.app_hider = hider
        self.window.toggle_cover()
        overlay = self.window.overlays[0]
        self.window.toggle_cover()
        self.assertFalse(self.window.overlays)  # state is uncovered at once
        self.assertTrue(overlay.isVisible())  # but the switch happens behind it
        self.assertEqual(hider.calls, ["front", "hide", "restore"])
        QTest.keyClick(overlay, Qt.Key.Key_Escape)  # a lingering cover ignores keys
        self.assertEqual(self.window.arm.state, app_module.ArmState.ARMED)
        QTest.qWait(self.window.RESTORE_SETTLE_MS + 200)
        self.assertFalse(shiboken6.isValid(overlay) and overlay.isVisible())

    def test_nothing_moved_means_the_cover_goes_away_at_once(self):
        self.window.app_hider = self.FakeHider()  # restore() reports nothing moved
        self.window.toggle_cover()
        overlay = self.window.overlays[0]
        self.window.toggle_cover()
        self.assertFalse(overlay.isVisible())

    def test_real_alert_during_shortcut_cover_keeps_the_cover_and_counts(self):
        hider = self.FakeHider()
        self.window.app_hider = hider
        self.window.rearm_seconds = 60.0
        self.start()
        self.window.toggle_cover()
        overlay = self.window.overlays[0]
        self.frame(2, 0.0)
        self.frame(2, 0.8)
        self.assertIs(self.window.overlays[0], overlay)  # no flash in between
        self.assertEqual(self.window.alert_count, 1)
        self.assertEqual(hider.calls, ["front", "hide"])
        self.press(Qt.Key.Key_Space)
        self.assertEqual(self.window.arm.state, app_module.ArmState.SNOOZED)

    def test_hide_mirroring_off_still_refocuses_the_video(self):
        hider = self.FakeHider()
        self.window.app_hider = hider
        self.window.hide_mirroring_toggle.setChecked(False)
        self.window.on_hide_mirroring_toggled()
        self.window.toggle_cover()
        self.window.toggle_cover()
        self.assertEqual(hider.calls, ["front", "restore"])
        self.assertFalse(storage_module.load_settings()["hide_mirroring"])

    def test_near_face_setting_reaches_worker_live_and_on_start(self):
        combo = self.window.near_combo
        combo.setCurrentIndex(combo.findData(0.10))
        self.window.on_near_changed()
        worker = self.start()
        self.assertAlmostEqual(worker.min_face_ratio, 0.10)
        combo.setCurrentIndex(combo.findData(0.0))
        self.window.on_near_changed()
        self.assertEqual(worker.min_face_ratio, 0.0)
        self.assertEqual(storage_module.load_settings()["near_face_ratio"], 0.0)

    def test_new_settings_survive_a_restart(self):
        w = self.window
        w.cover_combo.setCurrentIndex(w.cover_combo.findData("disguise")); w.on_cover_mode_changed()
        w.near_combo.setCurrentIndex(w.near_combo.findData(0.054)); w.on_near_changed()
        w.hotkey_combo.setCurrentIndex(w.hotkey_combo.findData("ctrl_opt_b")); w.on_hotkey_changed()
        fresh = app_module.MainWindow()
        try:
            self.assertEqual(fresh.cover_combo.currentData(), "disguise")
            self.assertAlmostEqual(fresh.near_combo.currentData(), 0.054)
            self.assertEqual(fresh.hotkey_combo.currentData(), "ctrl_opt_b")
        finally:
            fresh.close()
            fresh.deleteLater()

    def test_other_key_snoozes_and_auto_rearms_after_delay(self):
        self.window.rearm_seconds = 60.0
        self.start()
        self.trigger()
        with patch("privacy_guard.app.time.monotonic", return_value=100.0):
            self.window.handle_blackout_key(Qt.Key.Key_Space)
        self.assertFalse(self.window.overlays)
        self.assertEqual(self.window.arm.state, app_module.ArmState.SNOOZED)
        # Still snoozed: more faces do not reopen the blackout.
        self.frame(2, 2.0)
        self.frame(2, 2.8)
        self.assertFalse(self.window.overlays)
        # Before the deadline it stays snoozed; at the deadline the tick re-arms.
        with patch("privacy_guard.app.time.monotonic", return_value=159.0):
            self.window.arm_tick()
        self.assertEqual(self.window.arm.state, app_module.ArmState.SNOOZED)
        with patch("privacy_guard.app.time.monotonic", return_value=161.0):
            self.window.arm_tick()
        self.assertEqual(self.window.arm.state, app_module.ArmState.ARMED)

    def test_escape_disarms_until_manual_rearm(self):
        self.start()
        self.trigger()
        self.press(Qt.Key.Key_Escape)
        self.assertFalse(self.window.overlays)
        self.assertEqual(self.window.arm.state, app_module.ArmState.DISARMED)
        # Disarmed: sustained faces never reopen the blackout.
        for ts in (2.0, 2.8, 3.6, 4.4):
            self.frame(2, ts)
        self.assertFalse(self.window.overlays)
        self.assertEqual(self.window.alert_count, 1)
        # Manual re-arm restores protection.
        self.window.manual_arm()
        self.assertEqual(self.window.arm.state, app_module.ArmState.ARMED)

    def test_disarmed_state_does_not_open_blackout_but_stays_consistent(self):
        self.start()
        self.window.arm.disarm()
        self.frame(2, 0.0)
        self.frame(2, 0.8)
        self.assertFalse(self.window.overlays)
        self.assertEqual(self.window.alert_count, 0)
        self.assertFalse(self.window.policy.alert_visible)

    def test_test_overlay_does_not_count_or_touch_arming(self):
        self.start()
        self.window.show_alert(2, is_test=True)
        self.assertTrue(self.window.overlay_is_test)
        self.assertEqual(self.window.alert_count, 0)
        self.press(Qt.Key.Key_Escape)
        self.assertFalse(self.window.overlays)
        self.assertEqual(self.window.arm.state, app_module.ArmState.ARMED)

    def test_key_closes_all_screen_overlays(self):
        screens = [FakeScreen(), FakeScreen(800)]
        with patch.object(app_module.QApplication, "screens", return_value=screens):
            self.window.show_alert(2, is_test=True)
            self.assertEqual(len(self.window.overlays), 2)
            QTest.keyClick(self.window.overlays[1], Qt.Key.Key_Space)
            self.assertFalse(self.window.overlays)

    # ---- recording --------------------------------------------------------
    def test_two_people_auto_record_camera_only_by_default(self):
        worker = self.start()
        self.assertTrue(self.window.auto_record_2p)
        self.frame(2, 0.0)
        self.frame(2, 0.7)
        self.assertTrue(self.window.rec.active)
        self.assertEqual(self.window.rec.reason, "多人")
        self.assertTrue(any(on for on, _ in worker.recording))
        self.assertEqual(FakeScreenRecorder.instances, [])  # screen off by default
        # Scene clears: recording stops after the off-window.
        for ts in (1.0, 2.0, 3.0, 4.0, 5.0):
            self.frame(0, ts)
        self.assertFalse(self.window.rec.active)
        self.assertTrue(any(not on for on, _ in worker.recording))

    def test_screen_recording_for_two_people_when_enabled(self):
        self.start()
        self.set_rec2p("camera_screen")
        self.frame(2, 0.0)
        self.frame(2, 0.7)
        self.assertTrue(self.window.rec.active)
        self.assertEqual(len(FakeScreenRecorder.instances), 1)
        self.assertTrue(FakeScreenRecorder.instances[0].started)

    def test_disabling_auto_record_prevents_recording(self):
        worker = self.start()
        self.set_rec2p("off")
        self.frame(2, 0.0)
        self.frame(2, 0.7)
        self.assertFalse(self.window.rec.active)
        self.assertFalse(any(on for on, _ in worker.recording))

    def test_manual_recording_runs_without_any_detection(self):
        worker = self.start()
        self.window.manual_rec_toggle.setChecked(True)
        self.window.on_manual_rec_toggled()
        self.assertTrue(self.window.rec.active)
        self.assertEqual(self.window.rec.reason, "手动")
        self.assertTrue(any(on for on, _ in worker.recording))
        self.assertEqual(len(FakeScreenRecorder.instances), 1)
        self.window.manual_rec_toggle.setChecked(False)
        self.window.on_manual_rec_toggled()
        self.assertFalse(self.window.rec.active)

    def test_stop_monitoring_stops_recording(self):
        worker = self.start()
        self.frame(2, 0.0)
        self.frame(2, 0.7)
        self.assertTrue(self.window.rec.active)
        self.window.stop_monitoring()
        self.assertFalse(self.window.rec.active)
        self.assertTrue(any(not on for on, _ in worker.recording))
        worker.finished.emit()

    # ---- guard mode -------------------------------------------------------
    def test_guard_mode_records_lone_stranger(self):
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.window.guard_enabled = True
        worker = self.start()
        self.assertEqual(worker.guard[0], True)
        # A non-owner alone, sustained past the on-window, starts a 卫兵 session.
        self.analysis(False, True, 0.0)
        self.analysis(False, True, 1.0)
        self.analysis(False, True, 2.0)
        self.assertTrue(self.window.rec.active)
        self.assertEqual(self.window.rec.reason, "卫兵")
        self.assertEqual(len(FakeScreenRecorder.instances), 1)  # screen recorded too
        # Owner returns; after the off-window (5s) recording stops.
        for ts in (3.0, 4.0, 5.0, 6.0, 7.0, 8.0):
            self.analysis(True, False, ts)
        self.assertFalse(self.window.rec.active)

    def test_unattended_trigger_snapshots_before_recording(self):
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.window.guard_enabled = True
        self.window.snapshot_screen = False  # guard screenshot is taken regardless
        worker = self.start()
        self.analysis(False, True, 0.0)
        self.analysis(False, True, 1.0)
        self.assertEqual(worker.snapshots, [])
        self.analysis(False, True, 2.0)  # guard trigger turns on here
        self.assertEqual(len(worker.snapshots), 1)
        self.assertIn("卫兵", worker.snapshots[0].name)
        self.assertEqual(self.rec_at_grab, [False])  # screenshot before recording began
        self.assertTrue(self.window.rec.active)
        self.assertEqual(self.window.rec.reason, "卫兵")
        # Only once per trigger, not on every frame while it stays on.
        self.analysis(False, True, 3.0)
        self.assertEqual(len(worker.snapshots), 1)
        self.window.wait_io()
        self.assertEqual(len(list(storage_module.SNAPSHOTS_DIR.glob("*卫兵_screen.jpg"))), 1)

    def test_unattended_snapshot_can_be_turned_off(self):
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.window.guard_enabled = True
        self.window.guardsnap_toggle.setChecked(False)
        self.window.on_guard_snapshot_toggled()
        worker = self.start()
        for ts in (0.0, 1.0, 2.0):
            self.analysis(False, True, ts)
        self.assertTrue(self.window.rec.active)
        self.assertEqual(worker.snapshots, [])
        self.assertEqual(self.grabs, [])

    # ---- 防动电脑: someone else uses the Mac -> mail, then sleep -----------
    def intruder_setup(self, send_ok=True):
        w = self.window
        w.owner_features = [np.ones((1, 128), np.float32)]
        w.intruder_enabled = True
        w.mail_to, w.mail_from = "me@qq.com", "bot@qq.com"
        self.sleeps = []
        self.mails = []
        w.sleep_fn = lambda: self.sleeps.append(True)
        w.input_age_fn = lambda: 0.5  # keyboard / trackpad in use
        w.locked = False
        w.locked_fn = lambda: w.locked

        class Keychain:
            @staticmethod
            def load_password(account):
                return "code"
        w.keychain = Keychain

        def send(message, sender, password, host, port):
            self.mails.append((message["Subject"], [a.get_filename() for a in message.iter_attachments()],
                               password))
            if not send_ok:
                raise RuntimeError("offline")
        w.send_fn = send
        return self.start()

    def wait_for(self, condition, seconds=3.0):
        deadline = time.monotonic() + seconds
        while not condition() and time.monotonic() < deadline:
            self.qt_app.processEvents()
            time.sleep(0.01)
        return condition()

    def stranger_typing(self, start, end):
        t = start
        while t <= end + 1e-9:
            self.analysis(False, True, t)
            t += 0.5

    def answer_photo(self, worker):
        path = worker.snapshots[-1]
        worker.snapshot_saved.emit(str(path), True)
        return path

    def test_stranger_typing_mails_then_sleeps(self):
        worker = self.intruder_setup()
        self.assertTrue(worker.guard[0])  # recognition runs for this feature
        self.stranger_typing(0.0, 3.5)
        self.assertEqual(worker.snapshots, [])  # not yet 4 s
        self.stranger_typing(4.0, 4.0)
        self.assertEqual(len(worker.snapshots), 1)
        self.assertIn("有人在用你的电脑", worker.snapshots[0].name)
        self.assertTrue(self.window.settings["lockdown_pending"])  # saved before sleeping
        self.answer_photo(worker)
        self.assertTrue(self.wait_for(lambda: self.sleeps))
        subject, files, password = self.mails[0]
        self.assertIn("有人在用你的电脑", subject)
        self.assertTrue(any("screen" in name for name in files))  # the screenshot
        self.assertEqual(password, "code")
        self.assertEqual(self.window.intruder.phase, "wait_unlock")
        self.assertFalse(self.window.overlays)  # nothing shown on screen

    def test_guard_recording_does_not_restart_before_sleep(self):
        worker = self.intruder_setup()
        self.window.guard_enabled = True
        self.window.guardsnap_toggle.setChecked(False)
        self.window.on_guard_snapshot_toggled()
        self.stranger_typing(0.0, 4.0)
        self.assertTrue(self.window.rec.active)  # guard mode recording
        self.answer_photo(worker)
        self.assertTrue(self.wait_for(lambda: self.sleeps))
        self.assertFalse(self.window.rec.active)
        self.analysis(False, True, 4.5)  # one more frame before the Mac is asleep
        self.assertFalse(self.window.rec.active)

    def test_no_action_without_input_or_for_unsure_or_owner(self):
        worker = self.intruder_setup()
        self.window.input_age_fn = lambda: 30.0  # nobody touches the keyboard
        self.stranger_typing(0.0, 8.0)
        self.window.input_age_fn = lambda: 0.5
        for ts in (8.5, 9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5):
            self.analysis(False, False, ts)  # side face / can't tell
        for ts in (13.0, 14.0, 15.0, 16.0, 17.0, 18.0):
            self.analysis(True, False, ts)  # you
        self.assertEqual(worker.snapshots, [])
        self.assertEqual(self.sleeps, [])

    def test_mail_failure_is_kept_and_still_sleeps(self):
        worker = self.intruder_setup(send_ok=False)
        self.stranger_typing(0.0, 4.0)
        self.answer_photo(worker)
        self.assertTrue(self.wait_for(lambda: self.sleeps))
        self.assertEqual(app_module.mailer.outbox_count(self.window.outbox_dir()), 1)

    def test_photo_missing_still_mails_and_sleeps(self):
        self.intruder_setup()
        self.stranger_typing(0.0, 4.0)  # the photo never arrives
        self.assertTrue(self.wait_for(lambda: self.sleeps, 6.0))
        self.assertEqual(len(self.mails), 1)

    def after_intruder_sleep(self, worker):
        self.stranger_typing(0.0, 4.0)
        self.answer_photo(worker)
        self.assertTrue(self.wait_for(lambda: self.sleeps))
        self.mails.clear()

    class Woke:
        def __init__(self):
            self.next = False

        def woke(self):
            woke, self.next = self.next, False
            return woke

    def test_opening_again_mails_and_owner_cancels_sleep(self):
        worker = self.intruder_setup()
        self.after_intruder_sleep(worker)
        watcher = self.window.sleep_watcher = self.Woke()
        self.window.poll_system()  # pmset just ran, Mac still awake
        self.assertEqual(self.window.intruder.phase, "wait_unlock")
        watcher.next, self.window.locked = True, True
        self.window.poll_system()  # woke at the lock screen
        self.assertEqual(self.window.intruder.phase, "wait_unlock")
        self.window.locked = False
        self.window.poll_system()  # unlocked
        self.assertEqual(self.window.intruder.phase, "verify")
        self.frame(1, 10.0)  # first camera frame: mail the opening
        self.answer_photo(worker)
        self.assertTrue(self.wait_for(lambda: self.mails))
        self.assertIn("电脑被打开了", self.mails[0][0])
        for ts in (10.5, 11.0, 11.5):
            self.frame(1, ts)
        self.analysis(True, False, 12.0)  # recognized once: that's enough
        self.assertEqual(self.window.intruder.phase, "idle")
        self.assertFalse(self.window.settings["lockdown_pending"])
        for ts in range(13, 40):
            self.frame(1, float(ts))
        self.assertEqual(len(self.sleeps), 1)  # no second sleep

    def test_not_recognized_in_time_sleeps_again_then_gives_up(self):
        worker = self.intruder_setup()
        self.after_intruder_sleep(worker)
        self.window.sleep_watcher = self.Woke()
        t = 10.0
        for round_ in range(1, 4):
            self.window.sleep_watcher.next = True
            self.window.poll_system()
            self.assertEqual(self.window.intruder.phase, "verify")
            for _ in range(int(self.window.intruder.grace * 2) + 1):
                t += 0.5
                self.frame(0, t)  # nobody / covered camera
                if self.window._intruding:
                    break
            if worker.snapshots:
                worker.snapshot_saved.emit(str(worker.snapshots[-1]), True)
            self.assertTrue(self.wait_for(lambda: len(self.sleeps) == round_ + 1, 6.0))
            self.assertEqual(self.window.lockdown_sleeps, round_)
        # Fourth opening without you: stop sleeping, say so by mail.
        self.window.sleep_watcher.next = True
        self.window.poll_system()
        for _ in range(60):
            t += 0.5
            self.frame(0, t)
        self.assertTrue(self.wait_for(lambda: any("已停止自动休眠" in m[0] for m in self.mails)))
        self.assertEqual(len(self.sleeps), 4)
        self.assertFalse(self.window.lockdown_pending)

    def test_relaunch_resumes_lockdown(self):
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.window.intruder_enabled = True
        self.window.lockdown_pending = True
        self.assertTrue(self.window.resume_lockdown(already_woke=True))
        self.assertTrue(self.window.active)  # monitoring started by itself
        self.window.poll_system()
        self.assertEqual(self.window.intruder.phase, "verify")

    def test_feature_needs_owner_and_saves_mail_fields(self):
        w = self.window
        w.owner_features = []
        w.intruder_toggle.setChecked(True)
        w.on_intruder_toggled()
        self.assertFalse(w.intruder_enabled)
        self.assertIn("录入本人面孔", w.mail_status.text())
        w.owner_features = [np.ones((1, 128), np.float32)]
        w.intruder_toggle.setChecked(True)
        w.on_intruder_toggled()
        self.assertTrue(w.intruder_enabled)
        w.mail_to_edit.setText("me@qq.com")
        w.mail_from_edit.setText("bot@163.com")
        w.on_mail_fields_changed()
        self.assertEqual((w.settings["mail_to"], w.settings["mail_from"]), ("me@qq.com", "bot@163.com"))
        self.assertIn("smtp.163.com", w.mail_status.text())
        self.assertTrue(w.settings["intruder_enabled"])

    def test_two_captures_waiting_at_once_both_mail(self):
        worker = self.intruder_setup()
        self.window.capture_and_mail("第一封", "a")
        self.window.capture_and_mail("第二封", "b")
        for path in list(worker.snapshots):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"\xff\xd8photo")  # the fake camera does not write files
            worker.snapshot_saved.emit(str(path), True)
        self.assertTrue(self.wait_for(lambda: len(self.mails) == 2))
        subjects = sorted(m[0] for m in self.mails)
        self.assertTrue(any("第一封" in s for s in subjects) and any("第二封" in s for s in subjects))
        self.assertTrue(all(any("camera" in f for f in m[1]) for m in self.mails))  # each got its photo

    def test_failed_test_mail_is_not_queued_and_status_is_honest(self):
        self.intruder_setup(send_ok=False)
        self.window.mail_to_edit.setText("me@qq.com")
        self.window.mail_from_edit.setText("bot@qq.com")
        self.window.send_test_mail()
        self.assertTrue(self.wait_for(lambda: "没发出去" in self.window.mail_status.text()))
        self.assertNotIn("补发", self.window.mail_status.text())
        self.assertEqual(app_module.mailer.outbox_count(self.window.outbox_dir()), 0)
        self.window.mail_to = ""  # no mailbox: says so, nothing queued
        self.window.send_mail("x", "y", [])
        self.assertIn("没有设置邮箱", self.window.mail_status.text())
        self.assertEqual(app_module.mailer.outbox_count(self.window.outbox_dir()), 0)

    def test_tests_never_reach_a_real_mail_server(self):
        w = self.window
        self.assertIsNone(w.outbox_flush_fn)
        with self.assertRaises(app_module.mailer.MailError):
            w.send_fn(None, "a@qq.com", "code", "", 0)

    def test_test_mail_is_silent(self):
        self.intruder_setup()
        self.window.mail_to_edit.setText("me@qq.com")
        self.window.mail_from_edit.setText("bot@qq.com")
        self.window.send_test_mail()
        self.assertTrue(self.wait_for(lambda: "已发出" in self.window.mail_status.text()))
        self.assertEqual(self.sleeps, [])

    # ---- start-up options: 开机自启, 打开就开始监测 --------------------------
    class Agent:
        def __init__(self):
            self.calls = []

        def install_launch_agent(self, **kw):
            self.calls.append("install")
            self.kw = kw

        def remove_launch_agent(self):
            self.calls.append("remove")

    def test_autostart_switch_manages_the_login_item(self):
        w = self.window
        agent = w.login_agent = self.Agent()
        w.autostart_toggle.setChecked(True)
        w.on_autostart_toggled()
        self.assertTrue(w.settings["autostart"])
        w.intruder_enabled = True  # 防动电脑 still needs the item
        w.autostart_toggle.setChecked(False)
        w.on_autostart_toggled()
        w.intruder_enabled = False
        w.sync_login_agent()
        self.assertEqual(agent.calls, ["install", "install", "remove"])
        self.assertFalse(w.settings["autostart"])

    def test_auto_monitor_starts_camera_on_launch(self):
        w = self.window
        w.launched()
        self.assertIsNone(w.worker)  # off by default
        w.auto_monitor_toggle.setChecked(True)
        w.on_auto_monitor_toggled()
        self.assertTrue(w.settings["auto_monitor"])
        w.launched(at_login=True)
        self.assertIsInstance(w.worker, FakeCameraWorker)
        self.assertTrue(w.active)
        w.launched()  # already running: no second worker
        self.assertTrue(w.active)

    def test_launch_keeps_login_item_in_step(self):
        w = self.window
        agent = w.login_agent = self.Agent()
        w.launched()  # both off: an old item is removed
        w.autostart = True
        w.launched()  # upgraded / follows a moved app
        self.assertEqual(agent.calls, ["remove", "install"])
        self.assertEqual(agent.kw["settings"], app_module.storage.SETTINGS_FILE)

    def test_background_start_does_not_pop_the_window(self):
        w = self.window
        w.hide()
        w.quiet_start(5.0)
        w.on_app_state(Qt.ApplicationState.ApplicationActive)  # macOS activating the new app
        self.assertFalse(w.isVisible())
        with patch("privacy_guard.app.time.monotonic", return_value=time.monotonic() + 6):
            w.on_app_state(Qt.ApplicationState.ApplicationActive)  # a real Dock click later
        self.assertTrue(w.isVisible())

    def test_who_stays_when_started_at_login_or_wake(self):
        stay = app_module.should_stay_at_login
        self.assertFalse(stay({}))
        self.assertTrue(stay({"autostart": True}))
        self.assertFalse(stay({"lockdown_pending": True}))  # feature off
        self.assertTrue(stay({"lockdown_pending": True, "intruder_enabled": True}))

    def test_start_up_options_default_off(self):
        self.assertFalse(self.window.autostart_toggle.isChecked())
        self.assertFalse(self.window.auto_monitor_toggle.isChecked())

    # ---- reopen (Dock click / open again) brings back a hidden window -----
    def test_reopen_restores_window_hidden_by_collapse(self):
        self.window.hide()  # what 收起 does
        self.qt_app.processEvents()
        self.window.on_app_state(Qt.ApplicationState.ApplicationInactive)
        self.assertFalse(self.window.isVisible())
        self.window.on_app_state(Qt.ApplicationState.ApplicationActive)
        self.assertTrue(self.window.isVisible())

    def test_reopen_leaves_mini_mode_and_cover_alone(self):
        self.window.enter_mini_mode()
        self.window.on_app_state(Qt.ApplicationState.ApplicationActive)
        self.assertFalse(self.window.isVisible())
        self.assertTrue(self.window.mini_showing())
        self.window.restore()
        self.window.hide()
        self.window.show_alert(0, is_test=True)
        self.window.on_app_state(Qt.ApplicationState.ApplicationActive)
        self.assertFalse(self.window.isVisible())
        self.window.dismiss_alert(mark_incident=False)

    def test_reopen_signal_is_connected(self):
        self.window.hide()
        self.qt_app.applicationStateChanged.emit(Qt.ApplicationState.ApplicationActive)
        self.assertTrue(self.window.isVisible())

    # ---- 2.12 look mode: record two people, cover only when someone looks --
    def gaze_frame(self, count, peekers, ts):
        # The worker sends gaze just before frame_ready for the same frame.
        with patch("privacy_guard.app.time.monotonic", return_value=ts):
            self.window.worker.gaze.emit(peekers, peekers, ts)
        self.frame(count, ts)

    def set_mode(self, mode):
        combo = self.window.mode_combo
        combo.setCurrentIndex(combo.findData(mode))
        combo.activated.emit(combo.currentIndex())

    def test_look_mode_records_two_people_without_blackout(self):
        worker = self.start()
        self.set_mode("gaze")
        self.assertTrue(worker.gaze_on)
        for ts in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0):
            self.gaze_frame(2, 0, ts)
        self.assertFalse(self.window.overlays)
        self.assertTrue(self.window.rec.active)  # two people: recording only
        self.assertIn("只录像", self.window.status_hint.text())
        self.assertIn("看屏幕才遮挡", self.window.arm_label.text())

    def test_look_mode_covers_when_someone_else_looks(self):
        worker = self.start()
        self.set_mode("gaze")
        self.gaze_frame(2, 0, 0.0)
        self.gaze_frame(2, 1, 0.4)
        self.gaze_frame(2, 1, 0.8)
        self.assertFalse(self.window.overlays)  # needs 0.8 s of looking
        self.gaze_frame(2, 0, 1.0)  # one missed frame keeps the look going
        self.gaze_frame(2, 1, 1.25)
        self.assertTrue(self.window.overlays)
        self.assertEqual(self.window.status_label.text(), "有人在看屏幕")
        self.assertTrue(any("偷看" in path.name for path in worker.snapshots))

    def test_look_mode_glance_away_restarts_the_hold(self):
        self.start()
        self.set_mode("gaze")
        self.gaze_frame(2, 1, 0.0)
        self.gaze_frame(2, 0, 0.5)  # gone for 0.5 s > hold
        self.gaze_frame(2, 1, 0.6)
        self.gaze_frame(2, 1, 1.0)
        self.assertFalse(self.window.overlays)
        self.gaze_frame(2, 1, 1.45)
        self.assertTrue(self.window.overlays)

    def test_look_mode_blackout_closes_when_nobody_looks(self):
        self.start()
        self.set_mode("gaze")
        for ts in (0.0, 0.4, 0.8):
            self.gaze_frame(2, 1, ts)
        self.assertTrue(self.window.overlays)
        for ts in (1.2, 1.6, 2.0, 2.4):
            self.gaze_frame(2, 1, ts)  # still looking at the black screen
        self.assertTrue(self.window.overlays)
        for ts in (2.8, 3.2, 3.6, 4.0, 4.4):
            self.gaze_frame(2, 0, ts)
        self.assertFalse(self.window.overlays)
        self.assertIn("没人看屏幕", self.window.status_hint.text())
        # Looking again covers again.
        for ts in (4.8, 5.2, 5.65):
            self.gaze_frame(2, 1, ts)
        self.assertTrue(self.window.overlays)

    def test_look_mode_with_owner_needs_owner_to_close(self):
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.start()
        self.set_mode("gaze")
        for ts in (0.0, 0.4, 0.8):
            self.gaze_frame(2, 1, ts)
        self.assertTrue(self.window.overlays)
        for ts in (1.2, 1.6, 2.0, 2.4, 2.8):
            self.analysis(False, False, ts)  # owner not seen
            self.gaze_frame(1, 0, ts)
        self.assertTrue(self.window.overlays)
        for ts in (3.2, 3.6, 4.0, 4.4, 4.8):
            self.analysis(True, False, ts)
            self.gaze_frame(2, 0, ts)
        self.assertFalse(self.window.overlays)

    def test_mode_switch_is_saved_and_synced(self):
        worker = self.start()
        self.set_mode("gaze")
        self.assertEqual(self.window.settings["multi_mode"], "gaze")
        self.assertEqual(self.window.mode_setting_combo.currentData(), "gaze")
        # Switch back from the settings page: cover mode as before.
        combo = self.window.mode_setting_combo
        combo.setCurrentIndex(combo.findData("cover"))
        combo.activated.emit(combo.currentIndex())
        self.assertFalse(worker.gaze_on)
        self.assertEqual(self.window.mode_combo.currentData(), "cover")
        self.assertEqual(self.window.settings["multi_mode"], "cover")
        self.trigger(start=1.0)  # two faces cover right away again

    def test_switch_to_look_mode_mid_scene_does_not_cover(self):
        self.start()
        self.frame(2, 0.0)
        self.set_mode("gaze")
        self.gaze_frame(2, 0, 0.8)
        self.gaze_frame(2, 0, 1.6)
        self.assertFalse(self.window.overlays)

    def test_new_worker_gets_look_mode(self):
        self.window.set_multi_mode("gaze")
        worker = self.start()
        self.assertTrue(worker.gaze_on)

    # ---- blackout auto-close when only the owner remains ------------------
    def owner_scene(self, owner_present, count, ts):
        # The worker emits analysis just before frame_ready for the same frame.
        self.analysis(owner_present, False, ts)
        self.frame(count, ts)

    def test_blackout_auto_closes_when_only_owner_remains(self):
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        worker = self.start()
        self.trigger()
        self.assertTrue(worker.identify)  # recognition runs during the blackout
        for ts in (1.0, 1.5, 2.0):
            self.owner_scene(True, 1, ts)
        self.assertTrue(self.window.overlays)  # not yet 1.5 s
        self.owner_scene(True, 1, 2.5)
        self.assertFalse(self.window.overlays)
        self.assertFalse(worker.identify)
        self.assertEqual(self.window.arm.state, app_module.ArmState.ARMED)  # still armed
        self.assertFalse(self.window.policy.alert_visible)
        self.assertIn("自动关闭", self.window.status_hint.text())

    def test_blackout_stays_when_remaining_person_is_stranger(self):
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.start()
        self.trigger()
        for ts in (1.0, 2.0, 3.0, 4.0):
            self.owner_scene(False, 1, ts)
        self.assertTrue(self.window.overlays)

    def test_blackout_stays_when_owner_still_with_someone_or_nobody(self):
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.start()
        self.trigger()
        for ts in (1.0, 2.0, 3.0):
            self.owner_scene(True, 2, ts)  # owner present but not alone
        for ts in (4.0, 5.0, 6.0):
            self.owner_scene(False, 0, ts)  # everyone left
        self.assertTrue(self.window.overlays)

    def test_owner_must_be_steady_for_auto_close(self):
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.start()
        self.trigger()
        self.owner_scene(True, 1, 1.0)
        self.owner_scene(True, 1, 2.0)
        self.owner_scene(False, 1, 2.3)  # recognition blip restarts the window
        self.owner_scene(True, 1, 2.6)
        self.owner_scene(True, 1, 3.5)
        self.assertTrue(self.window.overlays)
        self.owner_scene(True, 1, 4.2)  # 1.6 s since the window restarted at 2.6
        self.assertFalse(self.window.overlays)

    def test_no_auto_close_without_enrollment_or_when_disabled(self):
        worker = self.start()
        self.trigger()  # no owner enrolled
        self.assertFalse(worker.identify)
        for ts in (1.0, 2.0, 3.0):
            self.owner_scene(True, 1, ts)
        self.assertTrue(self.window.overlays)
        self.window.dismiss_alert()
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.window.autoclose_toggle.setChecked(False)
        self.window.on_autoclose_toggled()
        self.clear_and_retrigger(4.0)
        self.assertTrue(self.window.overlays)
        self.assertFalse(worker.identify)
        for ts in (9.5, 10.5, 11.5, 12.5):
            self.owner_scene(True, 1, ts)
        self.assertTrue(self.window.overlays)

    def test_test_blackout_never_auto_closes(self):
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.start()
        self.window.show_alert(2, is_test=True)
        for ts in (1.0, 2.0, 3.0):
            self.owner_scene(True, 1, ts)
        self.assertTrue(self.window.overlays)

    def test_guard_toggle_requires_enrollment(self):
        self.window.owner_features = []
        self.window.guard_toggle.setChecked(True)
        self.window.on_guard_toggled()
        self.assertFalse(self.window.guard_enabled)
        self.assertFalse(self.window.guard_toggle.isChecked())

    def test_enrollment_collects_samples_and_enables_guard(self):
        worker = self.start()
        self.window.start_enroll()
        self.assertTrue(self.window.enrolling)
        self.assertTrue(worker.enrolling)
        for _ in range(app_module.ENROLL_TARGET):
            worker.owner_sample.emit(np.random.rand(1, 128).astype(np.float32))
        self.assertFalse(self.window.enrolling)
        self.assertEqual(len(self.window.owner_features), app_module.ENROLL_TARGET)
        self.assertTrue(storage_module.OWNER_FILE.is_file())
        self.assertTrue(self.window.guard_toggle.isEnabled())

    def test_enrollment_asks_for_front_then_both_sides(self):
        worker = self.start()
        self.window.start_enroll()
        self.assertIn("正对摄像头", self.window.enroll_status.text())
        feature = lambda: np.random.rand(1, 128).astype(np.float32)
        for _ in range(10):  # lots of front views: only 6 are kept
            worker.owner_sample.emit((feature(), 0.05))
        self.assertTrue(self.window.enrolling)
        self.assertIn("转向左边", self.window.enroll_status.text())
        worker.owner_sample.emit((feature(), 1.9))  # full profile: unusable
        for _ in range(3):
            worker.owner_sample.emit((feature(), -0.7))
        self.assertIn("向左 3/3", self.window.enroll_status.text())
        self.assertTrue(self.window.enrolling)
        for _ in range(3):
            worker.owner_sample.emit((feature(), 0.6))
        self.assertFalse(self.window.enrolling)
        self.assertEqual(len(self.window.owner_features), 12)
        self.assertIn("侧脸 6 张", self.window.enroll_status.text())

    def test_enrollment_without_side_views_still_works_but_says_so(self):
        worker = self.start()
        self.window.start_enroll()
        for _ in range(8):
            worker.owner_sample.emit((np.random.rand(1, 128).astype(np.float32), 0.0))
        worker.owner_sample.emit((np.random.rand(1, 128).astype(np.float32), -0.5))
        self.window.finish_enroll()  # the 25 s ran out
        self.assertEqual(len(self.window.owner_features), 7)
        self.assertIn("没录够", self.window.enroll_status.text())
        self.assertIn("向右", self.window.enroll_status.text())

    def test_enrollment_requires_monitoring(self):
        self.window.start_enroll()
        self.assertFalse(self.window.enrolling)
        self.assertIn("开始监测", self.window.enroll_status.text())

    # ---- snapshots ----------------------------------------------------------
    def snapshot_dir(self):
        return storage_module.SNAPSHOTS_DIR

    def test_two_people_snapshot_camera_and_screen_before_blackout(self):
        worker = self.start()
        self.trigger()
        self.assertEqual(len(worker.snapshots), 1)
        camera = worker.snapshots[0]
        self.assertEqual(camera.parent, self.snapshot_dir())
        self.assertTrue(camera.name.endswith("_camera.jpg"))
        self.assertIn("多人", camera.name)
        self.assertEqual(self.grabs, [False])  # screen grabbed before the blackout
        self.window.wait_io()
        screens = list(self.snapshot_dir().glob("*_screen.jpg"))
        self.assertEqual(len(screens), 1)
        self.assertGreater(screens[0].stat().st_size, 0)
        self.assertEqual(self.window.snapshot_count, 1)
        # Snapshots never land in the recordings folder.
        self.assertFalse(list(storage_module.RECORDINGS_DIR.rglob("*.jpg")))

    def test_snapshot_once_per_incident(self):
        worker = self.start()
        self.trigger()
        for ts in (1.0, 1.5, 2.0):
            self.frame(2, ts)
        self.assertEqual(len(worker.snapshots), 1)

    def test_snapshot_still_taken_when_disarmed(self):
        worker = self.start()
        self.window.arm.disarm()
        self.frame(2, 0.0)
        self.frame(2, 0.8)
        self.assertFalse(self.window.overlays)
        self.assertEqual(len(worker.snapshots), 1)

    def test_snapshot_toggles(self):
        worker = self.start()
        self.set_snap2p("photo")
        self.trigger()
        self.assertEqual(len(worker.snapshots), 1)  # camera only
        self.assertEqual(self.grabs, [])
        self.set_snap2p("off")
        self.window.dismiss_alert()
        self.clear_and_retrigger(5.0)
        self.assertEqual(len(worker.snapshots), 1)  # auto snapshot off

    def clear_and_retrigger(self, start):
        for step in range(8):
            self.frame(1, start + step * 0.5)
        self.frame(2, start + 4.1)
        self.frame(2, start + 5.0)

    def test_manual_snapshot_without_monitoring_saves_screen_only(self):
        self.window.manual_snapshot()
        self.window.wait_io()
        self.assertEqual(len(list(self.snapshot_dir().glob("*手动_screen.jpg"))), 1)
        self.assertEqual(self.window.snapshot_count, 1)
        self.set_snap2p("photo")  # two-person mode does not limit a manual snapshot
        self.window.manual_snapshot()
        self.window.wait_io()
        self.assertEqual(len(list(self.snapshot_dir().glob("*手动*_screen.jpg"))), 2)
        self.assertEqual(self.window.snapshot_count, 2)

    def test_manual_snapshot_while_monitoring_requests_camera(self):
        worker = self.start()
        self.window.manual_snapshot()
        self.assertEqual(len(worker.snapshots), 1)
        self.assertIn("手动", worker.snapshots[0].name)

    # ---- audio --------------------------------------------------------------
    def test_audio_added_and_removed_within_one_session(self):
        self.start()
        self.window.audio_toggle.setChecked(True)
        self.window.on_audio_toggled()
        self.window.manual_rec_toggle.setChecked(True)
        self.window.on_manual_rec_toggled()
        session = self.window.rec.dir
        self.assertEqual(len(FakeAudioRecorder.instances), 1)
        first = FakeAudioRecorder.instances[0]
        self.assertTrue(first.started)
        self.assertEqual(first.path.parent, session)
        self.assertEqual(first.path.name, "audio.wav")
        self.assertIn("录音", self.window.rec_label.text())
        # Turning audio off keeps the same video session running.
        self.window.audio_toggle.setChecked(False)
        self.window.on_audio_toggled()
        self.assertTrue(first.stopped)
        self.assertTrue(self.window.rec.active)
        self.assertEqual(self.window.rec.dir, session)
        self.assertNotIn("录音", self.window.rec_label.text())

    def test_audio_off_by_default_and_stops_with_session(self):
        self.start()
        self.window.manual_rec_toggle.setChecked(True)
        self.window.on_manual_rec_toggled()
        self.assertEqual(FakeAudioRecorder.instances, [])
        self.window.audio_toggle.setChecked(True)
        self.window.on_audio_toggled()
        audio = FakeAudioRecorder.instances[0]
        self.window.manual_rec_toggle.setChecked(False)
        self.window.on_manual_rec_toggled()
        self.assertTrue(audio.stopped)
        self.assertIsNone(self.window.rec.audio)

    def test_microphone_failure_is_reported_without_stopping_video(self):
        FakeAudioRecorder.default_error = "无法打开麦克风"
        self.start()
        self.window.record_audio = True
        self.window.manual_rec_toggle.setChecked(True)
        self.window.on_manual_rec_toggled()
        self.assertTrue(self.window.rec.active)
        self.assertIn("录音不可用", self.window.rec_label.text())
        self.assertIn("麦克风", self.window.rec_label.toolTip())

    # ---- recording stop / segmentation settings ---------------------------
    def test_stop_delay_spins_update_triggers_live_and_persist(self):
        self.window.rec2p_off_spin.setValue(8.0)
        self.window.guard_off_spin.setValue(12.5)
        self.assertEqual(self.window.record_2p_trigger.off_seconds, 8.0)
        self.assertEqual(self.window.guard_trigger.off_seconds, 12.5)
        stored = storage_module.load_settings()
        self.assertEqual(stored["record_2p_off"], 8.0)
        self.assertEqual(stored["guard_off"], 12.5)

    def test_configured_2p_stop_delay_keeps_recording_until_elapsed(self):
        # A 6 s delay: recording must survive a 4 s gap below threshold.
        self.window.rec2p_off_spin.setValue(6.0)
        self.start()
        self.frame(2, 0.0)
        self.frame(2, 0.7)
        self.assertTrue(self.window.rec.active)
        # Off-window counts from the first below-threshold frame (t=1.0).
        for ts in (1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
            self.frame(0, ts)  # 5 s elapsed since 1.0 < 6 s delay
        self.assertTrue(self.window.rec.active)
        self.frame(0, 7.0)  # 6 s since 1.0 -> stops
        self.assertFalse(self.window.rec.active)

    def test_max_segment_splits_into_a_new_session(self):
        self.window.max_seg_spin.setValue(10.0)  # 10 minutes
        worker = self.start()
        self.window.manual_rec_toggle.setChecked(True)
        self.window.on_manual_rec_toggled()
        first_dir = self.window.rec.dir
        with patch("privacy_guard.app.time.monotonic", return_value=self.window.rec.started_at + 1.0):
            self.window.arm_tick()
        self.assertEqual(self.window.rec.dir, first_dir)  # not yet
        with patch("privacy_guard.app.time.monotonic", return_value=self.window.rec.started_at + 601.0):
            self.window.arm_tick()
        self.assertTrue(self.window.rec.active)
        self.assertNotEqual(self.window.rec.dir, first_dir)  # new segment folder
        self.assertEqual(self.window.rec.reason, "手动")

    def test_manual_recording_auto_stops_after_configured_minutes(self):
        self.window.manual_stop_spin.setValue(5.0)
        self.start()
        self.window.manual_rec_toggle.setChecked(True)
        self.window.on_manual_rec_toggled()
        self.assertTrue(self.window.rec.active)
        with patch("privacy_guard.app.time.monotonic", return_value=self.window.rec.started_at + 301.0):
            self.window.arm_tick()
        self.assertFalse(self.window.manual_recording)
        self.assertFalse(self.window.manual_rec_toggle.isChecked())
        self.assertFalse(self.window.rec.active)

    def test_zero_max_segment_never_splits(self):
        self.window.max_seg_spin.setValue(0.0)
        self.start()
        self.window.manual_rec_toggle.setChecked(True)
        self.window.on_manual_rec_toggled()
        first_dir = self.window.rec.dir
        with patch("privacy_guard.app.time.monotonic", return_value=self.window.rec.started_at + 99999.0):
            self.window.arm_tick()
        self.assertEqual(self.window.rec.dir, first_dir)
        self.assertTrue(self.window.rec.active)

    # ---- save locations ---------------------------------------------------
    def test_recordings_and_snapshots_use_separate_chosen_folders(self):
        base = Path(self.tmp.name)
        recordings, snapshots = base / "我的录像", base / "我的抓拍"
        self.assertTrue(self.window.set_recordings_dir(recordings))
        self.assertFalse(self.window.set_snapshots_dir(recordings))
        self.assertIn("分开存放", self.window.paths_status.text())
        self.assertTrue(self.window.set_snapshots_dir(snapshots))
        self.assertEqual(self.window.paths_status.text(), "")
        worker = self.start()
        self.trigger()  # starts a 多人 recording and a snapshot
        self.assertEqual(self.window.rec.dir.parent, recordings)
        self.assertEqual(worker.snapshots[0].parent, snapshots)
        self.window.wait_io()
        self.assertEqual(len(list(snapshots.glob("*_screen.jpg"))), 1)
        stored = storage_module.load_settings()
        self.assertEqual(stored["recordings_dir"], str(recordings))
        self.assertEqual(stored["snapshots_dir"], str(snapshots))
        # Paths are hidden by default; revealed only after unlocking.
        self.assertEqual(self.window.snap_path_label.toolTip(), "")
        self.window.paths_revealed = True
        self.window.refresh_paths()
        self.assertIn("我的抓拍", self.window.snap_path_label.toolTip())

    def test_identical_folders_in_profile_are_reset_on_load(self):
        same = Path(self.tmp.name) / "same"
        storage_module.save_settings({**storage_module.DEFAULT_SETTINGS,
                                      "recordings_dir": str(same), "snapshots_dir": str(same)})
        window = self.make_window()
        try:
            self.assertNotEqual(window.recordings_base(), window.snapshots_base())
            self.assertEqual(window.recordings_base(), same)
        finally:
            window.close()
            window.deleteLater()

    # ---- secondary password & protected actions ---------------------------
    def set_pw(self, password="1234"):
        storage_module.set_password(self.window.settings, password)
        self.window.refresh_security_ui()

    def test_paths_hidden_by_default_and_reveal_requires_password(self):
        self.assertFalse(self.window.paths_revealed)
        self.assertIn("已隐藏", self.window.rec_path_label.text())
        # No password set yet: reveal is refused with guidance.
        with patch.object(self.window, "_info") as info:
            self.window.toggle_reveal_paths()
        self.assertFalse(self.window.paths_revealed)
        info.assert_called_once()
        # With a password, a correct entry reveals; wrong entry does not.
        self.set_pw("1234")
        with patch.object(self.window, "ask_password", return_value="nope"), \
             patch.object(self.window, "_info"):
            self.window.toggle_reveal_paths()
        self.assertFalse(self.window.paths_revealed)
        with patch.object(self.window, "ask_password", return_value="1234"):
            self.window.toggle_reveal_paths()
        self.assertTrue(self.window.paths_revealed)
        self.assertNotIn("已隐藏", self.window.rec_path_label.text())

    def test_require_password_paths(self):
        with patch.object(self.window, "_info"):
            self.assertFalse(self.window.require_password("x"))  # no password set
        self.set_pw("abcd")
        with patch.object(self.window, "ask_password", return_value=None):
            self.assertFalse(self.window.require_password("x"))  # cancelled
        with patch.object(self.window, "ask_password", return_value="bad"), \
             patch.object(self.window, "_info"):
            self.assertFalse(self.window.require_password("x"))
        with patch.object(self.window, "ask_password", return_value="abcd"):
            self.assertTrue(self.window.require_password("x"))

    def test_clear_media_requires_password_and_face(self):
        base = Path(self.tmp.name)
        rec, snap = base / "recordings", base / "snapshots"
        (rec).mkdir(parents=True); (rec / "clip.mp4").write_bytes(b"x")
        (snap).mkdir(parents=True); (snap / "a_camera.jpg").write_bytes(b"x")
        # No password -> refused, nothing deleted.
        with patch.object(self.window, "_info"):
            self.window.clear_media_action()
        self.assertTrue((rec / "clip.mp4").exists())
        self.set_pw("1234")
        # Password ok but face verification fails -> nothing deleted.
        with patch.object(self.window, "require_password", return_value=True), \
             patch.object(self.window, "verify_owner_live", return_value=False), \
             patch.object(self.window, "_info"):
            self.window.clear_media_action()
        self.assertTrue((rec / "clip.mp4").exists())
        # Face cannot run (no monitoring) -> informed, nothing deleted.
        with patch.object(self.window, "require_password", return_value=True), \
             patch.object(self.window, "verify_owner_live", return_value=None), \
             patch.object(self.window, "_info") as info:
            self.window.clear_media_action()
        self.assertTrue((snap / "a_camera.jpg").exists())
        self.assertIn("人脸验证", info.call_args[0][0])
        # Password + face + confirm -> deleted.
        with patch.object(self.window, "require_password", return_value=True), \
             patch.object(self.window, "verify_owner_live", return_value=True), \
             patch.object(self.window, "_confirm", return_value=True), \
             patch.object(self.window, "_info"):
            self.window.clear_media_action()
        self.assertEqual(list(rec.iterdir()), [])
        self.assertEqual(list(snap.iterdir()), [])
        self.assertTrue(rec.is_dir() and snap.is_dir())

    def test_clear_media_cancelled_at_confirm_keeps_files(self):
        base = Path(self.tmp.name)
        rec = storage_module.RECORDINGS_DIR
        rec.mkdir(parents=True, exist_ok=True)
        (rec / "clip.mp4").write_bytes(b"x")
        self.set_pw("1234")
        with patch.object(self.window, "require_password", return_value=True), \
             patch.object(self.window, "verify_owner_live", return_value=True), \
             patch.object(self.window, "_confirm", return_value=False):
            self.window.clear_media_action()
        self.assertTrue((rec / "clip.mp4").exists())

    def test_turning_guard_off_requires_password(self):
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.window.guard_enabled = True
        self.window.refresh_security_ui()
        self.set_pw("1234")
        self.window.guard_toggle.setChecked(False)
        with patch.object(self.window, "require_password", return_value=False):
            self.window.on_guard_toggled()
        self.assertTrue(self.window.guard_enabled)  # stayed on
        self.assertTrue(self.window.guard_toggle.isChecked())
        self.window.guard_toggle.setChecked(False)
        with patch.object(self.window, "require_password", return_value=True):
            self.window.on_guard_toggled()
        self.assertFalse(self.window.guard_enabled)

    def test_verify_owner_live_returns_none_without_monitoring(self):
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.assertIsNone(self.window.verify_owner_live())

    # ---- preserved detector/plumbing behavior -----------------------------
    def test_stale_results_do_not_change_counts_or_open_blackout(self):
        self.start()
        with patch("privacy_guard.app.time.monotonic", return_value=10.0):
            self.window.worker.frame_ready.emit(self.image, 2, 0.0)
            self.window.worker.frame_ready.emit(self.image, 2, 0.8)
        self.assertEqual(self.window.count_label.text(), "—")
        self.assertFalse(self.window.overlays)
        self.frame(2, 10.0)
        self.frame(2, 10.8)
        self.assertTrue(self.window.overlays)

    def test_missing_model_does_not_create_or_start_worker(self):
        with patch.object(app_module.MODEL.__class__, "is_file", return_value=False):
            self.window.start_monitoring()
        self.assertIsNone(self.window.worker)
        self.assertFalse(self.window.active)
        self.assertIn("模型缺失", self.window.status_hint.text())

    def test_failed_camera_start_recovers_controls(self):
        worker = self.start()
        worker.failed.emit("测试摄像头不可用")
        self.assertFalse(self.window.active)
        self.assertEqual(worker.stop_calls, 1)
        worker.finished.emit()
        self.assertIsNone(self.window.worker)
        self.assertEqual(self.window.start_button.text(), "重新开始")
        self.assertIn("测试摄像头不可用", self.window.status_hint.text())

    def lose_camera(self, worker):
        worker.recoverable = True
        worker.failed.emit("摄像头连续读取失败。")
        worker.finished.emit()

    def test_lost_camera_reconnects_quietly(self):
        worker = self.start()
        self.window.hide()  # e.g. collapsed to the menu bar while watching
        self.lose_camera(worker)
        self.assertEqual(worker.stop_calls, 1)
        self.assertIsNone(self.window.worker)
        self.assertTrue(self.window.reconnecting)
        self.assertEqual(self.window.status_label.text(), "正在重连")
        self.assertIn("第 1/", self.window.status_hint.text())
        self.assertFalse(self.window.isVisible())  # no pop-up while retrying
        self.assertTrue(self.window.reconnect_timer.isActive())
        self.assertEqual(self.window.reconnect_timer.interval(), 2000)
        self.window.retry_camera()  # the timer fires
        second = self.window.worker
        self.assertIsNot(second, worker)
        self.assertTrue(second.started)
        second.opened.emit()
        self.frame(1, 0.0)  # a picture again: back to normal
        self.assertFalse(self.window.reconnecting)
        self.assertEqual(self.window.reconnect_attempt, 0)
        self.assertEqual(self.window.status_label.text(), "监测中")

    def test_stop_while_waiting_to_reconnect(self):
        self.lose_camera(self.start())
        self.window.toggle_monitoring()  # the user presses 停止监测
        self.assertFalse(self.window.reconnecting)
        self.assertFalse(self.window.reconnect_timer.isActive())
        self.assertIsNone(self.window.worker)
        self.assertEqual(self.window.start_button.text(), "开始监测")
        self.assertEqual(self.window.status_label.text(), "已停止")

    def test_gives_up_after_all_attempts_and_says_so(self):
        worker = self.start()
        for _ in self.window.RECONNECT_DELAYS:
            self.lose_camera(worker)
            self.window.retry_camera()
            worker = self.window.worker
        worker.recoverable = True
        worker.failed.emit("摄像头连续读取失败。")
        worker.finished.emit()
        self.assertFalse(self.window.reconnecting)
        self.assertFalse(self.window.reconnect_timer.isActive())
        self.assertEqual(self.window.start_button.text(), "重新开始")
        self.assertEqual(self.window.status_label.text(), "监测未启动")

    def test_permission_errors_are_not_retried(self):
        worker = self.start()
        worker.recoverable = False
        worker.failed.emit("没有摄像头权限。")
        worker.finished.emit()
        self.assertFalse(self.window.reconnecting)
        self.assertEqual(self.window.start_button.text(), "重新开始")

    def test_stop_cleans_overlay_and_ignores_late_frames(self):
        worker = self.start()
        self.trigger()
        self.window.stop_monitoring()
        self.assertFalse(self.window.active)
        self.assertFalse(self.window.overlays)
        self.assertEqual(worker.stop_calls, 1)
        worker.frame_ready.emit(self.image, 3, 1.6)
        self.assertFalse(self.window.overlays)
        worker.finished.emit()
        self.assertIsNone(self.window.worker)
        self.assertEqual(self.window.count_label.text(), "—")

    def test_overlay_follows_screen_geometry_change(self):
        screen = FakeScreen()
        with patch.object(app_module.QApplication, "screens", return_value=[screen]):
            self.window.show_alert(2, is_test=True)
        screen.rect = QRect(100, 20, 1024, 768)
        screen.geometryChanged.emit(screen.rect)
        self.assertEqual(self.window.overlays[0].geometry(), screen.rect)

    def test_settings_persist_across_windows(self):
        self.window.rearm_spin.setValue(120)
        self.set_rec2p("off")
        self.window.save_current_settings()
        stored = storage_module.load_settings()
        self.assertEqual(stored["rearm_seconds"], 120.0)
        self.assertFalse(stored["auto_record_2p"])

    # ---- merging into one video (2.6) ---------------------------------------
    def make_session_dir(self, name, files=("camera.mp4", "screen.mp4", "audio.wav")):
        folder = Path(self.tmp.name) / "recordings" / name
        folder.mkdir(parents=True, exist_ok=True)
        for file_name in files:
            (folder / file_name).write_bytes(b"x")
        return folder

    def test_finished_recording_is_queued_for_merge(self):
        self.start()
        self.window.manual_rec_toggle.setChecked(True)
        self.window.on_manual_rec_toggled()
        session = self.window.rec.dir
        queue = self.window.merge_queue
        self.assertEqual(queue.submitted, [])  # nothing while still recording
        self.window.manual_rec_toggle.setChecked(False)
        self.window.on_manual_rec_toggled()
        self.assertEqual(queue.submitted, [(session, False, None)])
        self.assertIn("正在合成 1 段", self.window.merge_status.text())

    def test_auto_merge_can_be_turned_off_and_persists(self):
        self.assertTrue(self.window.merge_toggle.isChecked())  # default on
        self.window.merge_toggle.setChecked(False)
        self.window.on_merge_toggled()
        self.assertFalse(storage_module.load_settings()["auto_merge"])
        self.assertIn("已关闭", self.window.merge_status.text())
        self.start()
        self.window.manual_rec_toggle.setChecked(True)
        self.window.on_manual_rec_toggled()
        self.window.manual_rec_toggle.setChecked(False)
        self.window.on_manual_rec_toggled()
        self.assertEqual(self.window.merge_queue.submitted, [])

    def test_segment_split_queues_the_closed_segment(self):
        self.start()
        self.window.manual_rec_toggle.setChecked(True)
        self.window.on_manual_rec_toggled()
        first = self.window.rec.dir
        self.window.rec.split("手动", True, True)
        self.assertNotEqual(self.window.rec.dir, first)
        self.assertEqual([s[0] for s in self.window.merge_queue.submitted], [first])

    def test_manual_merge_requires_password_and_queues_chosen_folder(self):
        folder = self.make_session_dir("2026-11-12_10-00-00_两人")
        with patch.object(self.window, "_info") as info:
            self.window.choose_merge_folder()  # no password set: refused
        info.assert_called_once()
        self.assertEqual(self.window.merge_queue.submitted, [])
        self.set_pw("1234")
        with patch.object(self.window, "ask_password", return_value="1234"),              patch.object(app_module.QFileDialog, "getExistingDirectory",
                          return_value=str(folder)):
            self.window.choose_merge_folder()
        self.assertEqual(self.window.merge_queue.submitted, [(folder, True, 0.0)])

    def test_manual_merge_of_root_queues_unmerged_sessions_after_confirm(self):
        a = self.make_session_dir("a")
        b = self.make_session_dir("b", ("screen.mp4", "audio.wav"))
        self.make_session_dir("single", ("camera.mp4",))
        done = self.make_session_dir("done")
        (done / "合成.mp4").write_bytes(b"x")
        root = a.parent
        with patch.object(self.window, "_confirm", return_value=False):
            self.assertEqual(self.window.merge_folder(root), 0)
        with patch.object(self.window, "_confirm", return_value=True):
            self.assertEqual(self.window.merge_folder(root), 2)
        self.assertEqual([s[0] for s in self.window.merge_queue.submitted], [a, b])

    def test_manual_merge_refuses_the_folder_being_recorded(self):
        self.start()
        self.window.manual_rec_toggle.setChecked(True)
        self.window.on_manual_rec_toggled()
        active = self.window.rec.dir
        for name in ("camera.mp4", "screen.mp4"):
            (active / name).write_bytes(b"x")
        with patch.object(self.window, "_info") as info:
            self.assertEqual(self.window.merge_folder(active), 0)
        self.assertIn("正在录像", info.call_args[0][0])
        self.assertEqual(self.window.merge_queue.submitted, [])

    def test_merge_results_update_status_and_manual_summary(self):
        from privacy_guard.merge import MergeResult

        queue = self.window.merge_queue
        a = self.make_session_dir("a")
        b = self.make_session_dir("b")
        queue.submit(a, manual=True, delay=0.0)
        queue.submit(b, manual=True, delay=0.0)
        with patch.object(self.window, "_info") as info:
            queue.finish(MergeResult(a, True, "已合成 合成.mp4（3 秒，含录音）"), True)
            info.assert_not_called()  # wait for the whole batch
            queue.finish(MergeResult(b, False, "合成失败，原文件未改动：坏文件"), True)
        text = info.call_args[0][0]
        self.assertIn("成功 1 段", text)
        self.assertIn("b：合成失败", text)
        self.assertIn("本次已合成 1 段", self.window.merge_status.text())
        self.assertIn("坏文件", self.window.merge_status.text())

    def test_automatic_merge_result_shows_no_dialog(self):
        from privacy_guard.merge import MergeResult

        a = self.make_session_dir("a")
        self.window.merge_queue.submit(a)
        with patch.object(self.window, "_info") as info:
            self.window.merge_queue.finish(MergeResult(a, True, "ok"), False)
        info.assert_not_called()
        self.assertIn("本次已合成 1 段", self.window.merge_status.text())

    # ---- merged controls & layout (2.6 UI) ----------------------------------
    def test_two_person_recording_mode_combo(self):
        self.set_rec2p("camera_screen")
        self.assertTrue(self.window.auto_record_2p)
        self.assertTrue(self.window.record_screen_on_2p)
        self.set_rec2p("camera")
        self.assertFalse(self.window.record_screen_on_2p)
        self.set_rec2p("off")
        self.assertFalse(self.window.auto_record_2p)
        stored = storage_module.load_settings()
        self.assertFalse(stored["auto_record_2p"])
        # A new window shows the stored mode.
        window = self.make_window()
        try:
            self.assertEqual(window.rec2p_combo.currentData(), "off")
        finally:
            window.close()
            window.deleteLater()

    def test_two_person_snapshot_mode_combo_round_trips(self):
        for mode, expected in (("photo_screen", (True, True)), ("photo", (True, False)),
                               ("off", (False, False))):
            self.set_snap2p(mode)
            self.assertEqual(self.window.snapshot_2p, expected[0])
            if mode != "off":
                self.assertEqual(self.window.snapshot_screen, expected[1])
        self.window.refresh_security_ui()
        self.assertEqual(self.window.snap2p_combo.currentData(), "off")

    def test_programmatic_refresh_does_not_save_settings(self):
        with patch.object(self.window, "save_current_settings") as save:
            self.window.refresh_security_ui()
        save.assert_not_called()

    def test_rearm_button_only_visible_when_needed(self):
        self.window.refresh_arm_status()
        self.assertFalse(self.window.rearm_button.isVisibleTo(self.window))
        self.window.arm.disarm()
        self.window.refresh_arm_status()
        self.assertTrue(self.window.rearm_button.isVisibleTo(self.window))
        self.window.manual_arm()
        self.assertFalse(self.window.rearm_button.isVisibleTo(self.window))

    def test_manual_record_button_text_follows_state(self):
        self.start()
        self.window.manual_rec_toggle.setChecked(True)
        self.window.on_manual_rec_toggled()
        self.assertIn("停止", self.window.manual_rec_toggle.text())
        self.window.manual_rec_toggle.setChecked(False)
        self.window.on_manual_rec_toggled()
        self.assertIn("手动录像", self.window.manual_rec_toggle.text())

    def test_enroll_link_text_reflects_owner(self):
        self.assertEqual(self.window.enroll_button.text(), "录入面孔")
        self.window.owner_features = [np.ones((1, 128), np.float32)]
        self.window.refresh_security_ui()
        self.assertEqual(self.window.enroll_button.text(), "重新录入")

    def test_path_menus_open_and_change(self):
        menu = self.window.rec_manage_button.menu()
        texts = [action.text() for action in menu.actions()]
        self.assertEqual(texts, ["打开文件夹", "更改位置…"])
        with patch.object(self.window, "_info") as info:
            menu.actions()[0].trigger()  # needs a password: refused with guidance
        info.assert_called_once()

    def test_steppers_change_values_and_lock_while_monitoring(self):
        before = self.window.rearm_spin.value()
        plus = [b for b in self.window.rearm_spin.holder.findChildren(app_module.QPushButton)
                if b.text() == "+"][0]
        plus.click()
        self.assertEqual(self.window.rearm_spin.value(), before + 10)
        self.start()
        self.assertFalse(self.window.confidence.holder.isEnabled())

    def test_switch_is_checkable_and_clickable(self):
        switch = self.window.merge_toggle
        self.assertIsInstance(switch, app_module.Switch)
        was = switch.isChecked()
        QTest.mouseClick(switch, Qt.MouseButton.LeftButton)
        self.assertNotEqual(switch.isChecked(), was)
        self.assertEqual(self.window.auto_merge, switch.isChecked())

    # ---- colour themes --------------------------------------------------------
    def test_theme_defaults_to_light_and_switches_live(self):
        self.addCleanup(app_module.set_theme, app_module.DEFAULT_THEME)
        self.addCleanup(self.qt_app.setStyleSheet, "")
        self.assertEqual(app_module.current_theme(), "light")
        self.assertEqual(self.window.theme_combo.currentData(), "light")
        combo = self.window.theme_combo
        combo.setCurrentIndex(combo.findData("graphite"))
        self.window.on_theme_changed()
        self.assertEqual(app_module.current_theme(), "graphite")
        sheet = self.qt_app.styleSheet()
        self.assertIn(app_module.THEMES["graphite"]["bg"], sheet)
        self.assertNotIn("$", sheet)
        self.assertIn(app_module.THEMES["graphite"]["camera"], self.window.camera_view.styleSheet())
        self.assertIn(app_module.THEMES["graphite"]["accent_fg"], self.window.source_link.text())
        self.assertEqual(storage_module.load_settings()["theme"], "graphite")
        window = self.make_window()  # a new window starts in the saved theme
        try:
            self.assertEqual(window.theme_combo.currentData(), "graphite")
        finally:
            window.close()
            window.deleteLater()

    def test_accent_colour_applies_live_and_is_remembered(self):
        self.addCleanup(app_module.set_accent, "")
        self.addCleanup(self.qt_app.setStyleSheet, "")
        self.assertEqual(app_module.current_accent(), "")
        self.assertTrue(self.window.accent_swatches[0].isChecked())  # theme default
        pink = next(sw for sw in self.window.accent_swatches if sw.color == "#db2777")
        pink.click()
        self.assertEqual(app_module.current_accent(), "#db2777")
        self.assertTrue(pink.isChecked())
        self.assertIn("#db2777", self.qt_app.styleSheet())
        self.assertEqual(storage_module.load_settings()["accent_color"], "#db2777")
        window = self.make_window()  # a new window starts with the saved accent
        try:
            self.assertEqual(app_module.current_accent(), "#db2777")
        finally:
            window.close()
            window.deleteLater()
        self.window.accent_swatches[0].click()
        self.assertEqual(app_module.current_accent(), "")
        self.assertIn(app_module.THEMES["light"]["accent"], self.qt_app.styleSheet())

    def test_custom_accent_from_colour_dialog(self):
        self.addCleanup(app_module.set_accent, "")
        with patch.object(app_module.QColorDialog, "getColor", return_value=app_module.QColor("#ffcc00")):
            self.window.choose_accent_color()
        self.assertEqual(app_module.current_accent(), "#ffcc00")
        self.assertTrue(self.window.custom_swatch.isChecked())
        self.assertEqual(self.window.custom_swatch.color, "#ffcc00")
        self.assertEqual(app_module.theme()["on_accent"], "#111111")  # dark text on a light button
        with patch.object(app_module.QColorDialog, "getColor", return_value=app_module.QColor()):
            self.window.choose_accent_color()  # cancelled: nothing changes
        self.assertEqual(app_module.current_accent(), "#ffcc00")

    def test_every_accent_fits_every_theme(self):
        self.addCleanup(app_module.set_theme, app_module.DEFAULT_THEME)
        self.addCleanup(app_module.set_accent, "")
        self.assertEqual(app_module.set_accent("not a colour"), "")
        for name in app_module.THEMES:
            app_module.set_theme(name)
            dark = app_module._luma(app_module.THEMES[name]["bg"]) < 0.5
            for _, color in app_module.ACCENT_PRESETS + (("黄", "#ffe066"),):
                app_module.set_accent(color)
                palette = app_module.theme()
                self.assertNotIn("$", app_module.style_sheet())
                # link text stays readable on the page background
                gap = abs(app_module._luma(palette["accent_fg"]) - app_module._luma(palette["bg"]))
                self.assertGreater(gap, 0.25, (name, color, dark))

    def test_every_theme_fills_every_colour(self):
        self.addCleanup(app_module.set_theme, app_module.DEFAULT_THEME)
        keys = set(app_module.THEMES[app_module.DEFAULT_THEME])
        for name, palette in app_module.THEMES.items():
            self.assertEqual(set(palette), keys, name)
            app_module.set_theme(name)
            self.assertNotIn("$", app_module.style_sheet(), name)
        self.assertEqual(app_module.set_theme("no-such-theme"), app_module.DEFAULT_THEME)


if __name__ == "__main__":
    unittest.main()
