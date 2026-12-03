"""macOS-specific pieces: mute bookkeeping, multi-display stitching, CGImage
conversion and the trash check. Nothing here mutes the real Mac, captures
the real screen or opens a camera/microphone."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from privacy_guard import macos

MAC = sys.platform == "darwin"


class FakeOsascript:
    def __init__(self, muted=False):
        self.muted = muted
        self.scripts = []

    def __call__(self, script):
        self.scripts.append(script)
        if script.startswith("output muted"):
            return "true" if self.muted else "false"
        if script.endswith("muted true"):
            self.muted = True
        elif script.endswith("muted false"):
            self.muted = False
        return ""


class SystemMuteTests(unittest.TestCase):
    def test_mutes_then_restores(self):
        fake = FakeOsascript()
        mute = macos.SystemMute(runner=fake)
        mute.mute(background=False)
        self.assertTrue(fake.muted)
        self.assertTrue(mute.muted_by_us)
        mute.unmute(background=False)
        self.assertFalse(fake.muted)
        self.assertFalse(mute.muted_by_us)

    def test_already_muted_stays_muted(self):
        fake = FakeOsascript(muted=True)
        mute = macos.SystemMute(runner=fake)
        mute.mute(background=False)
        mute.unmute(background=False)
        self.assertTrue(fake.muted)  # the user muted it; we never unmute
        self.assertFalse(any(s.endswith("muted false") for s in fake.scripts))

    def test_repeated_mute_runs_once_and_unmute_without_mute_is_noop(self):
        fake = FakeOsascript()
        mute = macos.SystemMute(runner=fake)
        mute.unmute(background=False)
        self.assertEqual(fake.scripts, [])
        mute.mute(background=False)
        mute.mute(background=False)
        self.assertEqual(sum(s.endswith("muted true") for s in fake.scripts), 1)

    def test_osascript_failure_is_swallowed(self):
        def broken(script):
            raise OSError("no osascript")

        mute = macos.SystemMute(runner=broken)
        mute.mute(background=False)
        mute.unmute(background=False)
        self.assertFalse(mute.muted_by_us)


class FakeRunningApp:
    def __init__(self, bundle, pid, hidden=False):
        self.bundle, self.pid, self.hidden = bundle, pid, hidden
        self.calls = []

    def bundleIdentifier(self):
        return self.bundle

    def processIdentifier(self):
        return self.pid

    def isHidden(self):
        return self.hidden

    active = False

    def isActive(self):
        return self.active

    def hide(self):  # like the real API: works, but reports NO for other apps
        self.calls.append("hide")
        self.hidden = True
        return False

    def unhide(self):
        self.calls.append("unhide")
        self.hidden = False
        return False

    def activateWithOptions_(self, options):
        self.calls.append("activate")
        return False


class FakeWorkspace:
    def __init__(self, apps, front):
        self.apps, self.front = apps, front

    def runningApplications(self):
        return self.apps

    def frontmostApplication(self):
        return self.front


class AppHiderTests(unittest.TestCase):
    def test_hides_and_restores_even_though_the_api_reports_failure(self):
        mirror = FakeRunningApp("com.apple.ScreenContinuity", 501)
        other = FakeRunningApp("com.example.notes", 502)
        hider = macos.AppHider(workspace=FakeWorkspace([mirror, other], mirror))
        hider.remember_front()
        self.assertEqual(hider.hide(), 1)
        self.assertTrue(mirror.hidden)
        self.assertEqual(other.calls, [])
        self.assertTrue(hider.restore())  # windows move: keep the cover up a moment
        self.assertFalse(mirror.hidden)
        self.assertEqual(mirror.calls, ["hide", "unhide", "activate"])  # back to the video

    def test_front_app_still_active_is_not_switched_again(self):
        notes = FakeRunningApp("com.example.notes", 502)
        notes.active = True  # the cover never took focus away (non-activating)
        hider = macos.AppHider(workspace=FakeWorkspace([notes], notes))
        hider.remember_front()
        self.assertFalse(hider.restore())  # nothing moves, cover can go at once
        self.assertEqual(notes.calls, [])

    def test_app_hidden_by_the_user_is_left_hidden(self):
        mirror = FakeRunningApp("com.apple.ScreenContinuity", 501, hidden=True)
        hider = macos.AppHider(workspace=FakeWorkspace([mirror], None))
        self.assertEqual(hider.hide(), 0)
        hider.restore()
        self.assertTrue(mirror.hidden)
        self.assertEqual(mirror.calls, [])

    def test_quick_repeat_hides_once_and_still_restores(self):
        mirror = FakeRunningApp("com.apple.ScreenContinuity", 501)
        hider = macos.AppHider(workspace=FakeWorkspace([mirror], None))
        hider.hide()
        mirror.hidden = False  # hidden state not updated yet (asynchronous)
        hider.hide()
        self.assertEqual(mirror.calls.count("hide"), 1)
        hider.restore()
        self.assertFalse(mirror.hidden)
        hider.restore()  # nothing left to do
        self.assertEqual(mirror.calls.count("unhide"), 1)

    def test_this_app_is_never_remembered_as_front(self):
        import os

        me = FakeRunningApp("com.roommate.privacyguard", os.getpid())
        hider = macos.AppHider(workspace=FakeWorkspace([me], me))
        hider.remember_front()
        hider.restore()
        self.assertEqual(me.calls, [])


class StitchTests(unittest.TestCase):
    def test_single_display_is_returned_as_is(self):
        image = np.full((20, 30, 3), 7, np.uint8)
        self.assertIs(macos._stitch([(0, 0, 15, 10, image)]), image)

    def test_two_displays_side_by_side_at_retina_scale(self):
        left = np.full((20, 40, 3), 50, np.uint8)  # 2x of 20x10 points
        right = np.full((10, 20, 3), 200, np.uint8)  # 1x display, 20x10 points
        canvas = macos._stitch([(0, 0, 20, 10, left), (20, 0, 20, 10, right)])
        self.assertEqual(canvas.shape, (20, 80, 3))
        self.assertEqual(int(canvas[5, 5, 0]), 50)
        self.assertEqual(int(canvas[5, 60, 0]), 200)  # upscaled to the 2x density

    def test_display_above_main_with_negative_origin(self):
        main = np.full((10, 10, 3), 1, np.uint8)
        top = np.full((10, 10, 3), 2, np.uint8)
        canvas = macos._stitch([(0, 0, 10, 10, main), (0, -10, 10, 10, top)])
        self.assertEqual(canvas.shape, (20, 10, 3))
        self.assertEqual(int(canvas[0, 0, 0]), 2)
        self.assertEqual(int(canvas[19, 0, 0]), 1)


@unittest.skipUnless(MAC, "macOS only")
class CoreGraphicsTests(unittest.TestCase):
    def test_cgimage_with_padded_rows_converts_to_bgr(self):
        import Quartz

        width, height = 13, 5  # odd width -> padded bytes-per-row
        space = Quartz.CGColorSpaceCreateDeviceRGB()
        context = Quartz.CGBitmapContextCreate(
            None, width, height, 8, 0, space,
            Quartz.kCGImageAlphaPremultipliedFirst | Quartz.kCGBitmapByteOrder32Little)
        Quartz.CGContextSetRGBFillColor(context, 1.0, 0.0, 0.0, 1.0)  # red
        Quartz.CGContextFillRect(context, Quartz.CGRectMake(0, 0, width, height))
        image = Quartz.CGBitmapContextCreateImage(context)
        bgr = macos._cgimage_to_bgr(image)
        self.assertEqual(bgr.shape, (height, width, 3))
        self.assertEqual(tuple(int(v) for v in bgr[2, 12]), (0, 0, 255))

    def test_local_folder_has_trash(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertTrue(macos.has_trash(Path(tmp) / "not-yet" / "x.mp4"))

    def test_permission_checks_never_prompt_and_return_known_values(self):
        self.assertIn(macos.media_status("camera"),
                      {"authorized", "denied", "restricted", "undetermined"})
        self.assertIsInstance(macos.screen_capture_allowed(), bool)

    def test_screen_grab_without_permission_raises_clear_error(self):
        from unittest.mock import patch

        with patch.object(macos, "screen_capture_allowed", return_value=False):
            with self.assertRaises(PermissionError) as ctx:
                macos.grab_screen()
        self.assertIn("录屏", str(ctx.exception))

    def test_writer_rejects_bad_sizes_and_rates(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(macos.WriterError):
                macos.AVVideoWriter(Path(tmp) / "a.mp4", 63, 48)
            with self.assertRaises(macos.WriterError):
                macos.AVVideoWriter(Path(tmp) / "b.mp4", 64, 48, audio_rate=16000)

    def test_writer_abort_leaves_no_temp_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            writer = macos.AVVideoWriter(Path(tmp) / "c.mp4", 64, 48, audio_rate=48000)
            writer.write_frame(np.zeros((48, 64, 3), np.uint8))
            writer.abort()
            self.assertEqual([p.name for p in Path(tmp).iterdir() if p.is_dir()], [])


if __name__ == "__main__":
    unittest.main()
