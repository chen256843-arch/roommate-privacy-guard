"""防动电脑: intruder decisions, silent mail and the macOS helpers (all offline)."""

from __future__ import annotations

import plistlib
import smtplib
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from privacy_guard import macos, mailer
from privacy_guard.intruder import IDLE, VERIFY, WAIT_UNLOCK, IntruderWatch


class IntruderWatchTests(unittest.TestCase):
    def feed(self, watch, start, end, step=0.5, **kw):
        fired = []
        t = start
        while t <= end + 1e-9:
            if watch.check(kw.get("owner", False), kw.get("stranger", True), kw.get("age", 0.5), t):
                fired.append(t)
            t += step
        return fired

    def test_sure_stranger_using_input_for_four_seconds(self):
        watch = IntruderWatch()
        self.assertEqual(self.feed(watch, 0.0, 3.5), [])
        self.assertEqual(self.feed(watch, 4.0, 6.0), [4.0])  # fires once

    def test_not_without_input_owner_or_sure_stranger(self):
        for kw in ({"age": 10.0}, {"age": None}, {"owner": True}, {"stranger": False}):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                self.assertEqual(self.feed(IntruderWatch(), 0.0, 10.0, **kw), [])

    def test_a_break_restarts_the_hold(self):
        watch = IntruderWatch()
        self.feed(watch, 0.0, 3.0)
        watch.check(False, False, 0.5, 3.5)  # side face for a moment
        self.assertEqual(self.feed(watch, 4.0, 7.0), [])
        self.assertEqual(self.feed(watch, 7.5, 8.0), [8.0])

    def test_unlock_only_counts_after_a_sleep_or_lock_screen(self):
        watch = IntruderWatch()
        watch.wait_unlock()
        self.assertFalse(watch.poll(False, False))  # just after pmset: still awake
        self.assertEqual(watch.phase, WAIT_UNLOCK)
        self.assertFalse(watch.poll(True, True))  # woke at the lock screen
        self.assertTrue(watch.poll(False, False))  # unlocked
        self.assertEqual(watch.phase, VERIFY)
        self.assertFalse(watch.poll(False, False))

    def test_wake_without_password_counts(self):
        watch = IntruderWatch()
        watch.wait_unlock()
        self.assertTrue(watch.poll(True, False))

    def test_grace_counts_only_working_camera_time(self):
        watch = IntruderWatch(grace=5.0)
        watch.wait_unlock(already_woke=True)
        watch.poll(False, False)
        self.assertFalse(watch.frame(0.0))
        self.assertFalse(watch.frame(30.0))  # camera stalled 30 s: counts 1 s
        t = 30.0
        done = False
        while not done:
            t += 0.5
            done = watch.frame(t)
        self.assertAlmostEqual(t, 34.0)
        watch.finish()
        self.assertEqual(watch.phase, IDLE)
        self.assertFalse(watch.frame(40.0))


class _FakeSMTP:
    instances = []

    def __init__(self, host, port, use_ssl, timeout, fail=None):
        self.args = (host, port, use_ssl, timeout)
        self.fail = fail
        self.calls = []
        _FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self, context=None):
        self.calls.append("starttls")

    def login(self, user, password):
        self.calls.append(("login", user, password))
        if self.fail == "auth":
            raise smtplib.SMTPAuthenticationError(535, b"bad")

    def send_message(self, message):
        if self.fail == "net":
            raise OSError("network down")
        self.calls.append(("send", message["To"]))


class MailerTests(unittest.TestCase):
    def setUp(self):
        _FakeSMTP.instances = []

    def test_addresses_and_servers(self):
        self.assertTrue(mailer.valid_address("a@qq.com"))
        for bad in ("", "a", "a@b", "a b@qq.com", "@qq.com", "a@@qq.com", "a@.com"):
            self.assertFalse(mailer.valid_address(bad), bad)
        self.assertEqual(mailer.smtp_server("x@QQ.com"), ("smtp.qq.com", 465, True))
        self.assertEqual(mailer.smtp_server("x@outlook.com"), ("smtp-mail.outlook.com", 587, False))
        self.assertEqual(mailer.smtp_server("x@school.edu"), ("smtp.school.edu", 465, True))
        self.assertEqual(mailer.smtp_server("x@qq.com", "mail.me", 587), ("mail.me", 587, False))

    def test_message_with_attachments(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo = Path(tmp) / "cam.jpg"
            photo.write_bytes(b"\xff\xd8jpeg")
            msg = mailer.build_message("a@qq.com", "b@qq.com", "主题", "正文",
                                       [photo, Path(tmp) / "missing.jpg"])
        files = [part.get_filename() for part in msg.iter_attachments()]
        self.assertEqual(files, ["cam.jpg"])
        self.assertEqual(msg["Subject"], "主题")

    def test_send_ssl_and_starttls(self):
        msg = mailer.build_message("a@qq.com", "b@qq.com", "s", "b")
        mailer.send(msg, "a@qq.com", "code", smtp_factory=lambda *a: _FakeSMTP(*a))
        mailer.send(msg, "a@outlook.com", "code", smtp_factory=lambda *a: _FakeSMTP(*a))
        ssl_client, tls_client = _FakeSMTP.instances
        self.assertEqual(ssl_client.args[:3], ("smtp.qq.com", 465, True))
        self.assertNotIn("starttls", ssl_client.calls)
        self.assertEqual(tls_client.calls[0], "starttls")
        self.assertIn(("send", "b@qq.com"), ssl_client.calls)

    def test_send_errors_are_readable(self):
        msg = mailer.build_message("a@qq.com", "b@qq.com", "s", "b")
        with self.assertRaisesRegex(mailer.MailError, "授权码"):
            mailer.send(msg, "a@qq.com", "code", smtp_factory=lambda *a: _FakeSMTP(*a, fail="auth"))
        with self.assertRaisesRegex(mailer.MailError, "发送失败"):
            mailer.send(msg, "a@qq.com", "code", smtp_factory=lambda *a: _FakeSMTP(*a, fail="net"))
        with self.assertRaisesRegex(mailer.MailError, "授权码"):
            mailer.send(msg, "a@qq.com", "")

    def test_outbox_keeps_and_resends(self):
        with tempfile.TemporaryDirectory() as tmp:
            outbox = Path(tmp) / "outbox"
            for n in range(2):
                mailer.queue_message(mailer.build_message("a@qq.com", "b@qq.com", f"s{n}", "b"), outbox)
            self.assertEqual(mailer.outbox_count(outbox), 2)
            sent = mailer.flush_outbox(outbox, "a@qq.com", "code",
                                       smtp_factory=lambda *a: _FakeSMTP(*a, fail="net"))
            self.assertEqual((sent, mailer.outbox_count(outbox)), (0, 2))
            sent = mailer.flush_outbox(outbox, "a@qq.com", "code", smtp_factory=lambda *a: _FakeSMTP(*a))
            self.assertEqual((sent, mailer.outbox_count(outbox)), (2, 0))

    def test_password_goes_through_stdin_never_argv(self):
        calls = []

        class Result:
            returncode, stdout, stderr = 0, "secret\n", ""

        def runner(args, stdin):
            calls.append((args, stdin))
            return Result()
        self.assertTrue(mailer.save_password("a@qq.com", "se cr\"et", runner))
        args, stdin = calls[0]
        self.assertEqual(args, ["/usr/bin/security", "-i"])
        self.assertIn('-w "se cr\\"et"', stdin)
        self.assertEqual(mailer.load_password("a@qq.com", runner), "secret")
        self.assertNotIn("secret", " ".join(calls[1][0]))
        self.assertFalse(mailer.save_password("a@qq.com", "中文", runner))
        self.assertFalse(mailer.save_password("a@qq.com", "", runner))
        self.assertEqual(len(calls), 2)


class MacHelperTests(unittest.TestCase):
    def test_agent_script_is_valid_shell_and_quotes_paths(self):
        import subprocess

        script = macos.launch_agent_script(Path("/A b/it's 隐私卫士.app"), Path("/tmp/x y/stamp"))
        self.assertIn("'/A b/it'\\''s 隐私卫士.app'", script)
        check = subprocess.run(["/bin/sh", "-n"], input=script, text=True, capture_output=True)
        self.assertEqual(check.returncode, 0, check.stderr)

    def test_agent_key_reads_seconds_not_microseconds(self):
        import re

        script = macos.launch_agent_script(Path("/A.app"), Path("/tmp/s"))
        pattern = re.search(r"sed -E 's/(.*?)/\\1/'", script).group(1)
        sample = "{ sec = 1796271169, usec = 399047 } Wed Dec  2 21:12:49 2026"
        self.assertEqual(re.sub(pattern.replace("([0-9]+)", "([0-9]+)"), r"\1", sample), "1796271169")

    def test_agent_script_starts_only_when_needed(self):
        import json
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            for n, (settings, expect) in enumerate([
                ({}, False), ({"autostart": True}, True), ({"lockdown_pending": True}, False),
                ({"lockdown_pending": True, "intruder_enabled": True}, True),
            ]):
                sfile = Path(tmp) / f"s {n}.json"
                sfile.write_text(json.dumps(settings))
                script = macos.launch_agent_script(Path("/tmp/PGNotRunning.app"), Path(tmp) / f"st{n}", sfile)
                script = script.replace("exec /usr/bin/open -g -a", "echo OPEN")
                run = lambda: subprocess.run(["/bin/sh", "-c", script], capture_output=True, text=True).stdout
                self.assertEqual("OPEN" in run(), expect, settings)
                self.assertNotIn("OPEN", run())  # once per boot / login / wake

    def test_sleep_watcher(self):
        gaps = iter([100.0, 100.5, 101.0, 400.0, 400.2])
        watcher = macos.SleepWatcher(gap_fn=lambda: next(gaps))
        self.assertEqual([watcher.woke() for _ in range(4)], [False, False, True, False])

    def test_sleep_now_runs_pmset(self):
        seen = []
        self.assertTrue(macos.sleep_now(runner=seen.append))
        self.assertEqual(seen, [["/usr/bin/pmset", "sleepnow"]])

        def broken(_):
            raise OSError("no pmset")
        self.assertFalse(macos.sleep_now(runner=broken))

    def test_login_agent_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "LaunchAgents" / "x.plist"
            self.assertFalse(macos.install_launch_agent(None, path))  # not an app: nothing
            self.assertFalse(path.exists())
            self.assertTrue(macos.install_launch_agent(Path("/Applications/隐私卫士.app"), path))
            data = plistlib.loads(path.read_bytes())
            self.assertTrue(data["RunAtLoad"])
            self.assertEqual(data["StartInterval"], 30)  # also runs right after a wake
            self.assertEqual(data["ProgramArguments"][:2], ["/bin/sh", "-c"])
            script = data["ProgramArguments"][2]
            self.assertIn("open -g -a '/Applications/隐私卫士.app' --args " + macos.LOGIN_ARG, script)
            self.assertIn("pgrep -f '隐私卫士.app/Contents/MacOS/'", script)  # never twice
            self.assertIn("kern.waketime", script)
            self.assertIn("plutil -extract", script)  # nothing is started when not needed
            macos.remove_launch_agent(path)
            self.assertFalse(path.exists())
            macos.remove_launch_agent(path)  # twice is fine


if __name__ == "__main__":
    unittest.main()
