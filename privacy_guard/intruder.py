"""防动电脑: when someone else uses the Mac, mail evidence and put it to sleep.

The decisions live here, free of Qt and macOS, so they can be tested:

* **Catching someone** is deliberately hard to trigger, so it never fires on
  you: a face must be a *sure* stranger (front face, low score; a side face or
  a borderline score is "can't tell" and does not count), alone, with nobody
  recognized as you, while the keyboard / trackpad is being used, for
  :attr:`IntruderWatch.hold` seconds in a row.
* **After that sleep**, the lockdown stays on. When the Mac is unlocked again
  a camera photo + screenshot is mailed, then you have :attr:`grace` seconds
  of working camera to be recognized once (any single match is enough). If
  you are not, the Mac sleeps again; after :attr:`max_sleeps` such sleeps in a
  row it stops sleeping (and says so by mail), so bad light can never lock you
  out of your own Mac for good.
"""

from __future__ import annotations

from .policy import HoldTrigger

IDLE = "idle"
WAIT_UNLOCK = "wait_unlock"  # slept for an intruder; waiting for the Mac to be opened
VERIFY = "verify"  # opened again: is it you?


class IntruderWatch:
    def __init__(self, hold: float = 4.0, input_recent: float = 3.0, grace: float = 20.0,
                 max_sleeps: int = 3) -> None:
        self.hold = float(hold)
        self.input_recent = float(input_recent)
        self.grace = float(grace)
        self.max_sleeps = int(max_sleeps)
        self.trigger = HoldTrigger(on_seconds=self.hold, off_seconds=0.0)
        self.phase = IDLE
        self.woke = False  # a sleep or lock screen was seen since WAIT_UNLOCK began
        self.verify_seen = 0.0  # seconds of working camera during VERIFY
        self._last_frame: float | None = None

    # ---- catching someone ----------------------------------------------------
    @staticmethod
    def using(owner_present, stranger_alone, input_age, input_recent) -> bool:
        return (bool(stranger_alone) and owner_present is not True
                and input_age is not None and input_age <= input_recent)

    def check(self, owner_present, stranger_alone, input_age, now: float) -> bool:
        """Feed one analysis; True once (on the rising edge) when it is time to act."""
        was = self.trigger.active
        active = self.trigger.update(
            self.using(owner_present, stranger_alone, input_age, self.input_recent), now)
        return active and not was

    # ---- lockdown phases -----------------------------------------------------
    def wait_unlock(self, already_woke: bool = False) -> None:
        self.phase = WAIT_UNLOCK
        self.woke = bool(already_woke)
        self.trigger.reset()

    def poll(self, woke: bool, locked: bool) -> bool:
        """System poll while waiting; True when the Mac has just been opened again.

        Right after ``pmset sleepnow`` the Mac is still awake for a moment, so
        "unlocked" only counts after a sleep or the lock screen was seen.
        """
        if self.phase != WAIT_UNLOCK:
            return False
        if woke or locked:
            self.woke = True
        if self.woke and not locked:
            self.phase = VERIFY
            self.verify_seen = 0.0
            self._last_frame = None
            return True
        return False

    def frame(self, now: float) -> bool:
        """Count camera time during VERIFY; True once the grace time is used up."""
        if self.phase != VERIFY:
            return False
        if self._last_frame is not None and now > self._last_frame:
            self.verify_seen += min(1.0, now - self._last_frame)  # a stall is not grace
        self._last_frame = now
        return self.verify_seen >= self.grace

    def finish(self) -> None:
        self.phase = IDLE
        self.woke = False
        self.trigger.reset()
