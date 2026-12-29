"""A causal release detector for the B601-DM experiment. No device API."""

from collections import deque

import numpy as np

COLORS = ("blue", "orange")


class TransferGate:
    """Check one raw observation before each action, even within a queued chunk.

    q is a measured state in motor degrees. w is a pair of area fractions
    in blue, orange order, obtained from the unmodified wrist image.
    A stop is irreversible for this request. It says nothing about landing.
    """

    def __init__(self, target):
        if target not in COLORS:
            raise ValueError("Unknown target")
        self.target = target
        self.index = -1
        self.phase = "waiting_open"
        self.window = deque(maxlen=100)
        self.held = self.release = self.stop = self.color = self.reason = None
        self.baseline = None
        self.open_count = self.free = self.low = self.missing = 0

    def latch(self, reason):
        self.stop = self.index
        self.reason = reason
        self.phase = "inhibit"
        return False

    def update(self, index, q, w):
        if self.stop is not None:
            return False
        if index != self.index + 1:
            raise ValueError("Out-of-order observation")
        self.index = index
        q, w = np.asarray(q), np.asarray(w)
        if (q.shape != (7,) or w.shape != (2,) or q.dtype.kind not in "fiu"
                or w.dtype.kind not in "fiu" or not np.isfinite(q).all()
                or not np.isfinite(w).all() or np.any(w < 0) or np.any(w > 1)):
            return self.latch("invalid_observation")

        opening = -float(q[6])
        if self.phase == "waiting_open":
            if opening >= 150:
                self.phase = "seeking"

        elif self.phase == "seeking":
            j = int(np.argmax(w))
            if 45 < opening < 112 and w[j] > .32 and float(w[j]) - float(w[1-j]) > .2:
                if self.window and self.window[-1][0] != j:
                    self.window.clear()
                self.window.append((j, opening, q[1:4].astype(float)))
                if len(self.window) >= 10:
                    recent = np.array([x[1] for x in list(self.window)[-10:]])
                    travel = np.ptp(np.array([x[2] for x in self.window]), axis=0)
                    if np.ptp(recent) < 9 and np.max(travel) > 7:
                        self.held = index
                        self.color = COLORS[j]
                        self.baseline = float(np.median(recent))
                        self.phase = "carrying"
            else:
                self.window.clear()

        elif self.phase == "carrying":
            # A relative criterion catches release without a full opening.
            self.open_count = self.open_count + 1 if opening >= max(110, self.baseline + 35) else 0
            self.low = self.low + 1 if opening < 32 else 0
            self.missing = self.missing + 1 if w[COLORS.index(self.color)] < .23 else 0
            if self.missing >= 30 or self.low >= 5:
                return self.latch("lost_object_review")
            if self.open_count >= 2:
                self.release = index
                self.phase = "release_seen"

        elif self.phase == "release_seen":
            self.free = self.free + 1 if w[COLORS.index(self.color)] < .23 else 0
            if self.free >= 5:
                return self.latch("released_target" if self.color == self.target else "released_other")
            if index - self.release >= 75:
                return self.latch("uncertain_release_review")
        return True

    def report(self):
        return dict(held=self.held, held_color=self.color, opening=self.release,
                    clear_stop=self.stop, reason=self.reason or "no_confirmed_transfer",
                    phase=self.phase)

