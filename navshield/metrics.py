"""Shared metric helpers.

Warning lead time (TA feedback 2) is measured separately from the prediction horizon k:
for an episode that ends in a collision at control step T, the *first warning* is the
first step of the uninterrupted run of alarms that leads into the collision (gaps of up to
`max_gap` silent steps are bridged so one flickering step does not reset the clock).
lead time = time of contact - decision time of that first warning step.
A collision with no alarm at step T or T-1 is a *missed* collision (lead time 0)."""
import numpy as np


def warning_onset(alarms, T, max_gap=2):
    """alarms: bool array over steps 0..T of one episode. Returns onset index or None (missed)."""
    a = np.asarray(alarms[:T + 1], bool)
    if not (a[T] or (T >= 1 and a[T - 1])):
        return None
    i, gap = T, 0
    onset = T if a[T] else T - 1
    while i >= 0:
        if a[i]:
            onset, gap = i, 0
        else:
            gap += 1
            if gap > max_gap:
                break
        i -= 1
    return onset


def lead_time_s(alarms, T, t_contact, dt=0.1, max_gap=2):
    on = warning_onset(alarms, T, max_gap)
    if on is None:
        return 0.0, False
    return max(t_contact - on * dt, 0.0), True
