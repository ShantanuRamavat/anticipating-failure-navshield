"""Assemble overhead-camera frames from one or more recorded runs into an MP4 with a status overlay.

  python scripts/make_video.py results/webots/reactive_s7_video results/webots/random_s7_video \
      --out results/phase1/phase1_demo.mp4
"""
import argparse
import glob
import os

import cv2
import numpy as np
import pandas as pd

OUTCOME_COLORS = {"goal": (75, 157, 42), "collision": (91, 73, 209), "timeout": (141, 141, 141)}


def frames_for_run(run_dir):
    steps = pd.read_csv(os.path.join(run_dir, "steps.csv"))
    eps = pd.read_csv(os.path.join(run_dir, "episodes.csv")).set_index("episode")
    pol = eps.policy.iloc[0]
    files = sorted(glob.glob(os.path.join(run_dir, "frames", "*.jpg")))
    st = steps.sim_t.to_numpy()
    for f in files:
        t = int(os.path.basename(f)[:-4]) / 1000.0
        if t < st[0] or t > st[-1] + 0.05:
            continue  # between episodes / settling
        i = int(np.clip(np.searchsorted(st, t), 0, len(st) - 1))
        row = steps.iloc[i]
        ep = int(row.episode)
        img = cv2.imread(f)
        if img is None:
            continue
        draw_state(img, steps[steps.episode == ep], row)
        yield img, pol, ep, row, eps.loc[ep, "outcome"], bool(row.done)


PX_PER_M = (720 / 2) / np.tan(0.5) / 8.0  # camera fov 1.0 rad, 8 m above the floor


def w2p(x, y):
    """World (x, y) -> overhead pixel. Image up = +x world, image left = +y world."""
    return int(round(360 - y * PX_PER_M)), int(round(360 - x * PX_PER_M))


def draw_state(img, steps_ep, row):
    trail = steps_ep[steps_ep.step <= row.step]
    pts = np.array([w2p(x, y) for x, y in zip(trail.gt_x, trail.gt_y)], np.int32)
    if len(pts) > 1:
        cv2.polylines(img, [pts], False, (180, 90, 30), 2, cv2.LINE_AA)
    cx, cy = w2p(row.gt_x, row.gt_y)
    for i in range(16):  # the 16 lidar sectors the policy actually sees
        a = row.gt_th + i * 2 * np.pi / 16
        r = row[f"lidar_{i:02d}"]
        ex, ey = w2p(row.gt_x + r * np.cos(a), row.gt_y + r * np.sin(a))
        col = (60, 60, 220) if r < 0.45 else (60, 180, 60)
        cv2.line(img, (cx, cy), (ex, ey), col, 1, cv2.LINE_AA)
    gx, gy = w2p(row.goal_x, row.goal_y)
    cv2.circle(img, (gx, gy), int(0.2 * PX_PER_M), (40, 160, 40), 2, cv2.LINE_AA)


def overlay(img, pol, ep, row, outcome, done):
    h, w = img.shape[:2]
    bar = np.full((70, w, 3), 30, np.uint8)
    cv2.putText(bar, f"{pol} policy  |  episode {ep}  |  step {int(row.step):3d}  t={row.t:5.1f} s",
                (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(bar, f"goal dist {row.goal_dist:4.2f} m   min lidar {row.min_range:4.2f} m   "
                f"cmd v={row.v_cmd:.2f} w={row.w_cmd:+.2f}", (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (200, 200, 200), 1, cv2.LINE_AA)
    out = np.vstack([bar, img])
    if done:
        c = OUTCOME_COLORS[outcome]
        cv2.rectangle(out, (0, 70), (w - 1, out.shape[0] - 1), c, 8)
        cv2.putText(out, outcome.upper(), (w // 2 - 80, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, c, 3, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=20)
    a = ap.parse_args()
    writer = None
    n = 0
    for run in a.runs:
        held = set()
        for img, pol, ep, row, outcome, done in frames_for_run(run):
            if done and ep in held:
                continue
            frame = overlay(img, pol, ep, row, outcome, done)
            if writer is None:
                os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
                writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, frame.shape[1::-1])
            reps = 1
            if done:  # hold the end-of-episode frame for a second
                held.add(ep)
                reps = a.fps
            for _ in range(reps):
                writer.write(frame)
                n += 1
    if writer:
        writer.release()
    print(f"wrote {n} frames ({n / a.fps:.1f} s at {a.fps} fps, 2x sim speed) to {a.out}")


if __name__ == "__main__":
    main()
