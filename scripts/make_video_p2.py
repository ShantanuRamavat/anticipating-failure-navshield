"""Phase 2 demo video: overhead frames + overlay (risk p, shield state, risk-over-time strip),
with title cards between segments.

  python scripts/make_video_p2.py --out results/phase2/phase2_demo.mp4 \
      --seg "results/p2/video/ep12_none|No shield (B1): predictor only monitors" \
      --seg "results/p2/video/ep12_cnn|Learned shield, tau = 0.5" ...
Each segment directory holds one recorded episode (steps.csv, episodes.csv, frames/).
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_video import OUTCOME_COLORS, draw_state  # noqa: E402

W = 720
FONT = cv2.FONT_HERSHEY_SIMPLEX


def card(lines, n):
    img = np.full((90 + W + 130, W, 3), 25, np.uint8)
    y = 330
    for i, (txt, sc) in enumerate(lines):
        size = cv2.getTextSize(txt, FONT, sc, 2 if i == 0 else 1)[0]
        cv2.putText(img, txt, ((W - size[0]) // 2, y), FONT, sc, (240, 240, 240) if i == 0 else (190, 190, 190),
                    2 if i == 0 else 1, cv2.LINE_AA)
        y += int(55 * sc) + 10
    return [img] * n


def strip(steps_ep, row, tau, kind):
    """Risk (learned: p in [0,1]; distance: front range) over the episode so far."""
    h = 130
    img = np.full((h, W, 3), 245, np.uint8)
    hist = steps_ep[steps_ep.step <= row.step]
    r = pd.to_numeric(hist.risk, errors="coerce").to_numpy()
    n_max = max(int(steps_ep.step.max()) + 1, 50)
    x0, x1, y0, y1 = 50, W - 15, h - 22, 12

    def px(i, v):
        return int(x0 + (x1 - x0) * i / n_max), int(y0 - (y0 - y1) * np.clip(v, 0, 1))

    cv2.rectangle(img, (x0, y1), (x1, y0), (215, 215, 215), 1)
    act = hist.shield_active.to_numpy()
    for i in np.flatnonzero(act):
        a, _ = px(i, 0)
        b, _ = px(i + 1, 0)
        cv2.rectangle(img, (a, y1), (b, y0), (200, 205, 250), -1)
    if kind == "learned" and np.isfinite(r).any():
        ty = px(0, tau)[1]
        cv2.line(img, (x0, ty), (x1, ty), (60, 60, 200), 1, cv2.LINE_AA)
        cv2.putText(img, f"tau={tau:g}", (x1 - 70, ty - 4), FONT, 0.4, (60, 60, 200), 1, cv2.LINE_AA)
        pts = np.array([px(i, v) for i, v in enumerate(r) if np.isfinite(v)], np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, (150, 70, 20), 2, cv2.LINE_AA)
        label = "predicted collision risk p"
    else:
        mr = hist.min_range.to_numpy() / 1.0
        pts = np.array([px(i, v) for i, v in enumerate(mr)], np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, (40, 140, 40), 2, cv2.LINE_AA)
        label = "min lidar range (m, 0-1 m)"
    cv2.putText(img, label + "   (shaded = shield override)", (x0, h - 5), FONT, 0.42, (70, 70, 70), 1, cv2.LINE_AA)
    cv2.putText(img, "1", (30, y1 + 5), FONT, 0.4, (90, 90, 90), 1)
    cv2.putText(img, "0", (30, y0 + 4), FONT, 0.4, (90, 90, 90), 1)
    return img


def segment(run_dir, title, tau, fps):
    steps = pd.read_csv(os.path.join(run_dir, "steps.csv"))
    ep_row = pd.read_csv(os.path.join(run_dir, "episodes.csv")).iloc[0]
    kind = "learned" if ep_row.shield in ("learned", "monitor") else ep_row.shield
    files = sorted(glob.glob(os.path.join(run_dir, "frames", "*.jpg")))
    st = steps.sim_t.to_numpy()
    out = []
    for f in files:
        t = int(os.path.basename(f)[:-4]) / 1000.0
        if t < st[0] - 0.05 or t > st[-1] + 0.05:
            continue
        i = int(np.clip(np.searchsorted(st, t), 0, len(st) - 1))
        row = steps.iloc[i]
        img = cv2.imread(f)
        if img is None:
            continue
        draw_state(img, steps, row)
        bar = np.full((90, W, 3), 30, np.uint8)
        cv2.putText(bar, title, (12, 24), FONT, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
        risk = pd.to_numeric(pd.Series([row.risk]), errors="coerce").iloc[0]
        rtxt = f"p={risk:.2f}" if kind == "learned" and np.isfinite(risk) else f"front/min range {row.min_range:.2f} m"
        where = "Phase 1 arena" if int(row.map_id) == 0 else f"test map {int(row.map_id)}"
        cv2.putText(bar, f"{where} | step {int(row.step):3d} t={row.t:5.1f}s | {rtxt} | "
                    f"cmd v={row.v_cmd:.2f} w={row.w_cmd:+.2f}", (12, 52), FONT, 0.47, (200, 200, 200), 1, cv2.LINE_AA)
        if row.shield_active:
            cv2.putText(bar, "SHIELD OVERRIDE: stop + rotate away", (12, 80), FONT, 0.55, (80, 80, 255), 2, cv2.LINE_AA)
        elif kind == "learned" and ep_row.shield == "monitor" and np.isfinite(risk) and risk > tau:
            cv2.putText(bar, "WARNING (p > tau) - monitor only, no override", (12, 80), FONT, 0.55, (60, 180, 255), 2,
                        cv2.LINE_AA)
        frame = np.vstack([bar, img, strip(steps, row, tau, kind)])
        out.append(frame)
        if row.done:
            c = OUTCOME_COLORS[ep_row.outcome]
            cv2.rectangle(frame, (0, 90), (W - 1, 90 + W - 1), c, 8)
            cv2.putText(frame, ep_row.outcome.upper(), (W // 2 - 90, 150), FONT, 1.3, c, 3, cv2.LINE_AA)
            out += [frame] * fps
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seg", action="append", required=True, help="dir|title[|card line 1|card line 2]")
    ap.add_argument("--intro", action="append", default=[])
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--fps", type=int, default=20)
    a = ap.parse_args()
    frames = []
    if a.intro:
        frames += card([(a.intro[0], 0.9)] + [(t, 0.6) for t in a.intro[1:]], a.fps * 4)
    for s in a.seg:
        parts = s.split("|")
        if len(parts) > 2:
            frames += card([(parts[2], 0.8)] + [(t, 0.55) for t in parts[3:]], int(a.fps * 2.5))
        run_dir, _, tau = parts[0].partition("@")       # "dir@0.3" overrides tau (e.g. for a monitor-only run)
        if not tau:
            ep_row = pd.read_csv(os.path.join(run_dir, "episodes.csv")).iloc[0]
            tau = ep_row.shield_param if ep_row.shield in ("learned", "monitor") else a.tau
        frames += segment(run_dir, parts[1], float(tau), a.fps)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    wr = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, frames[0].shape[1::-1])
    for f in frames:
        wr.write(f)
    wr.release()
    print(f"wrote {len(frames)} frames ({len(frames) / a.fps:.1f} s) to {a.out}")


if __name__ == "__main__":
    main()
