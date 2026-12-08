"""Presentation video for Phase 2 (1920 x 1080, H.264).

  python scripts/make_video_final.py [--out results/phase2/phase2_presentation.mp4]

Uses the recorded runs in results/p2/video/ (overhead frames + step logs). Before every run a title card
says what the run is (setup, configuration, what to watch). During a run the arena is on the left and an
information panel on the right shows the run, time, command, live risk / range, shield state and the risk
history. Playback is 3x real time, with real-time slow motion around warnings, shield interventions and contact.
Ends with a synchronised side-by-side replay of the corridor case and a results summary (numbers read from the
result JSON files).
"""
import argparse
import glob
import json
import os
import subprocess

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = os.path.join(ROOT, "results", "p2", "video")
W, H, FPS = 1920, 1080, 30
BASE_SPEED = 3                  # recorded frames are 100 ms apart: 1 output frame each = 3x real time at 30 fps
ARENA, AX, AY = 1000, 40, 40    # arena image size and position
PX, PW = 1090, 790              # right panel x and width

BG, PANEL, INK, MUTED = (17, 21, 28), (28, 34, 44), (236, 240, 245), (150, 160, 175)
RED, GREEN, AMBER, BLUE, ORANGE = (232, 76, 61), (46, 184, 92), (245, 166, 35), (66, 135, 245), (240, 140, 50)
FONT_DIR = "C:/Windows/Fonts"


def font(size, bold=False):
    for name in (("segoeuib.ttf", "arialbd.ttf") if bold else ("segoeui.ttf", "arial.ttf")):
        p = os.path.join(FONT_DIR, name)
        if os.path.isfile(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


F = {k: font(*v) for k, v in {"h0": (76, True), "h1": (54, True), "h2": (40, True), "h3": (30, True), "b": (30, False),
                               "s": (24, False), "sb": (24, True), "xs": (20, False), "big": (64, True)}.items()}

# ---- the runs ----------------------------------------------------------------------------------------------
RUNS = [
    dict(dir="s102_ep67_none", kind="monitor", tau=0.3, n=1, title="No shield (baseline B1)",
         where="Held-out test map 56  ·  seed 102, episode 67",
         card=["Map never seen during training (test split)",
               "Reactive navigation policy drives alone",
               "Learned predictor runs in the background as a monitor only (τ = 0.3): it never overrides"],
         watch="The risk curve climbs just before the robot is hit by a moving cylinder"),
    dict(dir="s102_ep67_cnn03", kind="learned", tau=0.3, n=2, title="Learned shield (1D-CNN, τ = 0.3)",
         where="Held-out test map 56  ·  seed 102, episode 67",
         card=["Same map, start, goal and obstacle timing as Run 1",
               "If predicted risk p > 0.3, the shield takes over: stop and rotate away from the closest obstacle",
               "Control returns to the policy once the risk has cleared",
               "Why τ = 0.3 and not 0.5 (Part 2, sweep): in this recording the risk peaks at {peak1:.2f} before the "
               "impact (Run 1), so a 0.5 shield would never step in"],
         watch="Two short interventions, then the robot reaches the goal"),
    dict(dir="p1_ep70_none", kind="monitor", tau=0.5, n=3, title="No shield (baseline B1)",
         where="Phase 1 arena  ·  Phase 1 seed 0, episode 70",
         card=["One of the 8 Phase 1 collisions at the corridor crossing, replayed exactly",
               "Reactive policy alone; the learned predictor only monitors (τ = 0.5)",
               "The orange cylinder on the left moves up and down across the corridor"],
         watch="The predictor warns 2.1 s before impact; the cylinder arrives from the side"),
    dict(dir="p1_ep70_cnn", kind="learned", tau=0.5, n=4, title="Learned shield (1D-CNN, τ = 0.5)",
         where="Phase 1 arena  ·  Phase 1 seed 0, episode 70",
         card=["Same episode as Run 3",
               "Shield recovery (same for every shield): stop and rotate away",
               "The warning comes early - but what does stopping do here?"],
         watch="The robot stops in the cylinder's path and the cylinder runs into it"),
    dict(dir="p1_ep70_dist", kind="distance", d=0.30, n=5, title="Distance shield (B2, d = 0.30 m)",
         where="Phase 1 arena  ·  Phase 1 seed 0, episode 70",
         card=["Same episode as Runs 3 and 4",
               "Triggers when the closest return in the 5 front lidar sectors is under 0.30 m",
               "Same recovery and release logic as the learned shield"],
         watch="It reacts only to obstacles ahead; in this episode the changed timing lets the robot pass"),
]
FRONT = [14, 15, 0, 1, 2]
PX_PER_M = (720 / 2) / np.tan(0.5) / 8.0
SCALE = ARENA / 720.0


def w2p(x, y):
    return int(round((360 - y * PX_PER_M) * SCALE)), int(round((360 - x * PX_PER_M) * SCALE))


# ---- helpers ------------------------------------------------------------------------------------------------
def load_run(r):
    d = os.path.join(V, r["dir"])
    s = pd.read_csv(os.path.join(d, "steps.csv"))
    e = pd.read_csv(os.path.join(d, "episodes.csv")).iloc[0]
    s["risk"] = pd.to_numeric(s.risk, errors="coerce")
    s["front"] = s[[f"lidar_{i:02d}" for i in FRONT]].min(axis=1)
    files = sorted(glob.glob(os.path.join(d, "frames", "*.jpg")))
    st = s.sim_t.to_numpy()
    frames = []
    for f in files:
        t = int(os.path.basename(f)[:-4]) / 1000.0
        if st[0] - 0.05 <= t <= st[-1] + 0.05:
            frames.append((f, int(np.clip(np.searchsorted(st, t), 0, len(st) - 1))))
    # slow-motion windows: around warnings (monitor), shield onsets and contact
    ev = s[s.shield_onset == 1].t.tolist()
    if r["kind"] == "monitor":
        w = s[s.risk > r["tau"]].t
        if len(w):
            ev.append(float(w.iloc[0]))
    win = [(t - 1.5, t + 1.2) for t in ev]
    if e.outcome == "collision":
        win.append((float(s.t.iloc[-1]) - 3.0, float(s.t.iloc[-1]) + 1))
    return dict(r, steps=s, ep=e, frames=frames, slow=win)


def to_pil(a):
    return Image.fromarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))


def to_bgr(im):
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def canvas():
    return Image.new("RGB", (W, H), BG)


def wrap(draw, text, fnt, width):
    words, lines, cur = text.split(), [], ""
    for wd in words:
        t = (cur + " " + wd).strip()
        if draw.textlength(t, font=fnt) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    return lines


def text_block(draw, xy, text, fnt, fill, width, spacing=8):
    x, y = xy
    for line in wrap(draw, text, fnt, width):
        draw.text((x, y), line, font=fnt, fill=fill)
        y += fnt.size + spacing
    return y


def chip(draw, xy, text, fill, fnt=None, fg=(255, 255, 255)):
    fnt = fnt or F["sb"]
    x, y = xy
    w = draw.textlength(text, font=fnt)
    draw.rounded_rectangle((x, y, x + w + 28, y + fnt.size + 18), radius=12, fill=fill)
    draw.text((x + 14, y + 7), text, font=fnt, fill=fg)
    return x + w + 28


def arena_img(run, fi, idx):
    """Recorded frame (upscaled) with trajectory, lidar sectors, goal and robot state drawn on it."""
    img = cv2.resize(cv2.imread(fi), (ARENA, ARENA), interpolation=cv2.INTER_CUBIC)
    s, row = run["steps"], run["steps"].iloc[idx]
    tr = s.iloc[:idx + 1]
    pts = np.array([w2p(x, y) for x, y in zip(tr.gt_x, tr.gt_y)], np.int32)
    if len(pts) > 1:
        cv2.polylines(img, [pts], False, (200, 110, 40), 4, cv2.LINE_AA)
    cx, cy = w2p(row.gt_x, row.gt_y)
    for i in range(16):
        a = row.gt_th + i * 2 * np.pi / 16
        rr = row[f"lidar_{i:02d}"]
        ex, ey = w2p(row.gt_x + rr * np.cos(a), row.gt_y + rr * np.sin(a))
        cv2.line(img, (cx, cy), (ex, ey), (60, 60, 230) if rr < 0.45 else (70, 185, 70), 2, cv2.LINE_AA)
    gx, gy = w2p(row.goal_x, row.goal_y)
    cv2.circle(img, (gx, gy), int(0.2 * PX_PER_M * SCALE), (40, 170, 40), 4, cv2.LINE_AA)
    if row.shield_active:
        cv2.circle(img, (cx, cy), 44, (61, 76, 232), 5, cv2.LINE_AA)
    return img


def risk_plot(draw, run, idx, box):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=14, fill=PANEL)
    px0, px1, py0, py1 = x0 + 70, x1 - 24, y1 - 48, y0 + 52
    s = run["steps"]
    WIN = 120                                   # 12 s of history
    lo = max(0, idx - WIN)
    n = WIN
    learned = run["kind"] != "distance"
    ymax = 1.0 if learned else 1.5
    draw.text((x0 + 20, y0 + 12), "Predicted collision risk p (next 1 s)" if learned else "Front lidar range (m)",
              font=F["sb"], fill=INK)
    X = lambda i: px0 + (px1 - px0) * (i - lo) / n
    Y = lambda v: py0 - (py0 - py1) * min(max(v, 0), ymax) / ymax
    act = s.shield_active.to_numpy()
    for i in lo + np.flatnonzero(act[lo:idx + 1]):
        draw.rectangle((X(i), py1, X(i + 1), py0), fill=(90, 40, 45))
    draw.line((px0, py0, px1, py0), fill=MUTED, width=1)
    draw.line((px0, py1, px0, py0), fill=MUTED, width=1)
    for v in ((0, 0.5, 1) if learned else (0, 0.5, 1.0, 1.5)):
        draw.text((px0 - 52, Y(v) - 12), f"{v:g}", font=F["xs"], fill=MUTED)
    thr = run["tau"] if learned else run["d"]
    draw.line((px0, Y(thr), px1, Y(thr)), fill=RED, width=2)
    draw.text((px0 + 10, Y(thr) - 30), f"{'τ' if learned else 'd'} = {thr:g}", font=F["xs"], fill=RED)
    vals = (s.risk if learned else s.front).to_numpy()[lo:idx + 1]
    pts = [(X(lo + i), Y(v)) for i, v in enumerate(vals) if np.isfinite(v)]
    if len(pts) > 1:
        draw.line(pts, fill=(110, 180, 255) if learned else (120, 220, 140), width=3)
    draw.text((px0, py0 + 10), "last 12 s  →  now      (red shading = shield override)", font=F["xs"], fill=MUTED)


def panel(draw, run, idx, speed_label, total):
    s, row, e = run["steps"], run["steps"].iloc[idx], run["ep"]
    learned = run["kind"] != "distance"
    x = PX
    chip(draw, (x, 44), f"RUN {run['n']} / {total}", (52, 72, 110))
    sw_ = draw.textlength(speed_label, font=F["sb"]) + 28
    chip(draw, (x + PW - sw_, 44), speed_label, (70, 70, 80) if speed_label.startswith("3x") else (150, 90, 20))
    draw.text((x, 100), run["title"], font=F["h2"], fill=INK)
    draw.text((x, 152), run["where"], font=F["s"], fill=MUTED)
    # telemetry
    y = 210
    draw.rounded_rectangle((x, y, x + PW, y + 160), radius=14, fill=PANEL)
    cells = [("Time", f"{row.t:5.1f} s"), ("Command", f"v {row.v_cmd:.2f} m/s   ω {row.w_cmd:+.2f} rad/s"),
             ("Nearest obstacle", f"{row.min_range:.2f} m"), ("Goal distance", f"{row.goal_dist:.2f} m")]
    for k, (lab, val) in enumerate(cells):
        cx, cy = x + 24 + (k % 2) * 330, y + 18 + (k // 2) * 72
        draw.text((cx, cy), lab, font=F["xs"], fill=MUTED)
        draw.text((cx, cy + 24), val, font=F["b"], fill=INK)
    # risk meter
    y = 392
    draw.rounded_rectangle((x, y, x + PW, y + 128), radius=14, fill=PANEL)
    if learned:
        p = row.risk if np.isfinite(row.risk) else 0.0
        val, frac, thr, over = f"p = {p:.2f}", p, run["tau"], p > run["tau"]
        lab = "predicted probability of a collision within 1 s"
    else:
        val, frac, thr, over = f"{row.front:.2f} m", 1 - min(row.front, 1.5) / 1.5, 1 - run["d"] / 1.5, row.front < run["d"]
        lab = "closest return in the front sectors"
    draw.text((x + 24, y + 12), val, font=F["big"], fill=RED if over else INK)
    draw.text((x + 330, y + 22), lab, font=F["xs"], fill=MUTED)
    bx0, bx1, by = x + 330, x + PW - 30, y + 70
    draw.rounded_rectangle((bx0, by, bx1, by + 28), radius=10, fill=(55, 62, 75))
    draw.rounded_rectangle((bx0, by, bx0 + (bx1 - bx0) * min(max(frac, 0.02), 1), by + 28), radius=10,
                           fill=RED if over else BLUE)
    tx = bx0 + (bx1 - bx0) * thr
    draw.line((tx, by - 8, tx, by + 36), fill=INK, width=3)
    # shield state
    y = 540
    if run["kind"] == "monitor":
        st, col = ("WARNING - monitor only, no override", AMBER) if row.risk > run["tau"] else ("NO SHIELD - predictor monitors", (80, 88, 100))
    elif row.shield_active:
        st, col = "SHIELD OVERRIDE: stop + rotate away", RED
    else:
        st, col = "SHIELD ARMED - policy in control", (60, 120, 80)
    draw.rounded_rectangle((x, y, x + PW, y + 70), radius=14, fill=col)
    draw.text((x + 24, y + 14), st, font=F["h3"], fill=(255, 255, 255))
    risk_plot(draw, run, idx, (x, 632, x + PW, 950))
    draw.text((x, 972), f"Interventions so far: {int(s.shield_onset.iloc[:idx + 1].sum())}", font=F["s"], fill=MUTED)
    draw.text((x + 380, 972), "blue line = path   ·   green = goal ring", font=F["xs"], fill=MUTED)


def outcome_banner(img_pil, e, t):
    d = ImageDraw.Draw(img_pil, "RGBA")
    col = {"collision": RED, "goal": GREEN, "timeout": (140, 140, 140)}[e.outcome]
    txt = {"collision": f"COLLISION at {t:.1f} s", "goal": f"GOAL REACHED at {t:.1f} s", "timeout": "TIMEOUT"}[e.outcome]
    d.rectangle((AX, AY + ARENA // 2 - 70, AX + ARENA, AY + ARENA // 2 + 70), fill=col + (215,))
    w = d.textlength(txt, font=F["h1"])
    d.text((AX + (ARENA - w) / 2, AY + ARENA // 2 - 38), txt, font=F["h1"], fill=(255, 255, 255))


# ---- cards ---------------------------------------------------------------------------------------------------
def title_card(lines_big, lines_small, accent=None):
    im = canvas()
    d = ImageDraw.Draw(im)
    y = 330 - 40 * len(lines_small)
    if accent:
        chip(d, (160, y - 90), accent, (52, 72, 110))
    for t in lines_big:
        d.text((160, y), t, font=F["h0"], fill=INK)
        y += 96
    y += 20
    for t in lines_small:
        y = text_block(d, (160, y), t, F["b"], MUTED, 1600) + 10
    return to_bgr(im)


def run_card(run, total):
    im = canvas()
    d = ImageDraw.Draw(im)
    chip(d, (160, 210), f"RUN {run['n']} OF {total}", (52, 72, 110), F["h3"])
    d.text((160, 290), run["title"], font=F["h0"], fill=INK)
    d.text((160, 395), run["where"], font=F["h3"], fill=MUTED)
    y = 490
    for t in run["card"]:
        d.ellipse((165, y + 14, 179, y + 28), fill=BLUE)
        y = text_block(d, (205, y), t, F["b"], INK, 1500) + 14
    y += 20
    d.rounded_rectangle((160, y, 1760, y + 100), radius=16, fill=(60, 48, 25))
    d.text((190, y + 14), "WHAT TO WATCH", font=F["sb"], fill=AMBER)
    d.text((190, y + 50), run["watch"], font=F["b"], fill=INK)
    return to_bgr(im)


def legend_card(example):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.text((80, 50), "How to read the screen", font=F["h1"], fill=INK)
    ex = to_pil(example).resize((1152, 648))
    im.paste(ex, (80, 220))
    items = [((200, 110, 40)[::-1], "Path driven by the robot"), ((70, 185, 70)[::-1], "16 lidar sectors the robot sees (red: < 0.45 m)"),
             ((40, 170, 40)[::-1], "Goal (green ring)"), (ORANGE, "Moving cylinders"), ((90, 130, 200), "Static cylinders, boxes, walls"),
             (RED, "Red ring / red banner: shield override"), (BLUE, "Risk p from the learned predictor"),
             (AMBER, "Warning when p > τ (monitor runs)")]
    y = 225
    for col, t in items:
        d.rounded_rectangle((1280, y + 4, 1310, y + 30), radius=6, fill=tuple(int(c) for c in col))
        text_block(d, (1330, y), t, F["s"], INK, 520)
        y += 62
    y += 10
    text_block(d, (1280, y), "Playback 3x real time; slow motion (1x) around warnings, interventions and impacts.",
               F["s"], MUTED, 560)
    return to_bgr(im)


def results_card():
    met = json.load(open(os.path.join(ROOT, "results", "p2", "offline", "reactive", "metrics.json")))
    lead = json.load(open(os.path.join(ROOT, "results", "p2", "offline", "reactive", "lead_time.json")))["detectors"]
    off = json.load(open(os.path.join(ROOT, "results", "p2", "corridor", "offline.json")))["operating_points"]
    cl = json.load(open(os.path.join(ROOT, "results", "p2", "corridor", "closed.json")))["configs"]
    sw = json.load(open(os.path.join(ROOT, "results", "phase2", "sweep_clean.json")))
    c, tr = sw["configs"], sw["transitions"]
    best_d = min((k for k in c if k.startswith("dist_")), key=lambda k: c[k]["collision_rate"])
    im = canvas()
    d = ImageDraw.Draw(im)
    d.text((120, 60), "Results", font=F["h1"], fill=INK)
    cards = [
        ("Q1 · Prediction works", [f"1D-CNN: AP {met['detectors']['cnn']['10']['ap']:.2f} at a 1 s horizon on unseen maps",
                                   f"Median warning {lead['cnn_k10']['median_lead_s']:.1f} s before impact (5 % false alarms)",
                                   "History matters most at short horizons (T = 1 ablation)"], BLUE),
        ("Corridor case (TA)", [f"Offline: learned warns {off['cnn@far0.05']['warned']}/8, all ≥ 1 s ahead; distance "
                                f"{off['dist@far0.05']['warned']}/8, median {off['dist@far0.05']['median_lead_s']:.2f} s",
                                f"Replay: learned τ = 0.5 avoids {cl['cnn_0.5']['phase1_collisions_avoided']}/8, "
                                f"distance d = 0.30 avoids {cl['dist_0.30']['phase1_collisions_avoided']}/8",
                                "Stopping leaves the robot in the cylinder's path"], AMBER),
        ("Q2 · Closed loop, test maps", [f"No shield: {100 * c['none']['collision_rate']:.1f} % collisions",
                                         f"Distance d = {best_d.split('_')[1]}: {100 * c[best_d]['collision_rate']:.1f} % ({tr[best_d]['new_collisions']} new collisions)",
                                         f"Learned τ = 0.5: {100 * c['cnn_0.5']['collision_rate']:.1f} % ({tr['cnn_0.5']['new_collisions']} new collisions)"], RED),
    ]
    for k, (head, lines, col) in enumerate(cards):
        x0 = 120 + k * 570
        d.rounded_rectangle((x0, 200, x0 + 530, 700), radius=20, fill=PANEL)
        d.rounded_rectangle((x0 + 30, 232, x0 + 60, 262), radius=6, fill=col)
        d.text((x0 + 76, 222), head, font=F["h3"], fill=INK)
        y = 310
        for t in lines:
            y = text_block(d, (x0 + 30, y), t, F["b"], INK, 470) + 28
    d.rounded_rectangle((120, 750, 1800, 930), radius=20, fill=(52, 72, 110))
    d.text((160, 775), "Takeaway", font=F["sb"], fill=(190, 205, 230))
    text_block(d, (160, 815), "Collisions are predictable about 1 s ahead, but stop-and-rotate cannot use the warning against "
               "moving obstacles. Next: action-aware recovery trained on action-diverse data.", F["b"], INK, 1600)
    return to_bgr(im)


# ---- assembly --------------------------------------------------------------------------------------------------
class Writer:
    def __init__(self, out):
        self.tmp = out
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                                   "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
        self.n = 0

    def put(self, frame, reps=1):
        b = frame.tobytes()
        for _ in range(reps):
            self.p.stdin.write(b)
            self.n += 1

    def hold(self, frame, seconds):
        self.put(frame, int(seconds * FPS))

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def read_secs(*texts, lo=4.0, hi=20.0):
    """On-screen time for a text slide: 2 s plus ~5 words per second (skim-reading pace), clipped to [lo, hi]."""
    words = sum(len(t.split()) for t in texts)
    return float(np.clip(2.0 + words / 5.0, lo, hi))


def fade(wr, a, b, n=10):
    for k in range(1, n + 1):
        wr.put(cv2.addWeighted(a, 1 - k / n, b, k / n, 0))


def run_frames(run, total):
    """Yields (frame, reps) for one run."""
    s, e = run["steps"], run["ep"]
    for fi, idx in run["frames"]:
        t = float(s.t.iloc[idx])
        slow = any(a <= t <= b for a, b in run["slow"])
        im = canvas()
        im.paste(to_pil(arena_img(run, fi, idx)), (AX, AY))
        d = ImageDraw.Draw(im)
        panel(d, run, idx, "1x  SLOW MOTION" if slow else "3x  speed", total)
        yield to_bgr(im), (BASE_SPEED if slow else 1)
    # final frame with the outcome banner
    fi, idx = run["frames"][-1]
    im = canvas()
    im.paste(to_pil(arena_img(run, fi, idx)), (AX, AY))
    panel(ImageDraw.Draw(im), run, idx, "1x  SLOW MOTION", total)
    outcome_banner(im, e, float(e.sim_time_s))
    yield to_bgr(im), int(2.5 * FPS)


def side_by_side(runs, t0, t1):
    labels = ["No shield", "Learned shield, τ = 0.5", "Distance shield, d = 0.30"]
    size, gap = 580, 30
    xs = [(W - 3 * size - 2 * gap) // 2 + k * (size + gap) for k in range(3)]
    for t in np.arange(t0, t1, 0.1):
        im = canvas()
        d = ImageDraw.Draw(im, "RGBA")
        d.text((80, 40), "Same episode, three configurations (synchronised)", font=F["h2"], fill=INK)
        d.text((80, 100), "Phase 1 seed 0, episode 70  ·  all shields use the same recovery (stop + rotate away)  ·  1x speed",
               font=F["s"], fill=MUTED)
        for k, run in enumerate(runs):
            s = run["steps"]
            idx = int(min(np.searchsorted(s.t.to_numpy(), t), len(s) - 1))
            fi = min(run["frames"], key=lambda fr: abs(fr[1] - idx))[0]
            a = cv2.resize(arena_img(run, fi, idx), (size, size), interpolation=cv2.INTER_AREA)
            im.paste(to_pil(a), (xs[k], 200))
            d.text((xs[k], 155), labels[k], font=F["h3"], fill=INK)
            row = s.iloc[idx]
            if run["kind"] != "distance":
                status = f"p = {row.risk:.2f}" if np.isfinite(row.risk) else ""
            else:
                status = f"front range {row.front:.2f} m"
            if row.shield_active:
                status += "   ·   OVERRIDE"
            d.text((xs[k], 800), status, font=F["b"], fill=RED if row.shield_active else INK)
            ended = t >= float(s.t.iloc[-1]) and run["ep"].outcome == "collision"
            if ended:
                d.rectangle((xs[k], 200 + size // 2 - 50, xs[k] + size, 200 + size // 2 + 50), fill=RED + (215,))
                txt = f"COLLISION {float(s.t.iloc[-1]):.1f} s"
                d.text((xs[k] + (size - d.textlength(txt, font=F["h3"])) / 2, 200 + size // 2 - 22), txt, font=F["h3"], fill=(255, 255, 255))
        d.text((80, 980), f"t = {t:5.1f} s", font=F["h3"], fill=INK)
        yield to_bgr(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phase2", "phase2_presentation.mp4"))
    a = ap.parse_args()
    runs = [load_run(r) for r in RUNS]
    peak1 = float(runs[0]["steps"].risk.max())         # Run 1 (monitor) risk peak: why Part 1 uses tau = 0.3
    runs[1]["card"] = [t.format(peak1=peak1) for t in runs[1]["card"]]
    total = len(runs)
    wr = Writer(a.out)
    blank = to_bgr(canvas())
    intro = title_card(["Anticipating Failure", "A Learned Collision-Prediction Shield"],
                       ["TurtleBot3 Burger in Webots R2025a  ·  MSML642 Robotics, Phase 2",
                        "Shantanu Ramavat  ·  Nishanth Reddy Adidela"])
    fade(wr, blank, intro, 15)
    wr.hold(intro, 4)
    agenda_txt = ["Every 100 ms a navigation policy proposes a command. A learned predictor estimates the probability of a "
                  "collision within the next second from the last 10 lidar scans and commands. If the risk is above a "
                  "threshold τ, a shield overrides the policy: stop and rotate away.",
                  "Part 1 - a held-out test map: the same episode without and with the learned shield (Runs 1-2).",
                  "Part 2 - the TA's corridor case: a Phase 1 collision replayed with no shield, the learned shield and a "
                  "distance shield (Runs 3-5), then side by side.",
                  "All shields share the same recovery and release logic; only the trigger differs."]
    agenda = title_card(["What this video shows"], agenda_txt)
    fade(wr, intro, agenda, 12)
    wr.hold(agenda, read_secs(*agenda_txt))
    # legend on an example frame (Run 2 during its first override)
    r2 = runs[1]
    k = next(i for i, (_, idx) in enumerate(r2["frames"]) if r2["steps"].shield_active.iloc[idx] == 1)
    ex_frame = next(f for j, (f, _) in enumerate(run_frames(dict(r2, frames=r2["frames"][k:k + 1]), total)) if j == 0)
    leg = legend_card(ex_frame)
    fade(wr, agenda, leg, 12)
    wr.hold(leg, 12)
    prev = leg
    for i, run in enumerate(runs):
        part_txt = None
        if i == 0:
            part_big, part_txt, tag = ["Part 1", "Held-out test map"], ["Map 56 was never used for training or model selection."], "PART 1 OF 2"
        elif i == 2:
            part_big, tag = ["Part 2", "TA case study: the corridor crossing"], "PART 2 OF 2"
            part_txt = ["In Phase 1, 8 of the 10 collisions of the reactive policy were with the moving cylinder "
                        "that crosses the north corridor. We replay one of them exactly (same start, goal and "
                        "cylinder timing) with three configurations."]
        if part_txt is not None:
            part = title_card(part_big, part_txt, tag)
            fade(wr, prev, part, 12)
            wr.hold(part, read_secs(*part_big, *part_txt))
            prev = part
        card = run_card(run, total)
        fade(wr, prev, card, 12)
        wr.hold(card, read_secs(run["title"], *run["card"], run["watch"]))
        first = True
        for frame, reps in run_frames(run, total):
            if first:
                fade(wr, card, frame, 12)
                first = False
            wr.put(frame, reps)
            prev = frame
    sbs = title_card(["Side by side"], ["The three Part 2 runs, synchronised, around the moment the cylinder crosses the corridor."])
    fade(wr, prev, sbs, 12)
    wr.hold(sbs, 5)
    first = True
    for frame in side_by_side(runs[2:], 30.0, 39.0):
        if first:
            fade(wr, sbs, frame, 12)
            first = False
        wr.put(frame, BASE_SPEED)
        prev = frame
    wr.hold(prev, 2)
    res = results_card()
    fade(wr, prev, res, 15)
    wr.hold(res, 20)
    end = title_card(["Thank you"], ["Report: Phase2_Report.pdf  ·  Code: Phase2_Code.zip"])
    fade(wr, res, end, 15)
    wr.hold(end, 4)
    wr.close()
    print(f"wrote {wr.n} frames ({wr.n / FPS:.1f} s) to {a.out}")


if __name__ == "__main__":
    main()
