"""Report figures that are not produced by an analysis script.

  python scripts/plot_report_figs.py
  -> results/phase2/fig_architecture.png     two-stage architecture (Stage 1 policy + learned shield)
  -> results/phase2/fig_corridor_stills.png  three stills of the corridor episode from the demo video
"""
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "phase2")
INK, GREY = "#33475b", "#7a7a7a"


def box(ax, x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=INK, lw=1.2))
    ax.text(x + w / 2, y + h - 0.15, title, ha="center", va="top", fontsize=9.5, weight="bold", color="#1f2d3d")
    ax.text(x + w / 2, y + h - 0.47, body, ha="center", va="top", fontsize=7.8, color="#2b2b2b", linespacing=1.35)


def arrow(ax, p, q, color=INK, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, lw=1.3, color=color, ls=ls))


def architecture():
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.set(xlim=(0, 10), ylim=(0, 4.8))
    ax.axis("off")
    w, h, y = 1.9, 1.45, 3.15
    xs = [0.1, 2.75, 5.4, 8.05]
    box(ax, xs[0], y, w, h, "Webots R2025a",
        "TurtleBot3 Burger\nLDS-01 lidar, encoders,\ngyro; 10 Hz control;\nmoving obstacles", "#e8eef6")
    box(ax, xs[1], y, w, h, "Stage 1: policy",
        "19-D observation\n(16 lidar sectors, goal\ndistance, heading error,\nprevious action)", "#eaf4ea")
    box(ax, xs[2], y, w, h, "Stage 2: predictor",
        "window T = 10 x 18\n(lidar, v, w; newest row\n= proposed command)\n1D-CNN -> p(collision)", "#fdf0e2")
    box(ax, xs[3], y, w, h, "Shield",
        "if p > tau: recovery\n(stop, rotate away;\nhold >= 3 steps, release\nafter 2 clear steps)", "#fbe5e5")
    ym = y + h / 2
    for x0, lab in ((xs[0] + w, "scan,\nodometry"), (xs[1] + w, "proposed\n(v, w)"), (xs[2] + w, "risk p")):
        arrow(ax, (x0, ym), (x0 + 0.75, ym))
        ax.text(x0 + 0.375, ym + 0.12, lab, ha="center", va="bottom", fontsize=7.5, color=INK, linespacing=1.1)
    # executed command back to the robot, routed below the boxes
    yb = 2.6
    xr, xl = xs[3] + w / 2, xs[0] + w / 2
    ax.plot([xr, xr, xl], [y, yb, yb], color=INK, lw=1.3)
    arrow(ax, (xl, yb), (xl, y))
    ax.text(3.55, yb - 0.08, "executed command: the proposal, or the recovery while the shield is active",
            ha="center", va="top", fontsize=7.8, color=INK)
    # offline path
    box(ax, xs[1], 0.15, w, 1.3, "Logged rollouts", "2,200 episodes, 71 maps\nsplit by map:\ntrain / val / test", "#f4f4f4")
    box(ax, xs[2], 0.15, w, 1.3, "Offline training", "labels: contact within\nk = 2, 5, 10, 20 steps;\nweighted loss", "#f4f4f4")
    arrow(ax, (xs[1] + w, 0.8), (xs[2], 0.8), color=GREY, ls="--")
    xm = xs[2] + w / 2
    arrow(ax, (xm, 1.45), (xm, y), color=GREY, ls="--")
    ax.text(xm + 0.08, 2.0, "trained model", ha="left", va="center", fontsize=7.5, color=GREY)
    ax.text(0.1, 0.8, "offline\n(Stage 2 training)", fontsize=8, color=GREY, style="italic", va="center")
    ax.text(0.1, 4.7, "runtime loop, every 100 ms", fontsize=8, color=INK, style="italic")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_architecture.png"), dpi=200)
    plt.close(fig)


def corridor_stills():
    """Frames of the demo video: no shield (warning), learned shield (hit while stopped), distance shield."""
    cap = cv2.VideoCapture(os.path.join(ROOT, "results", "phase2", "phase2_demo.mp4"))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    picks = [(1255, "(a) no shield: CNN warns (p = 0.99)\n2.1 s before the cylinder hits"),
             (1660, "(b) learned shield: robot stopped by the\nshield, cylinder runs into it"),
             (2200, "(c) distance shield (d = 0.30 m):\nreaches the goal in this episode")]
    fig, axs = plt.subplots(1, 3, figsize=(10, 4.0))
    for ax, (i, t) in zip(axs, picks):
        img = frames[min(i, len(frames) - 1)][90:90 + 720]          # drop the text bar and the risk strip
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_corridor_stills.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    corridor_stills()
    print("wrote fig_architecture.png, fig_corridor_stills.png")
