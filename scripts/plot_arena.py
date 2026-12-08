"""Shared helper: draw the arena layout (walls, boxes, cylinders, dynamic sweeps) on a Matplotlib axis."""
import math

import matplotlib.patches as mp


def draw_arena(ax, lay, dyn_alpha=0.25):
    for i, b in enumerate(lay["boxes"]):
        c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
        x0 = b["x"] - (c * b["sx"] / 2 - s * b["sy"] / 2)
        y0 = b["y"] - (s * b["sx"] / 2 + c * b["sy"] / 2)
        color = "#7a7f88" if i < lay["n_walls"] else "#b78552"
        ax.add_patch(mp.Rectangle((x0, y0), b["sx"], b["sy"], angle=math.degrees(b["yaw"]), color=color, lw=0))
    for cy in lay["cylinders"]:
        ax.add_patch(mp.Circle((cy["x"], cy["y"]), cy["r"], color="#4d73b3", lw=0))
    for d in lay["dynamic"]:
        ax.plot([d["a"][0], d["b"][0]], [d["a"][1], d["b"][1]], color="#e5731a", lw=d["r"] * 2 * 72 / 1.0 * 0.0 + 1,
                ls="--", alpha=0.8)
        for p in (d["a"], d["b"]):
            ax.add_patch(mp.Circle(p, d["r"], color="#e5731a", alpha=dyn_alpha, lw=0))
    h = lay["half_size"]
    ax.set_xlim(-h - 0.15, h + 0.15)
    ax.set_ylim(-h - 0.15, h + 0.15)
    ax.set_aspect("equal")
    ax.set_xticks(range(-4, 5, 2))
    ax.set_yticks(range(-4, 5, 2))
