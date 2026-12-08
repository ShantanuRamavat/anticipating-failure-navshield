"""Figure of the Phase 2 randomised maps: map 0 (Phase 1 arena) and examples from each split.

  python scripts/plot_maps_p2.py   -> results/phase2/fig_maps.png
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from navshield.maps import get_layout  # noqa: E402
from plot_arena import draw_arena  # noqa: E402

SHOW = [(0, "map 0 (Phase 1 arena)"), (1, "map 1 (train)"), (17, "map 17 (train)"),
        (41, "map 41 (validation)"), (51, "map 51 (test)"), (63, "map 63 (test)")]

if __name__ == "__main__":
    fig, axs = plt.subplots(1, len(SHOW), figsize=(2.6 * len(SHOW), 2.9))
    for ax, (m, title) in zip(axs, SHOW):
        draw_arena(ax, get_layout(m))
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "phase2")
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, "fig_maps.png"), dpi=170)
    print("wrote", os.path.join(out, "fig_maps.png"))
