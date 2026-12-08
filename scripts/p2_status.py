"""One-glance status of the Phase 2 pipeline: what is done, what is missing, what to run next.

  python scripts/p2_status.py
Read-only: only looks at files under results/ and Phase 2/.
"""
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from navshield import load_config  # noqa: E402

TAG = "reactive"          # Stage-1 base policy used for data / predictors / sweep
SWEEP = "clean"
SEEDS = [101, 102, 103]   # scripts/run_eval.py EVAL_SEEDS
EPISODES = 100


def n_rows(f):
    return sum(1 for _ in open(f, encoding="utf-8")) - 1 if os.path.isfile(f) else 0


def main():
    cfg = load_config()
    print("=" * 70)
    # ---- 1. dataset --------------------------------------------------------------------
    droot = os.path.join(ROOT, "results", "p2", "data", TAG)
    want = {"train": 1600, "val": 200, "test": 400}
    have = {s: sum(n_rows(os.path.join(d, "episodes.csv")) for d in glob.glob(os.path.join(droot, f"{s}_*")))
            for s in want}
    ok_data = all(have[s] >= want[s] for s in want)
    print(f"[{'x' if ok_data else ' '}] 1 dataset ({TAG}): " + ", ".join(f"{s} {have[s]}/{want[s]}" for s in want))

    # ---- 2. predictors -----------------------------------------------------------------
    proot = os.path.join(ROOT, "results", "p2", "predictor", TAG)
    names = [f"{a}_k{k}_s{s}" for a in ("cnn", "lstm", "mlp") for k in cfg["horizons_k"] for s in cfg["predictor"]["seeds"]]
    missing = [n for n in names if not (os.path.isfile(os.path.join(proot, n + ".pt"))
                                        and os.path.isfile(os.path.join(proot, "scores", f"test__{n}.npy")))]
    print(f"[{'x' if not missing else ' '}] 2 predictors: {len(names) - len(missing)}/{len(names)} trained"
          + (f"; missing: {', '.join(missing)}" if missing else ""))

    # ---- 3. offline evaluation ------------------------------------------------------------
    off = os.path.join(ROOT, "results", "p2", "offline", TAG)
    ok_off = os.path.isfile(os.path.join(off, "metrics.json")) and os.path.isfile(os.path.join(off, "lead_time.json"))
    print(f"[{'x' if ok_off else ' '}] 3 offline eval (Q1, T=1 ablation, lead time): {os.path.relpath(off, ROOT)}")

    # ---- 4. shield sweep ----------------------------------------------------------------------
    sc = cfg["shield"]
    configs = ["none"] + [f"dist_{d:.2f}" for d in sc["distance_d"]] + [f"cnn_{t:.1f}" for t in sc["taus"]] \
        + [f"mlp_{t:.1f}" for t in sc["taus"]]
    sroot = os.path.join(ROOT, "results", "p2", "sweep", SWEEP)
    done, partial, todo = [], [], []
    for c in configs:
        for s in SEEDS:
            n = n_rows(os.path.join(sroot, c, f"s{s}", "episodes.csv"))
            (done if n >= EPISODES else partial if n > 0 else todo).append(f"{c}/s{s}")
    fam_done = {f: sum(1 for j in done if j.startswith(f)) for f in ("none", "dist", "cnn", "mlp")}
    print(f"[{'x' if not partial and not todo else ' '}] 4 sweep '{SWEEP}': {len(done)}/{len(done) + len(partial) + len(todo)}"
          f" jobs complete (none {fam_done['none']}/3, dist {fam_done['dist']}/{3 * len(sc['distance_d'])}, "
          f"cnn {fam_done['cnn']}/{3 * len(sc['taus'])}, mlp {fam_done['mlp']}/{3 * len(sc['taus'])})"
          + (f"; partial (rerun): {', '.join(partial)}" if partial else ""))
    ok_an = os.path.isfile(os.path.join(ROOT, "results", "phase2", f"sweep_{SWEEP}.json"))
    print(f"[{'x' if ok_an else ' '}] 4b analysis: results/phase2/sweep_{SWEEP}.json + fig_q2_{SWEEP}.png")

    # ---- 5-6. deliverables ----------------------------------------------------------------------
    vid = os.path.join(ROOT, "results", "phase2", "phase2_demo.mp4")
    print(f"[{'x' if os.path.isfile(vid) else ' '}] 5 demo video: results/phase2/phase2_demo.mp4")
    p2 = os.path.join(ROOT, "Phase 2")
    for f in ("Phase2_Report.docx", "Phase2_Report.pdf", "Phase2_Demo_Video.mp4", "Phase2_Code.zip"):
        print(f"[{'x' if os.path.isfile(os.path.join(p2, f)) else ' '}] 6 Phase 2/{f}")

    # ---- running jobs (Windows) ---------------------------------------------------------------
    try:
        import subprocess
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "@(Get-CimInstance Win32_Process | Where-Object { $_.Name -ne 'powershell.exe' -and $_.CommandLine -match "
                              "'arena_p2\\.wbt|train_predictor|run_eval\\.py|collect_data|pretrain_dqn_2d|train_dqn\\.py' }).Count"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        print(f"running project processes: {out or '?'}")
    except Exception:
        pass
    print("=" * 70)
    print("Next: the first unchecked item; commands in CLAUDE.md 'RESUME HERE'.")


if __name__ == "__main__":
    main()
