"""Launch Webots headless on worlds/arena.wbt with a given controller mode.

Examples
  python scripts/run_webots.py sensor_check
  python scripts/run_webots.py episodes --policy reactive --episodes 100 --seed 0
  python scripts/run_webots.py episodes --policy reactive --episodes 3 --seed 7 --record
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_webots():
    cands = [os.environ.get("WEBOTS_HOME", ""), r"D:\DevTools\Webots",
             os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Webots"),
             r"C:\Program Files\Webots", "/usr/local/webots", "/Applications/Webots.app"]
    for c in cands:
        for exe in (os.path.join(c, "msys64", "mingw64", "bin", "webots.exe"), os.path.join(c, "webots")):
            if c and os.path.isfile(exe):
                return exe
    return shutil.which("webots")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sensor_check", "episodes"])
    ap.add_argument("--policy", default="reactive")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--record", action="store_true", help="render and save overhead frames for a video")
    a = ap.parse_args()

    exe = find_webots()
    if not exe:
        sys.exit("Webots not found: install R2025a or set WEBOTS_HOME")
    tag = "sensor_check" if a.mode == "sensor_check" else f"{a.policy}_s{a.seed}" + ("_video" if a.record else "")
    out = os.path.abspath(a.out or os.path.join(ROOT, "results", "webots", tag))
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, NAVSHIELD_MODE=a.mode, NAVSHIELD_POLICY=a.policy, NAVSHIELD_EPISODES=str(a.episodes),
               NAVSHIELD_SEED=str(a.seed), NAVSHIELD_OUT=out, PYTHONUNBUFFERED="1")
    env.pop("NAVSHIELD_RECORD_DIR", None)
    args = [exe, "--batch", "--stdout", "--stderr", "--minimize"]
    if a.record:
        env["NAVSHIELD_RECORD_DIR"] = os.path.join(out, "frames")
        args += ["--mode=fast"]  # rendering stays on so the overhead camera can capture frames
    else:
        args += ["--mode=fast", "--no-rendering"]
    args.append(os.path.join(ROOT, "worlds", "arena.wbt"))
    t = time.time()
    with open(os.path.join(out, "webots_console.log"), "w", encoding="utf-8") as logf:
        p = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            sys.stdout.write(line)
            logf.write(line)
        p.wait()
    print(f"webots exited with {p.returncode} after {time.time() - t:.1f} s wall; output in {out}")


if __name__ == "__main__":
    main()
