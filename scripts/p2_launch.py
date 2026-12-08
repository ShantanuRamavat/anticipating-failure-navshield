"""Launch headless Webots jobs on worlds/arena_p2.wbt, several in parallel.

Single job:
  python scripts/p2_launch.py --out results/p2/smoke MODE=episodes POLICY=reactive EPISODES=3 SPLIT=test
(every KEY=VALUE becomes the environment variable NAVSHIELD_KEY for the controller).
Other scripts import run_jobs() to fan a list of jobs out over the CPU cores.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from run_webots import find_webots  # noqa: E402

WORLD = os.path.join(ROOT, "worlds", "arena_p2.wbt")


def run_job(job, quiet=True):
    """job = dict(out=<dir>, env={KEY: value}, record=False). Blocks until Webots exits."""
    exe = find_webots()
    out = os.path.abspath(job["out"])
    os.makedirs(out, exist_ok=True)
    env = dict(os.environ, NAVSHIELD_OUT=out, PYTHONUNBUFFERED="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("NAVSHIELD_RECORD_DIR", None)
    for k, v in job["env"].items():
        env["NAVSHIELD_" + k] = str(v)
    args = [exe, "--batch", "--stdout", "--stderr", "--minimize", "--mode=fast"]
    if job.get("record"):
        env["NAVSHIELD_RECORD_DIR"] = os.path.join(out, "frames")
    else:
        args.append("--no-rendering")
    args.append(WORLD)
    t = time.time()
    with open(os.path.join(out, "webots_console.log"), "w", encoding="utf-8") as logf:
        p = subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            logf.write(line)
            if not quiet:
                sys.stdout.write(line)
        p.wait()
    return out, p.returncode, time.time() - t


def run_jobs(jobs, max_parallel=10, quiet=True):
    t0 = time.time()
    results = []
    with ThreadPoolExecutor(max_parallel) as ex:
        for out, rc, dt in ex.map(lambda j: run_job(j, quiet), jobs):
            results.append((out, rc))
            print(f"  done {os.path.relpath(out, ROOT)} rc={rc} {dt:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("kv", nargs="+")
    a = ap.parse_args()
    env = dict(kv.split("=", 1) for kv in a.kv)
    print(run_job({"out": a.out, "env": env, "record": a.record}, quiet=False))
