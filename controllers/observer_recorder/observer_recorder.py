"""Overhead camera used only to record evidence videos.

If NAVSHIELD_RECORD_DIR is unset the controller exits at once and costs nothing.
Otherwise it saves one JPEG per 100 ms of simulated time, named by sim time in ms,
which scripts/make_video.py joins with the step log to add an overlay."""
import os

from controller import Robot

out = os.environ.get("NAVSHIELD_RECORD_DIR")
robot = Robot()
if out:
    os.makedirs(out, exist_ok=True)
    dt = int(robot.getBasicTimeStep())
    period = 100
    cam = robot.getDevice("overhead")
    cam.enable(period)
    while robot.step(period) != -1:
        cam.saveImage(os.path.join(out, f"{int(round(robot.getTime() * 1000)):08d}.jpg"), 85)
