"""navshield: shared code for the learned collision-prediction shield project.

Everything that both the Webots controller and the offline scripts need lives here,
so the observation, reward and labelling definitions exist in exactly one place.
"""
import json
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    path = path or os.environ.get("NAVSHIELD_CONFIG") or os.path.join(PROJECT_ROOT, "configs", "default.json")
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["_path"] = path
    return cfg


def load_layout(path=None):
    path = path or os.path.join(PROJECT_ROOT, "worlds", "arena_layout.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
