"""CSV logging of every control step and every episode.

steps.csv is the raw material for the Stage-2 predictor: each row holds the 16 lidar
sectors and the commanded velocities, so a 10 x 18 window is just 10 consecutive rows."""
import csv
import os

STEP_FIELDS = (
    ["episode", "step", "t", "sim_t"]
    + [f"lidar_{i:02d}" for i in range(16)]
    + ["goal_dist", "goal_angle", "prev_action", "action", "v_cmd", "w_cmd",
       "reward", "min_range", "clearance",
       "odom_x", "odom_y", "odom_th", "gt_x", "gt_y", "gt_th", "goal_x", "goal_y",
       "collision", "done"]
)

EPISODE_FIELDS = [
    "episode", "policy", "seed", "steps", "outcome", "return", "sim_time_s",
    "path_length_m", "start_goal_dist_m", "min_clearance_m", "final_goal_dist_m",
    "odom_drift_m",
]


# Phase 2: v_prop / w_prop = the policy's proposal, v_cmd / w_cmd = what was executed
# (differs under a shield override or an injected recovery manoeuvre).
P2_STEP_FIELDS = (
    ["episode", "step", "t", "sim_t", "map_id", "eps"]
    + [f"lidar_{i:02d}" for i in range(16)]
    + ["goal_dist", "goal_angle", "prev_action", "action", "noisy", "injected", "v_prop", "w_prop",
       "v_cmd", "w_cmd", "shield_active", "shield_onset", "risk", "reward", "min_range", "clearance",
       "odom_x", "odom_y", "odom_th", "gt_x", "gt_y", "gt_th", "goal_x", "goal_y", "collision", "done"]
)

P2_EPISODE_FIELDS = [
    "episode", "policy", "seed", "map_id", "eps", "shield", "shield_param", "steps", "outcome", "return",
    "sim_time_s", "path_length_m", "start_goal_dist_m", "min_clearance_m", "final_goal_dist_m",
    "interventions", "fp_interventions", "shield_steps", "warned", "lead_time_s",
]


class RunLogger:
    """step_fields=None skips steps.csv (used by the large threshold sweeps)."""

    def __init__(self, out_dir, step_fields=STEP_FIELDS, episode_fields=EPISODE_FIELDS):
        os.makedirs(out_dir, exist_ok=True)
        self._sf = self.steps = None
        if step_fields:
            self._sf = open(os.path.join(out_dir, "steps.csv"), "w", newline="", encoding="utf-8")
            self.steps = csv.DictWriter(self._sf, fieldnames=step_fields)
            self.steps.writeheader()
        self._ef = open(os.path.join(out_dir, "episodes.csv"), "w", newline="", encoding="utf-8")
        self.episodes = csv.DictWriter(self._ef, fieldnames=episode_fields)
        self.episodes.writeheader()

    def step(self, row):
        if self.steps:
            self.steps.writerow(row)

    def episode(self, row):
        self.episodes.writerow(row)
        if self._sf:
            self._sf.flush()
        self._ef.flush()

    def close(self):
        if self._sf:
            self._sf.close()
        self._ef.close()
