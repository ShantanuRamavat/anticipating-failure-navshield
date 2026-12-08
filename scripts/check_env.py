"""Print the versions of every tool in the proposal's toolchain and run a tiny PyTorch op.
Writes results/env_check.json for the report."""
import importlib
import json
import os
import platform
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.run_webots import find_webots  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

out = {"python": sys.version.split()[0], "platform": platform.platform()}
for mod in ["numpy", "scipy", "sklearn", "pandas", "torch", "matplotlib", "tensorboard", "gymnasium",
            "stable_baselines3", "cv2"]:
    try:
        out[mod] = importlib.import_module(mod).__version__
    except Exception as e:  # noqa: BLE001
        out[mod] = f"MISSING ({type(e).__name__})"

exe = find_webots()
out["webots_exe"] = exe
if exe:
    home = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(exe))))
    vf = os.path.join(home, "resources", "version.txt")
    out["webots_version"] = open(vf).read().strip() if os.path.isfile(vf) else "?"

import torch  # noqa: E402

x = torch.randn(256, 19)
net = torch.nn.Sequential(torch.nn.Linear(19, 64), torch.nn.ReLU(), torch.nn.Linear(64, 5))
out["torch_forward_ok"] = list(net(x).shape) == [256, 5]
out["cuda_available"] = torch.cuda.is_available()
if out["cuda_available"]:
    out["cuda_device"] = torch.cuda.get_device_name(0)

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
with open(os.path.join(ROOT, "results", "env_check.json"), "w") as f:
    json.dump(out, f, indent=2)
for k, v in out.items():
    print(f"{k:20s} {v}")
