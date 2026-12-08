"""Generate worlds/arena.wbt and worlds/arena_layout.json from one layout definition.

Arena: 8 m x 8 m, perimeter walls, 3 interior wall segments, 6 boxes, 6 cylinders,
3 dynamic cylinders moved kinematically by the supervisor, one TurtleBot3 Burger with
an LDS-01 lidar, a goal marker, and an overhead camera robot used only for recording.
"""
import itertools
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from navshield import PROJECT_ROOT  # noqa: E402

HALF = 4.0
WALL_T = 0.10
H = 0.40  # obstacle height: well above the LDS-01 scan plane (~0.18 m)


def layout():
    walls = [
        dict(name="wall_n", x=0.0, y=HALF + WALL_T / 2, sx=2 * HALF + 2 * WALL_T, sy=WALL_T, yaw=0.0),
        dict(name="wall_s", x=0.0, y=-HALF - WALL_T / 2, sx=2 * HALF + 2 * WALL_T, sy=WALL_T, yaw=0.0),
        dict(name="wall_e", x=HALF + WALL_T / 2, y=0.0, sx=WALL_T, sy=2 * HALF, yaw=0.0),
        dict(name="wall_w", x=-HALF - WALL_T / 2, y=0.0, sx=WALL_T, sy=2 * HALF, yaw=0.0),
        dict(name="inner_1", x=-2.0, y=1.5, sx=2.0, sy=WALL_T, yaw=0.0),
        dict(name="inner_2", x=1.5, y=-1.0, sx=WALL_T, sy=2.4, yaw=0.0),
        dict(name="inner_3", x=2.5, y=2.2, sx=1.6, sy=WALL_T, yaw=0.0),
    ]
    boxes = [
        dict(name="box_1", x=-2.8, y=-2.6, sx=0.6, sy=0.6, yaw=0.3),
        dict(name="box_2", x=-0.6, y=-2.4, sx=0.5, sy=0.8, yaw=0.0),
        dict(name="box_3", x=0.2, y=0.6, sx=0.6, sy=0.6, yaw=0.6),
        dict(name="box_4", x=3.0, y=-2.8, sx=0.7, sy=0.5, yaw=0.0),
        dict(name="box_5", x=-3.0, y=3.0, sx=0.5, sy=0.5, yaw=0.0),
        dict(name="box_6", x=0.8, y=3.0, sx=0.8, sy=0.4, yaw=-0.4),
    ]
    cylinders = [
        dict(name="cyl_1", x=-1.0, y=-0.6, r=0.20),
        dict(name="cyl_2", x=-3.0, y=0.0, r=0.25),
        dict(name="cyl_3", x=2.8, y=0.6, r=0.20),
        dict(name="cyl_4", x=-1.4, y=3.0, r=0.15),
        dict(name="cyl_5", x=3.2, y=3.4, r=0.20),
        dict(name="cyl_6", x=-2.0, y=-1.4, r=0.18),
    ]
    dynamic = [
        dict(name="DYN_1", a=[-2.5, -3.4], b=[1.5, -3.4], r=0.15, speed=0.15, phase=0.0),
        dict(name="DYN_2", a=[-0.4, 1.7], b=[-0.4, 3.6], r=0.15, speed=0.12, phase=0.3),
        dict(name="DYN_3", a=[3.5, -1.8], b=[3.5, 1.4], r=0.15, speed=0.15, phase=0.6),
    ]
    return dict(half_size=HALF, height=H, boxes=walls + boxes, cylinders=cylinders, dynamic=dynamic,
                n_walls=len(walls))


def _solid_box(b, color, def_name=None):
    d = f"DEF {def_name} " if def_name else ""
    return f"""{d}Solid {{
  translation {b['x']:.3f} {b['y']:.3f} {H / 2:.3f}
  rotation 0 0 1 {b['yaw']:.4f}
  name "{b['name']}"
  children [
    Shape {{
      appearance PBRAppearance {{ baseColor {color} roughness 0.8 metalness 0 }}
      geometry DEF G_{b['name'].upper()} Box {{ size {b['sx']:.3f} {b['sy']:.3f} {H:.3f} }}
    }}
  ]
  boundingObject USE G_{b['name'].upper()}
}}
"""


def _solid_cyl(name, x, y, r, color, def_name=None):
    d = f"DEF {def_name} " if def_name else ""
    return f"""{d}Solid {{
  translation {x:.3f} {y:.3f} {H / 2:.3f}
  name "{name}"
  children [
    Shape {{
      appearance PBRAppearance {{ baseColor {color} roughness 0.6 metalness 0 }}
      geometry DEF G_{name.upper()} Cylinder {{ height {H:.3f} radius {r:.3f} }}
    }}
  ]
  boundingObject USE G_{name.upper()}
}}
"""


def world(lay, controller="phase1_controller", movable_defs=False):
    """movable_defs=True (Phase 2 world) gives every interior wall, box and cylinder a DEF name
    (OBS_<NAME>) so the supervisor can re-place them for each randomised map."""
    parts = ["""#VRML_SIM R2025a utf8

EXTERNPROTO "https://raw.githubusercontent.com/cyberbotics/webots/R2025a/projects/robots/robotis/turtlebot/protos/TurtleBot3Burger.proto"

WorldInfo {
  info [ "MSML642 - learned collision-prediction shield, Phase 1 arena (8 m x 8 m)" ]
  title "navshield arena"
  basicTimeStep 20
}
Viewpoint {
  orientation 0.38 0.38 -0.84 1.74
  position 0.4 9.5 9.0
}
Background { skyColor [ 0.85 0.88 0.92 ] }
DirectionalLight { direction -0.4 -0.6 -1 intensity 2.2 castShadows TRUE }
DirectionalLight { direction 0.5 0.3 -1 intensity 0.8 }
Solid {
  name "floor"
  children [
    Shape {
      appearance PBRAppearance { baseColor 0.82 0.80 0.76 roughness 1 metalness 0 }
      geometry DEF FLOOR_G Plane { size 8.4 8.4 }
    }
  ]
  boundingObject USE FLOOR_G
  locked TRUE
}
"""]
    for i, b in enumerate(lay["boxes"]):
        color = "0.55 0.57 0.62" if i < lay["n_walls"] else "0.72 0.52 0.32"
        movable = movable_defs and i >= 4
        parts.append(_solid_box(b, color, "OBS_" + b["name"].upper() if movable else None))
    for c in lay["cylinders"]:
        parts.append(_solid_cyl(c["name"], c["x"], c["y"], c["r"], "0.30 0.45 0.70",
                                def_name="OBS_" + c["name"].upper() if movable_defs else None))
    for d in lay["dynamic"]:
        parts.append(_solid_cyl(d["name"].lower(), d["a"][0], d["a"][1], d["r"], "0.90 0.45 0.10", def_name=d["name"]))
    parts.append("""DEF GOAL Solid {
  translation 2.0 2.0 0.002
  name "goal_marker"
  children [
    Shape {
      appearance PBRAppearance { baseColor 0.10 0.75 0.25 roughness 1 metalness 0 emissiveColor 0.05 0.35 0.10 }
      geometry Cylinder { height 0.004 radius 0.20 }
    }
  ]
}
DEF ROBOT TurtleBot3Burger {
  translation 0 0 0
  rotation 0 0 1 0
  controller "%s"
  supervisor TRUE
}
Robot {
  translation 0 0 8.0
  rotation 0 1 0 1.5708
  name "observer"
  controller "observer_recorder"
  children [
    Camera { name "overhead" width 720 height 720 fieldOfView 1.0 }
  ]
}
""")
    return "".join(parts).replace('controller "%s"', f'controller "{controller}"')


def check_gaps(lay):
    """Fraction of a 10 cm grid where the robot centre (r = 0.105 m) fits without contact."""
    from navshield.geometry import clearance
    free = total = 0
    for x in [i * 0.1 - HALF + 0.05 for i in range(80)]:
        for y in [j * 0.1 - HALF + 0.05 for j in range(80)]:
            total += 1
            free += clearance(x, y, lay) > 0.105
    return free / total


def write_phase2(wdir):
    """Phase 2: arena_p2.wbt (phase2_controller, movable obstacles) + maps_p2.json (all map ids)."""
    from navshield import load_config
    from navshield.maps import random_layout
    cfg = load_config()
    base = layout()
    with open(os.path.join(wdir, "arena_p2.wbt"), "w", encoding="utf-8") as f:
        f.write(world(base, controller="phase2_controller", movable_defs=True))
    hi = max(v[1] for k, v in cfg["maps"].items() if isinstance(v, list))
    maps = {"0": dict(base, map_id=0)}
    for m in range(1, hi + 1):
        maps[str(m)] = random_layout(base, m, cfg["maps"]["min_gap"])
    with open(os.path.join(wdir, "maps_p2.json"), "w", encoding="utf-8") as f:
        json.dump(maps, f)
    fr = [maps[k]["free_fraction"] for k in maps if k != "0"]
    print(f"wrote arena_p2.wbt + maps_p2.json: maps 0..{hi}, free fraction {min(fr):.2f}-{max(fr):.2f}")


if __name__ == "__main__":
    lay = layout()
    wdir = os.path.join(PROJECT_ROOT, "worlds")
    os.makedirs(wdir, exist_ok=True)
    if "--phase2" in sys.argv:
        write_phase2(wdir)
        sys.exit(0)
    with open(os.path.join(wdir, "arena.wbt"), "w", encoding="utf-8") as f:
        f.write(world(lay))
    with open(os.path.join(wdir, "arena_layout.json"), "w", encoding="utf-8") as f:
        json.dump(lay, f, indent=2)
    print(f"wrote arena.wbt + arena_layout.json: {len(lay['boxes'])} boxes/walls, "
          f"{len(lay['cylinders'])} cylinders, {len(lay['dynamic'])} dynamic")
    print(f"free-space fraction (robot centre can stand): {check_gaps(lay):.2%}")
