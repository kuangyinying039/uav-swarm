"""Map each PX4 local odometry origin onto the shared Isaac ENU world.

PX4 SITL sets the local-position origin at that vehicle's spawn. The pursuit
policy, shield and evader all assume one world frame: x east, y north, z up.
Adding the scenario spawn (xy only) reconstructs that frame. Height is already
metres above the ground in the local ENU z, so it is not shifted again.
"""

from __future__ import annotations

import json
from pathlib import Path


def default_layout_path() -> Path:
    return Path(__file__).resolve().parent / "gazebo" / "sage_cylinders.json"


def load_layout(path: Path | None = None) -> dict:
    source = Path(path) if path is not None else default_layout_path()
    return json.loads(source.read_text(encoding="utf-8"))


def spawn_xy(layout: dict) -> dict[str, tuple[float, float]]:
    """Namespace → scenario spawn xy. px4_0 is the evader, px4_1.. are pursuers."""
    evader = layout["agents"]["evader"]["spawn_enu"]
    origins = {"px4_0": (float(evader[0]), float(evader[1]))}
    for index, pursuer in enumerate(layout["agents"]["pursuers"]):
        point = pursuer["spawn_enu"]
        origins[f"px4_{index + 1}"] = (float(point[0]), float(point[1]))
    return origins


def flight_altitude_m(layout: dict) -> float:
    """Isaac free-3D altitude stored on the evader spawn."""
    return float(layout["agents"]["evader"]["spawn_enu"][2])


def to_world(local_enu: tuple[float, float, float], origin_xy: tuple[float, float]) -> tuple[float, float, float]:
    return (float(local_enu[0]) + origin_xy[0], float(local_enu[1]) + origin_xy[1], float(local_enu[2]))
