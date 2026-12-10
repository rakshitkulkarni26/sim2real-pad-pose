"""Random scenes for synthetic data: what the renderer should draw, as plain numbers.

This module only uses numpy, so it runs both in our normal Python and inside
Blender's own Python (BlenderProc). The renderer script turns these numbers into
Blender objects; everything that decides *where things are* lives here and is
unit-tested without Blender.

Conventions (same as the rest of the project):

- world frame: x, y on the ground, z up, metres
- pad frame: origin at the pad centre, x right, y forward (towards the arrow), z up
- camera frame (OpenCV): x right, y down, z forward (along the optical axis)
- ``cam2world_cv``: 4x4 matrix mapping camera coordinates to world coordinates
"""

from __future__ import annotations

import numpy as np


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def look_at_cv(camera_pos, target, up) -> np.ndarray:
    """Rotation world -> camera (rows = camera x, y, z axes in world coordinates)."""
    C, T, U = (np.asarray(v, float) for v in (camera_pos, target, up))
    z = T - C
    z /= np.linalg.norm(z)
    x = np.cross(z, U)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z])


def camera_pose(target, distance: float, tilt_deg: float, azimuth_deg: float, roll_deg: float):
    """Camera looking at ``target`` from ``distance``, ``tilt_deg`` away from straight down.

    azimuth = direction (in the ground plane) from the target towards the camera;
    roll = rotation of the image around the optical axis.
    Returns ``cam2world_cv`` (4x4).
    """
    tilt, az, roll = np.radians([tilt_deg, azimuth_deg, roll_deg])
    T = np.asarray(target, float)
    C = T + distance * np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
    # "up" in the image = away from the camera along the ground; any fixed choice works for tilt 0
    up = np.array([-np.cos(az), -np.sin(az), 0.0]) if tilt > 1e-3 else np.array([0.0, 1.0, 0.0])
    R = look_at_cv(C, T, up)
    c, s = np.cos(roll), np.sin(roll)
    R = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]) @ R  # roll about the camera z axis
    M = np.eye(4)
    M[:3, :3] = R.T
    M[:3, 3] = C
    return M


def pad_to_camera(cam2world_cv: np.ndarray, pad2world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation and translation that map pad coordinates into camera coordinates (OpenCV)."""
    M = np.linalg.inv(np.asarray(cam2world_cv)) @ np.asarray(pad2world)
    return M[:3, :3], M[:3, 3]


def project(points_pad: np.ndarray, K: np.ndarray, R: np.ndarray, t: np.ndarray):
    """Pinhole projection without distortion. Returns pixels (n, 2) and depth z (n,)."""
    Xc = points_pad @ R.T + t
    z = Xc[:, 2]
    uv = (Xc[:, :2] / z[:, None]) @ np.asarray(K)[:2, :2].T + np.asarray(K)[:2, 2]
    return uv, z


def _u(rng, lohi) -> float:
    return float(rng.uniform(lohi[0], lohi[1]))


def sample_scene(rng: np.random.Generator, cfg: dict) -> dict:
    """One scene: pad pose, ground look, lights, distractors and several camera views."""
    pad_cfg, cam, light, dis, ground = (cfg[k] for k in ("pad", "camera", "light", "distractors", "ground"))
    yaw = np.radians(_u(rng, pad_cfg["yaw_deg"]))
    off = rng.uniform(-pad_cfg["offset_m"], pad_cfg["offset_m"], 2)
    pad2world = np.eye(4)
    pad2world[:3, :3] = rot_z(yaw)
    pad2world[:3, 3] = [off[0], off[1], 0.001]  # 1 mm above the ground: no flicker between the two planes

    views = []
    for _ in range(cfg["views_per_scene"]):
        target = pad2world[:3, 3] + np.r_[rng.uniform(-1, 1, 2) * cam["look_at_offset_m"], 0.0]
        dist, tilt = _u(rng, cam["distance_m"]), _u(rng, cam["tilt_deg"])
        M = camera_pose(target, dist, tilt, rng.uniform(0, 360), _u(rng, cam["roll_deg"]))
        views.append({"cam2world_cv": M.tolist(), "distance_m": dist, "tilt_deg": tilt})

    n_dis = int(rng.integers(dis["count"][0], dis["count"][1] + 1))
    distractors = []
    for _ in range(n_dis):
        r = dis["radius_m"] * np.sqrt(rng.uniform())
        a = rng.uniform(0, 2 * np.pi)
        size = _u(rng, dis["size_m"])
        distractors.append(
            {
                "shape": str(rng.choice(["CUBE", "CYLINDER", "SPHERE", "CONE"])),
                "location": [float(off[0] + r * np.cos(a)), float(off[1] + r * np.sin(a)), size / 2],
                "rotation_z": float(rng.uniform(0, 2 * np.pi)),
                "size": size,
                "color": rng.uniform(0.02, 0.95, 3).tolist(),
                "roughness": float(rng.uniform(0.2, 1.0)),
            }
        )

    use_photo = ground["mode"] == "photo" or (ground["mode"] == "mixed" and rng.uniform() < 0.5)
    return {
        "pad2world": pad2world.tolist(),
        "views": views,
        "paper_roughness": float(rng.uniform(0.4, 0.95)),
        "ground": {
            "photo": bool(use_photo),
            "photo_index": int(rng.integers(0, 1_000_000)),
            "pattern": str(rng.choice(["noise", "voronoi", "checker", "wave"])),
            "photo_tiles": float(rng.uniform(2, 12)),
            "color_a": rng.uniform(0.02, 0.9, 3).tolist(),
            "color_b": rng.uniform(0.02, 0.9, 3).tolist(),
            "noise_scale": _u(rng, ground.get("pattern_scale", [2, 60])),
            "noise_detail": float(rng.uniform(0, 12)),
            "roughness": float(rng.uniform(0.3, 1.0)),
        },
        "sun": {
            "strength": _u(rng, light["sun_strength"]),
            "elevation_deg": _u(rng, light["sun_elevation_deg"]),
            "azimuth_deg": float(rng.uniform(0, 360)),
            "color": [1.0, float(rng.uniform(0.85, 1.0)), float(rng.uniform(0.7, 1.0))],
        },
        "exposure": _u(rng, light.get("exposure", [0.0, 0.0])),
        "ambient": {"strength": _u(rng, light["ambient"]), "color": rng.uniform(0.5, 1.0, 3).tolist()},
        "point_light": {
            "on": bool(rng.uniform() < light["point_light_prob"]),
            "location": [float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-1.5, 1.5)), _u(rng, [0.5, 2.5])],
            "energy": _u(rng, [20, 300]),
        },
        "distractors": distractors,
    }
