"""Ground-truth pose of the pad from the four AprilTags printed around it.

Idea in one line: we know where each tag corner is on the paper (3D, in metres),
the camera sees where it is in the photo (2D, in pixels), and PnP finds the one
camera pose that maps the first onto the second.

This gives an exact label for every real photo, with no hand-labelling. Later the
learned model must find the same pose from the pad alone, without the tags.
"""

from __future__ import annotations

import cv2
import numpy as np

from .camera import Camera
from .targets import PadGeometry


def detect_tags(img: np.ndarray, family: str) -> dict[int, np.ndarray]:
    """Return {tag id: 4x2 corner pixels (TL, TR, BR, BL)}."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, family)), params)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners, strict=True)}


def camera_in_pad_frame(rvec: np.ndarray, tvec: np.ndarray) -> tuple[np.ndarray, float]:
    """Camera position in the pad frame (metres) and tilt (deg, 0 = looking straight down)."""
    R, _ = cv2.Rodrigues(rvec)
    C = (-R.T @ tvec).ravel()
    optical_axis_in_pad = R.T @ np.array([0.0, 0.0, 1.0])
    tilt = float(np.degrees(np.arccos(np.clip(-optical_axis_in_pad[2], -1.0, 1.0))))
    return C, tilt


def estimate_pose(img: np.ndarray, cam: Camera, geo: PadGeometry, min_tags: int = 2) -> dict:
    """Pose of the pad relative to the camera from the visible tags.

    Returns a dict with ok=False and a reason if not enough tags are seen.
    """
    tags = {k: v for k, v in detect_tags(img, geo.tag_family).items() if k in geo.tag_centres}
    if len(tags) < min_tags:
        return {"ok": False, "reason": f"{len(tags)} tag(s) found, need {min_tags}", "tags": tags}
    obj = np.concatenate([geo.tag_corners_3d(k) for k in sorted(tags)])
    imgp = np.concatenate([tags[k] for k in sorted(tags)]).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj, imgp, cam.K, cam.dist, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return {"ok": False, "reason": "solvePnP failed", "tags": tags}
    rvec, tvec = cv2.solvePnPRefineLM(obj, imgp, cam.K, cam.dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, cam.K, cam.dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - imgp, axis=1)
    C, tilt = camera_in_pad_frame(rvec, tvec)
    names, kp3 = geo.keypoints_3d()
    kp2, _ = cv2.projectPoints(kp3, rvec, tvec, cam.K, cam.dist)
    return {
        "ok": True,
        "tags_used": sorted(tags),
        "rvec": rvec.ravel(),
        "tvec": tvec.ravel(),
        "reprojection_px_mean": float(err.mean()),
        "reprojection_px_max": float(err.max()),
        "camera_position_m": C,
        "distance_m": float(np.linalg.norm(tvec)),
        "tilt_deg": tilt,
        "keypoints_px": dict(zip(names, kp2.reshape(-1, 2).tolist(), strict=True)),
        "tags": tags,
    }


def draw_pose(img: np.ndarray, res: dict, cam: Camera, geo: PadGeometry) -> np.ndarray:
    """Overlay: green = detected tag corners, blue = pad outline, red = keypoints, axes."""
    out = img.copy()
    for tag_id, c in res.get("tags", {}).items():
        cv2.polylines(out, [c.astype(np.int32)], True, (60, 200, 60), 2)
        cv2.putText(
            out, str(tag_id), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (60, 200, 60), 2
        )
    if not res.get("ok"):
        cv2.putText(
            out, f"NO POSE: {res.get('reason')}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2
        )
        return out
    rvec, tvec = res["rvec"], res["tvec"]
    outline = np.c_[geo.outline, np.zeros(4)]
    o2, _ = cv2.projectPoints(outline, rvec, tvec, cam.K, cam.dist)
    cv2.polylines(out, [o2.reshape(-1, 2).astype(np.int32)], True, (230, 120, 30), 2)
    for name, (x, y) in res["keypoints_px"].items():
        cv2.circle(out, (int(x), int(y)), 5, (40, 40, 230), -1)
        cv2.putText(out, name, (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 230), 1)
    cv2.drawFrameAxes(out, cam.K, cam.dist, rvec, tvec, 0.08, 3)
    C = res["camera_position_m"]
    text = (
        f"height {C[2]:.2f} m  tilt {res['tilt_deg']:.0f} deg  "
        f"reproj {res['reprojection_px_mean']:.2f} px  tags {res['tags_used']}"
    )
    cv2.rectangle(out, (10, 10), (10 + 11 * len(text), 45), (255, 255, 255), -1)
    cv2.putText(out, text, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    return out


def to_json(res: dict) -> dict:
    """JSON-friendly copy of a pose result (numpy -> lists)."""
    out = {}
    for k, v in res.items():
        if k == "tags":
            out[k] = {str(i): c.tolist() for i, c in v.items()}
        elif isinstance(v, np.ndarray):
            out[k] = v.tolist()
        else:
            out[k] = v
    return out
