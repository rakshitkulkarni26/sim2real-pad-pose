"""Fake photos of a flat sheet seen by a virtual camera.

A flat sheet seen by a pinhole camera is just a perspective warp (a homography),
so we can make "photos" with a perfectly known pose. Used to

- test that calibration and ground-truth pose really recover the truth, and
- show you what the camera sees before you print anything (``padpose demo``).

This is the simplest possible "synthetic data". BlenderProc (Phase 2) does the same
with real 3D rendering: light, shadows, textures, depth and segmentation.
"""

from __future__ import annotations

import cv2
import numpy as np

MM = 1e-3


def look_at(camera_pos, target, up) -> tuple[np.ndarray, np.ndarray]:
    """rvec, tvec of a camera at camera_pos looking at target (world -> camera)."""
    C, T, U = (np.asarray(v, float) for v in (camera_pos, target, up))
    z = (T - C) / np.linalg.norm(T - C)
    x = np.cross(z, U)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    rvec, _ = cv2.Rodrigues(R)
    return rvec, -R @ C


def warp_plane(
    sheet: np.ndarray,
    plane_from_px: np.ndarray,
    K: np.ndarray,
    rvec,
    tvec,
    size: tuple[int, int],
    rng=None,
    noise: float = 2.0,
) -> np.ndarray:
    """Render a flat sheet into a camera image.

    plane_from_px maps sheet pixels (u, v, 1) to plane coordinates (X, Y, 1) in metres.
    """
    R, _ = cv2.Rodrigues(np.asarray(rvec, float))
    H = K @ np.c_[R[:, 0], R[:, 1], np.asarray(tvec, float).ravel()] @ plane_from_px
    img = cv2.warpPerspective(sheet, H, size, flags=cv2.INTER_AREA, borderValue=150)
    img = cv2.GaussianBlur(img, (3, 3), 0.6)
    if rng is not None and noise > 0:
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img


def pad_plane_from_px(ppm: float, centre_px: tuple[float, float], scale: float = 1.0) -> np.ndarray:
    """Pad sheet pixel -> pad frame (x right, y up, metres)."""
    u0, v0 = centre_px
    s = scale * MM / ppm
    return np.array([[s, 0, -u0 * s], [0, -s, v0 * s], [0, 0, 1.0]])


def board_plane_from_px(ppm: float, scale: float = 1.0) -> np.ndarray:
    """ChArUco board image pixel -> board frame (x right, y down, origin top-left)."""
    s = scale * MM / ppm
    return np.array([[s, 0, 0], [0, s, 0], [0, 0, 1.0]])


def default_K(size: tuple[int, int] = (1280, 960), fov_deg: float = 65.0) -> np.ndarray:
    w, h = size
    f = (w / 2) / np.tan(np.radians(fov_deg / 2))
    return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
