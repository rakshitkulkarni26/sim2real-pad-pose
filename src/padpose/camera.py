"""The camera: loading photos the same way every time, and calibrating it.

A camera is described by two things (see docs/lessons/01):

- the **intrinsic matrix K**: focal length (fx, fy) in pixels and the image centre (cx, cy)
- the **distortion coefficients**: how much the lens bends straight lines

Calibration finds both by photographing a board whose geometry we know exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(folder: str | Path) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXT)


def load_image(path: str | Path, width: int) -> np.ndarray:
    """Read a photo (phone EXIF rotation applied) and resize it to a fixed width.

    Calibration and every later step must see images of the same size, because K is
    measured in pixels of that size.
    """
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    if img.shape[1] != width:
        h = round(img.shape[0] * width / img.shape[1])
        img = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
    return img


@dataclass
class Camera:
    K: np.ndarray
    dist: np.ndarray
    size: tuple[int, int]  # (width, height) in pixels
    rms_px: float | None = None

    def save(self, path: str | Path) -> None:
        data = {
            "image_size": list(self.size),
            "K": self.K.round(4).tolist(),
            "dist": self.dist.ravel().round(6).tolist(),
            "rms_reprojection_px": None if self.rms_px is None else round(self.rms_px, 4),
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(data, sort_keys=False))

    @classmethod
    def load(cls, path: str | Path) -> Camera:
        d = yaml.safe_load(Path(path).read_text())
        return cls(
            np.array(d["K"], float),
            np.array(d["dist"], float),
            tuple(d["image_size"]),
            d.get("rms_reprojection_px"),
        )

    def check(self, img: np.ndarray) -> None:
        if (img.shape[1], img.shape[0]) != tuple(self.size):
            raise ValueError(
                f"image is {img.shape[1]}x{img.shape[0]} but the camera was calibrated at "
                f"{self.size[0]}x{self.size[1]}: hold the phone the same way (landscape) "
                "and do not change zoom"
            )

    def undistort(self, img: np.ndarray) -> np.ndarray:
        return cv2.undistort(img, self.K, self.dist)


# ----------------------------------------------------------------- calibration
def detect_charuco(img: np.ndarray, board) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Find the chessboard corners of the ChArUco board (with their ids)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(gray)
    return corners, ids


def calibrate(images: list[np.ndarray], board, min_corners: int = 8) -> tuple[Camera, dict]:
    """Calibrate from photos of the ChArUco board. Returns the camera and a report."""
    obj_pts, img_pts, used, per_image = [], [], [], []
    size = (images[0].shape[1], images[0].shape[0])
    for i, img in enumerate(images):
        if (img.shape[1], img.shape[0]) != size:
            raise ValueError(f"image {i} has a different size; use the same orientation and zoom")
        corners, ids = detect_charuco(img, board)
        n = 0 if ids is None else len(ids)
        per_image.append({"index": i, "corners": n})
        if n < min_corners:
            continue
        obj, imgp = board.matchImagePoints(corners, ids)
        obj_pts.append(obj.astype(np.float32))
        img_pts.append(imgp.astype(np.float32))
        used.append(i)
    if len(used) < 5:
        raise RuntimeError(
            f"only {len(used)} usable photos (need >= 5, better 15-25) with >= {min_corners} corners"
        )
    # Phone cameras have square pixels (fx = fy) and are already mostly undistorted by the phone,
    # so we fix the aspect ratio and the 6th-order distortion term k3. Freeing them lets the fit
    # explain noise with unrealistic values (we saw k3 = -6.5 and fx/fy differing by 2 %).
    K0 = np.array([[size[0], 0, size[0] / 2], [0, size[0], size[1] / 2], [0, 0, 1]], float)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO | cv2.CALIB_FIX_K3
    rms, K, dist, _, _, _, _, per_view = cv2.calibrateCameraExtended(
        obj_pts, img_pts, size, K0, None, flags=flags
    )
    for i, err in zip(used, per_view.ravel(), strict=True):
        per_image[i]["reprojection_px"] = float(err)
    cam = Camera(K, dist, size, float(rms))
    report = {
        "images": len(images),
        "used": len(used),
        "rms_reprojection_px": float(rms),
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "dist": dist.ravel().tolist(),
        "per_image": per_image,
        "_img_pts": img_pts,  # for the coverage plot (removed before saving)
    }
    return cam, report


def coverage_image(size: tuple[int, int], img_pts: list[np.ndarray]) -> np.ndarray:
    """Where in the image did calibration corners land? Gaps = unreliable distortion there."""
    w, h = size
    canvas = np.full((h, w, 3), 255, np.uint8)
    for k in range(1, 4):  # thirds grid
        cv2.line(canvas, (k * w // 3, 0), (k * w // 3, h), (220, 220, 220), 2)
        cv2.line(canvas, (0, k * h // 3), (w, k * h // 3), (220, 220, 220), 2)
    for pts in img_pts:
        for x, y in pts.reshape(-1, 2):
            cv2.circle(canvas, (int(x), int(y)), 4, (200, 90, 40), -1)
    cv2.putText(
        canvas,
        "calibration corners: fill the whole frame, edges and corners too",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
    )
    return canvas
