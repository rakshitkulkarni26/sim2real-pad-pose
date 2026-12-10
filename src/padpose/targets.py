"""The printed objects: the landing pad sheet and the calibration board.

Coordinate frame of the pad (used everywhere in the project):

    origin  = centre of the pad
    x       = to the right on the sheet
    y       = up the sheet (towards the arrow, the pad's "forward")
    z       = out of the paper, towards the camera
    unit    = metre (the YAML file is in millimetres; we convert here)

Everything a camera can measure about the pad (its pose, its keypoints) is
defined in this frame, so this file is the single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

MM = 1e-3  # one millimetre in metres


def load_config(path: str | Path = "configs/pad.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


@dataclass
class PadGeometry:
    """3D points of the pad sheet, in metres, in the pad frame (z = 0)."""

    tag_size: float
    tag_centres: dict[int, tuple[float, float]]
    keypoints: dict[str, tuple[float, float]]
    outline: np.ndarray  # corners of the black square, for drawing
    tag_family: str

    @classmethod
    def from_config(cls, cfg: dict) -> PadGeometry:
        s = cfg.get("print_scale", 1.0) * MM
        p = cfg["pad_sheet"]
        half = p["pad_square_mm"] / 2
        h = p["h_mm"]
        a = p["arrow_mm"]
        kp = {
            # 4 corners of the black square (counter-clockwise from top-left)
            "square_tl": (-half, half),
            "square_bl": (-half, -half),
            "square_br": (half, -half),
            "square_tr": (half, half),
            # 4 outer corners of the "H"
            "h_tl": (-h["width"] / 2, h["height"] / 2),
            "h_bl": (-h["width"] / 2, -h["height"] / 2),
            "h_br": (h["width"] / 2, -h["height"] / 2),
            "h_tr": (h["width"] / 2, h["height"] / 2),
            # tip of the arrow: breaks the symmetry, so "forward" is unique
            "arrow_tip": (0.0, a["tip_y"]),
        }
        return cls(
            tag_size=p["tag_size_mm"] * s,
            tag_centres={int(k): (v[0] * s, v[1] * s) for k, v in p["tag_centres_mm"].items()},
            keypoints={k: (x * s, y * s) for k, (x, y) in kp.items()},
            outline=np.array([[-half, half], [half, half], [half, -half], [-half, -half]]) * s,
            tag_family=p["tag_family"],
        )

    def tag_corners_3d(self, tag_id: int) -> np.ndarray:
        """3D corners of one tag in OpenCV's order: top-left, top-right, bottom-right, bottom-left."""
        cx, cy = self.tag_centres[tag_id]
        h = self.tag_size / 2
        pts = [(cx - h, cy + h), (cx + h, cy + h), (cx + h, cy - h), (cx - h, cy - h)]
        return np.array([[x, y, 0.0] for x, y in pts], dtype=np.float64)

    def keypoints_3d(self) -> tuple[list[str], np.ndarray]:
        names = list(self.keypoints)
        pts = np.array([[*self.keypoints[n], 0.0] for n in names], dtype=np.float64)
        return names, pts


# ----------------------------------------------------------------- drawing the sheets
def _aruco_dict(name: str):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))


def render_pad_sheet(
    cfg: dict, with_tags: bool = True, px_per_mm: float | None = None
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Draw the A3 pad sheet as a white image with black shapes.

    ``with_tags=False`` gives the sheet as the learned model will see it: real test
    photos have the tags painted out, and synthetic renders never contain them.
    Returns the image, the pixels per mm and the pixel position of the pad centre.
    Pixel rows grow downwards, the pad's y grows upwards: one sign flip.
    """
    p = cfg["pad_sheet"]
    ppm = px_per_mm or p["px_per_mm"]
    W, H = int(p["page_mm"][0] * ppm), int(p["page_mm"][1] * ppm)
    img = np.full((H, W), 255, np.uint8)
    u0, v0 = W / 2, H / 2

    def px(x_mm: float, y_mm: float) -> tuple[int, int]:
        return int(round(u0 + x_mm * ppm)), int(round(v0 - y_mm * ppm))

    half = p["pad_square_mm"] / 2
    cv2.rectangle(img, px(-half, half), px(half, -half), 0, -1)
    cv2.circle(img, px(0, 0), int(p["circle_radius_mm"] * ppm), 255, -1, cv2.LINE_AA)
    h = p["h_mm"]
    w2, h2, bar = h["width"] / 2, h["height"] / 2, h["bar"]
    cv2.rectangle(img, px(-w2, h2), px(-w2 + bar, -h2), 0, -1)  # left post
    cv2.rectangle(img, px(w2 - bar, h2), px(w2, -h2), 0, -1)  # right post
    cv2.rectangle(img, px(-w2, bar / 2), px(w2, -bar / 2), 0, -1)  # cross bar
    a = p["arrow_mm"]
    tri = np.array(
        [
            px(0, a["tip_y"]),
            px(-a["base_width"] / 2, a["base_y"]),
            px(a["base_width"] / 2, a["base_y"]),
        ]
    )
    cv2.fillPoly(img, [tri], 0, cv2.LINE_AA)

    d = _aruco_dict(p["tag_family"])
    size_px = int(round(p["tag_size_mm"] * ppm))
    for tag_id, (cx, cy) in (p["tag_centres_mm"] if with_tags else {}).items():
        tag = cv2.aruco.generateImageMarker(d, int(tag_id), size_px, borderBits=1)
        u, v = px(cx - p["tag_size_mm"] / 2, cy + p["tag_size_mm"] / 2)
        img[v : v + size_px, u : u + size_px] = tag
        cv2.putText(
            img,
            f"id {tag_id}",
            (u, v + size_px + int(6 * ppm)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.25 * ppm,
            120,
            max(1, ppm // 4),
        )

    # bottom middle, between the two lower tags
    _scale_bar(img, ppm, (int(u0 - 50 * ppm), H - int(12 * ppm)))
    return img, ppm, (u0, v0)


def render_calib_sheet(cfg: dict) -> tuple[np.ndarray, object]:
    """Draw the ChArUco calibration board centred on an A4 page."""
    c = cfg["calib_sheet"]
    ppm = c["px_per_mm"]
    W, H = int(c["page_mm"][0] * ppm), int(c["page_mm"][1] * ppm)
    board = charuco_board(cfg)
    bw, bh = c["squares"][0] * c["square_mm"] * ppm, c["squares"][1] * c["square_mm"] * ppm
    board_img = board.generateImage((int(bw), int(bh)), marginSize=0, borderBits=1)
    img = np.full((H, W), 255, np.uint8)
    u, v = (W - int(bw)) // 2, (H - int(bh)) // 2
    img[v : v + board_img.shape[0], u : u + board_img.shape[1]] = board_img
    _scale_bar(img, ppm, (int(15 * ppm), H - int(12 * ppm)))
    return img, board


def charuco_board(cfg: dict):
    c = cfg["calib_sheet"]
    s = cfg.get("print_scale", 1.0) * MM
    return cv2.aruco.CharucoBoard(
        tuple(c["squares"]), c["square_mm"] * s, c["marker_mm"] * s, _aruco_dict(c["dictionary"])
    )


def _scale_bar(img: np.ndarray, ppm: int, origin: tuple[int, int]) -> None:
    """A 100 mm bar: measure it with a ruler to check the print really is 100 %."""
    u, v = origin
    cv2.rectangle(img, (u, v - int(2 * ppm)), (u + 100 * ppm, v), 0, -1)
    for k in range(0, 101, 10):
        cv2.line(img, (u + k * ppm, v - int(4 * ppm)), (u + k * ppm, v), 0, max(1, ppm // 5))
    cv2.putText(
        img,
        "100 mm - measure me",
        (u, v - int(6 * ppm)),  # above the bar, so it never runs into the tags
        cv2.FONT_HERSHEY_SIMPLEX,
        0.3 * ppm,
        0,
        max(1, ppm // 4),
    )


def save_pdf(img: np.ndarray, page_mm: tuple[float, float], path: Path) -> None:
    """Save an image as a PDF page of exactly page_mm, so 100 % printing keeps true size."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(page_mm[0] / 25.4, page_mm[1] / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_axis_off()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=img.shape[1] / (page_mm[0] / 25.4))
    plt.close(fig)


def _paper_name(page_mm) -> str:
    return {(297, 420): "A3", (210, 297): "A4"}.get(tuple(sorted(page_mm)), f"{page_mm[0]}x{page_mm[1]}mm")


def write_targets(cfg: dict, out_dir: Path) -> list[Path]:
    """Create the two printable PDFs plus PNG previews."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pad, _, _ = render_pad_sheet(cfg)
    calib, _ = render_calib_sheet(cfg)
    files = []
    for name, img, page in (
        ("pad_sheet_" + _paper_name(cfg["pad_sheet"]["page_mm"]), pad, cfg["pad_sheet"]["page_mm"]),
        ("calib_board_A4", calib, cfg["calib_sheet"]["page_mm"]),
    ):
        pdf = out_dir / f"{name}.pdf"
        save_pdf(img, page, pdf)
        png = out_dir / f"{name}_preview.png"
        cv2.imwrite(str(png), cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA))
        files += [pdf, png]
    return files
