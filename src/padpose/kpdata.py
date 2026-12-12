"""Data for the keypoint model: a fast image cache, augmentation and heatmap targets.

The synthetic dataset and the real test sets share one label format (labels.jsonl):
640x480 images, 9 keypoints [u, v, visible] in pixels, the camera K and the true pose.
Reading thousands of PNGs from the Windows drive every epoch is slow in WSL, so each
set is read once, shrunk to the network input size and stored in one .npz file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

LABEL_W, LABEL_H = 640, 480  # size the labels refer to (renders and processed real photos)


# ------------------------------------------------------------------ cache
def load_set(dataset: Path, size: tuple[int, int], cache_dir: Path = Path("outputs/cache")) -> dict:
    """Images (N, H, W, 3) uint8 BGR at ``size``, keypoints (N, 9, 3) at ``size``, plus the raw labels."""
    labels = [json.loads(line) for line in (dataset / "labels.jsonl").read_text().splitlines() if line]
    if not labels:
        raise SystemExit(f"{dataset}/labels.jsonl is empty")
    key = hashlib.md5((str(dataset.resolve()) + str(size) + str(len(labels))).encode()).hexdigest()[:10]
    cache = cache_dir / f"{dataset.name}_{size[0]}x{size[1]}_{key}.npz"
    if cache.exists():
        z = np.load(cache)
        images = z["images"]
    else:
        cache_dir.mkdir(parents=True, exist_ok=True)
        images = np.empty((len(labels), size[1], size[0], 3), np.uint8)
        for i, lab in enumerate(labels):
            img = cv2.imread(str(dataset / lab["image"]))
            if img is None:
                raise FileNotFoundError(dataset / lab["image"])
            images[i] = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        np.savez(cache, images=images)
    kps = np.array([lab["keypoints"] for lab in labels], np.float32)
    kps[..., 0] *= size[0] / LABEL_W
    kps[..., 1] *= size[1] / LABEL_H
    return {"images": images, "keypoints": kps, "labels": labels}


def split_by_scene(labels: list[dict], val_fraction: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Train / validation indices. The 4 views of one scene always land on the same side,
    otherwise validation would contain near-copies of training images (a leak)."""
    scenes = np.array([lab.get("scene", i) for i, lab in enumerate(labels)])
    uniq = np.unique(scenes)
    rng = np.random.default_rng(seed)
    val_scenes = set(rng.choice(uniq, size=max(1, round(val_fraction * len(uniq))), replace=False).tolist())
    is_val = np.array([s in val_scenes for s in scenes])
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


# ------------------------------------------------------------------ augmentation
def augment(img: np.ndarray, kps: np.ndarray, rng: np.random.Generator, cfg: dict):
    """Random zoom, rotation, shift (keypoints move along) and camera-like colour changes."""
    H, W = img.shape[:2]
    kps = kps.copy()
    s = rng.uniform(*cfg["scale"])
    a = rng.uniform(-cfg["rotate_deg"], cfg["rotate_deg"])
    M = cv2.getRotationMatrix2D((W / 2, H / 2), a, s)
    M[:, 2] += rng.uniform(-cfg["shift"], cfg["shift"], 2) * [W, H]
    # replicate the border: a mirrored border could contain a second, fake pad
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    kps[:, :2] = kps[:, :2] @ M[:, :2].T + M[:, 2]
    inside = (kps[:, 0] >= 0) & (kps[:, 0] < W) & (kps[:, 1] >= 0) & (kps[:, 1] < H)
    kps[:, 2] *= inside
    if cfg.get("occluders"):  # before the colour changes, so occluders get the same camera look
        img, kps = add_occluders(img, kps, rng, cfg["occluders"])

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-1, 1) * cfg["hue_deg"] / 2) % 180  # OpenCV hue is 0..180
    hsv[..., 1] *= 1 + rng.uniform(-1, 1) * cfg["saturation"]
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    mean = img.mean()
    img = (img - mean) * (1 + rng.uniform(-1, 1) * cfg["contrast"]) + mean  # contrast around the mean
    img = img + rng.uniform(-1, 1) * cfg["brightness"] * 128  # brightness
    if rng.uniform() < cfg["blur_prob"]:
        k = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (k, k), 0)
    img = img + rng.normal(0, rng.uniform(0, cfg["noise_std"]), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.uniform() < cfg["jpeg_prob"]:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 90))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img, kps


def add_occluders(img: np.ndarray, kps: np.ndarray, rng: np.random.Generator, cfg: dict):
    """Paint 1..max_count random objects (blobs or sticks), mostly near the pad; covered keypoints -> hidden.

    Real photos have cups, glasses and stones on the pad; renders have far fewer occluded corners.
    Each occluder is a random polygon (blob) or a thick line (stick, like glasses or a pen),
    filled with a random colour, a light-to-dark gradient and noise.
    """
    if rng.uniform() >= cfg["prob"]:
        return img, kps
    H, W = img.shape[:2]
    img, kps = img.astype(np.float32), kps.copy()
    vis = kps[:, 2] > 0
    span = max(float(np.ptp(kps[vis, 0])), float(np.ptp(kps[vis, 1])), 20.0) if vis.sum() >= 2 else 0.3 * W
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    for _ in range(int(rng.integers(1, cfg["max_count"] + 1))):
        if vis.any() and rng.uniform() < cfg["near_keypoint"]:
            c = kps[rng.choice(np.flatnonzero(vis)), :2] + rng.normal(0, 0.15 * span, 2)
        else:
            c = rng.uniform([0, 0], [W, H])
        r = span * rng.uniform(*cfg["size"])
        mask = np.zeros((H, W), np.uint8)
        if rng.uniform() < cfg["stick_prob"]:
            a = rng.uniform(0, np.pi)
            d = np.array([np.cos(a), np.sin(a)]) * r * 1.5
            p0, p1 = np.round((c - d) * 4).astype(int), np.round((c + d) * 4).astype(int)
            width = max(2, int(r * rng.uniform(0.08, 0.2)))
            cv2.line(mask, tuple(p0), tuple(p1), 255, width, cv2.LINE_AA, shift=2)
        else:
            n = int(rng.integers(5, 10))
            ang = np.sort(rng.uniform(0, 2 * np.pi, n))
            rad = r * rng.uniform(0.6, 1.0, n)
            poly = np.stack([c[0] + rad * np.cos(ang), c[1] + rad * np.sin(ang)], 1)
            cv2.fillPoly(mask, [np.round(poly * 4).astype(np.int32)], 255, cv2.LINE_AA, shift=2)
        g = rng.normal(0, 1, 2)
        grad = ((xs - c[0]) * g[0] + (ys - c[1]) * g[1]) / max(r, 1.0)  # light from one side
        colour = rng.uniform(0, 255, 3)
        fill = colour[None, None, :] * np.clip(1 + 0.25 * grad, 0.4, 1.4)[..., None]
        fill = fill + rng.normal(0, rng.uniform(2, 12), fill.shape)
        a = (mask.astype(np.float32) / 255)[..., None]
        img = img * (1 - a) + fill * a
        u = np.clip(np.round(kps[:, 0]).astype(int), 0, W - 1)
        v = np.clip(np.round(kps[:, 1]).astype(int), 0, H - 1)
        kps[:, 2] *= mask[v, u] < 128
    return np.clip(img, 0, 255).astype(np.uint8), kps


# ------------------------------------------------------------------ heatmaps
def to_heatmap_coords(uv: np.ndarray, stride: int) -> np.ndarray:
    """Image pixel -> heatmap cell coordinates (pixel centres at integers in both)."""
    return (uv + 0.5) / stride - 0.5


def from_heatmap_coords(xy: np.ndarray, stride: int) -> np.ndarray:
    return (xy + 0.5) * stride - 0.5


def make_heatmaps(kps: np.ndarray, size: tuple[int, int], stride: int, sigma: float, hidden: str = "ignore"):
    """One Gaussian blob per visible keypoint. Returns heatmaps (K, h, w) and weights (K,).

    hidden="ignore": hidden keypoints get weight 0 (the network may put a peak anywhere).
    hidden="zero":   hidden keypoints must have an empty heatmap (weight 1), so the network
                     learns to say "not visible" with a low peak -> low confidence -> not used for PnP.
    """
    W, H = size
    h, w = H // stride, W // stride
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    hm = np.zeros((len(kps), h, w), np.float32)
    c = to_heatmap_coords(kps[:, :2], stride)
    for k, ((x, y), vis) in enumerate(zip(c, kps[:, 2], strict=True)):
        if vis > 0:
            hm[k] = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma**2))
    if hidden == "zero":
        return hm, np.ones(len(kps), np.float32)
    return hm, (kps[:, 2] > 0).astype(np.float32)


def decode_heatmaps(hm: np.ndarray, stride: int) -> np.ndarray:
    """Peak of each heatmap, refined to sub-pixel.

    The blobs are Gaussians, and the log of a Gaussian is a parabola: fitting a parabola
    through the peak and its two neighbours (in x and in y) gives the exact centre.
    Returns (K, 3): u, v (image pixels) and confidence (peak height)."""
    K, h, w = hm.shape
    out = np.zeros((K, 3), np.float32)
    lg = np.log(np.clip(hm, 1e-6, None))
    for k in range(K):
        y, x = np.unravel_index(int(np.argmax(hm[k])), (h, w))
        fx, fy = float(x), float(y)
        if 0 < x < w - 1:
            a, c, b = lg[k, y, x - 1], lg[k, y, x], lg[k, y, x + 1]
            den = a - 2 * c + b
            if den < 0:
                fx += float(np.clip(0.5 * (a - b) / den, -0.5, 0.5))
        if 0 < y < h - 1:
            a, c, b = lg[k, y - 1, x], lg[k, y, x], lg[k, y + 1, x]
            den = a - 2 * c + b
            if den < 0:
                fy += float(np.clip(0.5 * (a - b) / den, -0.5, 0.5))
        out[k, :2] = from_heatmap_coords(np.array([fx, fy], np.float32), stride)
        out[k, 2] = hm[k].max()
    return out
