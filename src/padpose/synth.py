"""Synthetic data, the parts that run in our normal Python.

Pipeline (Phase 2):

    padpose synth prepare   -> texture PNG + setup.json      (here)
    blenderproc run scripts/render_pads.py ...  -> .hdf5      (Blender)
    padpose synth export    -> PNG images + labels.jsonl      (here)
    padpose synth preview   -> contact sheet + statistics     (here)

Labels per image: pad pose (rvec, tvec: pad -> camera, OpenCV), the 9 keypoints in
pixels with a visibility flag, the pad's bounding box, plus depth and mask files.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import targets
from .scene_sampling import pad_to_camera, project
from .synthview import default_K

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# ------------------------------------------------------------------ prepare
def render_K(camera_file: Path, width: int, height: int) -> tuple[np.ndarray, str]:
    """K for the render size: your calibration scaled, or a default (phone-like) K."""
    if camera_file.exists():
        cal = yaml.safe_load(camera_file.read_text())
        cw, ch = cal["image_size"]
        if abs(cw / ch - width / height) > 0.01:
            raise ValueError(
                f"calibration is {cw}x{ch} (aspect {cw / ch:.3f}) but renders are {width}x{height}; "
                "set image width/height in configs/render.yaml to the same aspect ratio"
            )
        K = np.array(cal["K"], float)
        K[:2] *= width / cw
        return K, f"calibration {camera_file} scaled by {width / cw:.3f}"
    return default_K((width, height)), "default K (no calibration file yet)"


def prepare(pad_cfg: dict, render_cfg: dict, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    W, H = render_cfg["image"]["width"], render_cfg["image"]["height"]
    K, k_source = render_K(Path(render_cfg["camera_file"]), W, H)
    sheet, _, _ = targets.render_pad_sheet(
        pad_cfg, with_tags=False, px_per_mm=render_cfg["texture_px_per_mm"]
    )
    tex = out / "pad_texture.png"
    cv2.imwrite(str(tex), sheet)
    photo_dir = Path(render_cfg["ground"]["photo_dir"])
    photos = sorted(str(p.resolve()) for p in photo_dir.glob("*") if p.suffix.lower() in IMAGE_EXT)
    if render_cfg["ground"]["mode"] != "procedural" and not photos:
        raise FileNotFoundError(f"ground mode '{render_cfg['ground']['mode']}' needs photos in {photo_dir}")
    scale = pad_cfg.get("print_scale", 1.0) / 1000
    setup = {
        "width": W,
        "height": H,
        "K": K.tolist(),
        "K_source": k_source,
        "texture": str(tex.resolve()),
        "sheet_m": [pad_cfg["pad_sheet"]["page_mm"][0] * scale, pad_cfg["pad_sheet"]["page_mm"][1] * scale],
        "ground_photos": photos,
        "render": render_cfg,
    }
    (out / "setup.json").write_text(json.dumps(setup, indent=1))
    return setup


# ------------------------------------------------------------------ export
def sheet_corners(setup_or_sheet_m) -> np.ndarray:
    w, h = setup_or_sheet_m
    return np.array([[-w / 2, h / 2, 0], [w / 2, h / 2, 0], [w / 2, -h / 2, 0], [-w / 2, -h / 2, 0]])


def label_view(meta: dict, segmap: np.ndarray, geo: targets.PadGeometry, sheet_m) -> dict:
    """Everything a model needs to learn from one rendered view, computed from the poses."""
    K = np.array(meta["K"])
    W, H = meta["width"], meta["height"]
    R, t = pad_to_camera(np.array(meta["cam2world_cv"]), np.array(meta["pad2world"]))
    names, P = geo.keypoints_3d()
    uv, z = project(P, K, R, t)
    pad_mask = segmap == 1
    kps = []
    for (u, v), depth in zip(uv, z, strict=True):
        inside = depth > 0 and 0 <= u < W and 0 <= v < H
        visible = bool(inside and pad_mask[int(v), int(u)])  # not hidden by a distractor
        kps.append([round(float(u), 2), round(float(v), 2), int(visible)])

    # self-check: the mask Blender rendered must match the sheet outline we project ourselves.
    # If the camera convention or the pad pose were wrong, these would not overlap.
    corners_uv, _ = project(sheet_corners(sheet_m), K, R, t)
    drawn = np.zeros((H, W), np.uint8)
    cv2.fillPoly(drawn, [np.round(corners_uv * 8).astype(np.int32)], 1, cv2.LINE_8, shift=3)
    union = np.logical_or(drawn, pad_mask).sum()
    # distractors hide parts of the sheet: compare only where nothing else is in front
    iou = float(np.logical_and(drawn, pad_mask).sum() / union) if union else 0.0
    occluded = float(1 - pad_mask.sum() / max(drawn.sum(), 1))

    sq = uv[[names.index(n) for n in ("square_tl", "square_bl", "square_br", "square_tr")]]
    x0, y0 = np.clip(sq.min(0), 0, [W, H])
    x1, y1 = np.clip(sq.max(0), 0, [W, H])
    rvec, _ = cv2.Rodrigues(R)
    return {
        "rvec": rvec.ravel().round(6).tolist(),
        "tvec": t.round(6).tolist(),
        "K": K.round(4).tolist(),
        "keypoint_names": names,
        "keypoints": kps,
        "keypoints_z": [round(float(v), 4) for v in z],  # distance along the optical axis, m
        "bbox_xywh": [
            round(float(x0), 1),
            round(float(y0), 1),
            round(float(x1 - x0), 1),
            round(float(y1 - y0), 1),
        ],
        "sheet_iou": round(iou, 4),
        "sheet_occluded": round(max(occluded, 0.0), 4),
        "sheet_px": int(drawn.sum()),
        "distance_m": meta.get("distance_m"),
        "tilt_deg": meta.get("tilt_deg"),
        "ground": meta.get("ground"),
        "n_distractors": meta.get("n_distractors"),
        "scene": meta.get("scene"),
        "view": meta.get("view"),
    }


def covered_by_object(lab: dict, depth: np.ndarray) -> bool:
    """True if, at the keypoints inside the image, something is closer to the camera than the pad.

    Used when the pad mask is empty: a box standing on the pad is fine (pad hidden); an empty
    mask with nothing in front of the pad means the mask is broken.
    """
    H, W = depth.shape
    closer = [
        float(depth[int(v), int(u)]) < z - 0.005
        for (u, v, _), z in zip(lab["keypoints"], lab["keypoints_z"], strict=True)
        if 0 <= u < W and 0 <= v < H
    ]
    return bool(closer) and float(np.mean(closer)) > 0.5


def read_hdf5(path: Path) -> dict:
    import h5py

    with h5py.File(path, "r") as f:
        return {
            "rgb": np.array(f["colors"]),
            "depth": np.array(f["depth"]),
            "segmap": np.array(f["category_id_segmaps"]),
            "meta": json.loads(bytes(np.array(f["meta"])).decode()),
        }


def export(hdf5_dir: Path, out: Path, pad_cfg: dict, render_cfg: dict, sheet_m) -> dict:
    geo = targets.PadGeometry.from_config(pad_cfg)
    rules = render_cfg["export"]
    for sub in ("images", "depth", "masks"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    files = sorted(hdf5_dir.glob("*.hdf5"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
    if not files:
        raise SystemExit(
            f"No .hdf5 files in {hdf5_dir}: run the blenderproc step first (and check it had no errors)."
        )
    stats = {"rendered": len(files), "kept": 0, "too_hidden": 0, "failed_self_check": 0}
    brightness, overexposed = [], 0
    with open(out / "labels.jsonl", "w") as fl, open(out / "dropped.jsonl", "w") as fd:
        for f in files:
            d = read_hdf5(f)
            lab = label_view(d["meta"], d["segmap"], geo, sheet_m)
            n_vis = sum(k[2] for k in lab["keypoints"])
            # the IoU check is only meaningful when the sheet is mostly unhidden and in view
            # ... and a sheet that should be clearly in view but has no mask pixels at all means
            # the mask itself is broken (this caught a real renderer bug), not that it is hidden
            no_mask = lab["sheet_px"] > 0.01 * d["segmap"].size and not (d["segmap"] == 1).any()
            if no_mask and covered_by_object(lab, d["depth"]):
                no_mask = False  # an object really stands on top of the whole pad: just hidden
            if no_mask or (lab["sheet_occluded"] < 0.05 and lab["sheet_iou"] < rules["min_sheet_iou"]):
                stats["failed_self_check"] += 1
                fd.write(json.dumps({"file": f.name, "reason": "self_check", **lab}) + "\n")
                continue
            if n_vis < rules["min_visible_keypoints"]:
                stats["too_hidden"] += 1
                fd.write(json.dumps({"file": f.name, "reason": "hidden", **lab}) + "\n")
                continue
            gray = d["rgb"].mean(axis=2)
            if float((gray >= 250).mean()) > rules.get("max_white_fraction", 1.0):
                stats["overexposed_dropped"] = stats.get("overexposed_dropped", 0) + 1
                fd.write(json.dumps({"file": f.name, "reason": "overexposed", **lab}) + "\n")
                continue
            brightness.append(float(gray.mean()))
            white = float((gray >= 250).mean())
            overexposed += int(white > 0.3)  # a third of the image pure white
            lab["brightness"], lab["white_fraction"] = round(float(gray.mean()), 1), round(white, 3)
            name = f"{f.stem.zfill(6)}.png"
            cv2.imwrite(str(out / "images" / name), cv2.cvtColor(d["rgb"], cv2.COLOR_RGB2BGR))
            depth_mm = np.clip(np.nan_to_num(d["depth"], posinf=0) * 1000, 0, 65535).astype(np.uint16)
            cv2.imwrite(str(out / "depth" / name), depth_mm)
            cv2.imwrite(str(out / "masks" / name), (d["segmap"] == 1).astype(np.uint8) * 255)
            fl.write(json.dumps({"image": f"images/{name}", **lab}) + "\n")
            stats["kept"] += 1
    stats["mean_brightness"] = round(float(np.mean(brightness)), 1) if brightness else None
    stats["overexposed"] = overexposed
    (out / "export_stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def load_labels(dataset: Path) -> list[dict]:
    return [json.loads(line) for line in (dataset / "labels.jsonl").read_text().splitlines() if line]


# ------------------------------------------------------------------ preview
def draw_labels(img: np.ndarray, lab: dict, mask: np.ndarray | None = None) -> np.ndarray:
    out = img.copy()
    if mask is not None:
        tint = out.copy()
        tint[mask > 0] = (0.5 * tint[mask > 0] + [0, 90, 0]).astype(np.uint8)
        out = tint
    x, y, w, h = map(int, lab["bbox_xywh"])
    cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 255), 2)
    for name, (u, v, vis) in zip(lab["keypoint_names"], lab["keypoints"], strict=True):
        col = (0, 0, 255) if name == "arrow_tip" else (255, 80, 0)
        cv2.circle(out, (int(u), int(v)), 4, col if vis else (160, 160, 160), -1 if vis else 1, cv2.LINE_AA)
    cv2.putText(
        out,
        f"{lab['distance_m']:.2f} m  tilt {lab['tilt_deg']:.0f}",
        (6, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def contact_sheet(dataset: Path, n: int = 16, cols: int = 4, seed: int = 0) -> np.ndarray:
    labels = load_labels(dataset)
    if not labels:
        raise SystemExit(f"{dataset}/labels.jsonl is empty: nothing to preview yet.")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(labels), size=min(n, len(labels)), replace=False)
    tiles = []
    for i in pick:
        lab = labels[i]
        img = cv2.imread(str(dataset / lab["image"]))
        mask_file = dataset / lab["image"].replace("images/", "masks/")
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE) if mask_file.exists() else None
        tiles.append(cv2.resize(draw_labels(img, lab, mask), (320, 240)))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r : r + cols]) for r in range(0, len(tiles), cols)]
    return np.vstack(rows)
