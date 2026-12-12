"""The real test set (Phase 3): your phone photos turned into an exam for the model.

For every photo:

1. find the 4 AprilTags and compute the true pad pose (``tags.estimate_pose``);
2. remove the lens distortion and shrink to the model's input size (640 x 480), so a real
   photo has exactly the same kind of camera as a render (renders have no distortion);
3. paint out the tags: the model must find the pad from the pad itself, not from the tags.
   We check this by running the tag detector again: it must find nothing;
4. write the labels in the same format as the synthetic dataset.

Photos where the ground truth is not trustworthy (fewer than 2 tags, or tag corners that
do not fit the pose well) are dropped and listed with the reason. A noisy exam answer key
would make the model look worse (or better) than it is.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera, list_images, load_image
from .tags import detect_tags, estimate_pose
from .targets import PadGeometry


def scaled_K(K: np.ndarray, scale: float) -> np.ndarray:
    K2 = np.array(K, float).copy()
    K2[:2] *= scale
    return K2


def tag_mask(geo: PadGeometry, rvec, tvec, K, size, margin: float = 0.3) -> np.ndarray:
    """White where the 4 tags are (each enlarged by ``margin`` so no black border is left)."""
    W, H = size
    mask = np.zeros((H, W), np.uint8)
    for tag_id in geo.tag_centres:  # all 4, also tags that were not detected (e.g. partly outside)
        c = geo.tag_corners_3d(tag_id)
        centre = c.mean(axis=0)
        grown = centre + (c - centre) * (1 + margin)
        uv, _ = cv2.projectPoints(grown, rvec, tvec, K, None)
        cv2.fillPoly(mask, [np.round(uv.reshape(-1, 2)).astype(np.int32)], 255)
    return mask


def label_photo(res: dict, geo: PadGeometry, K: np.ndarray, size) -> dict:
    """Keypoints, box and pose for the undistorted, resized photo (same format as synth labels)."""
    W, H = size
    names, P = geo.keypoints_3d()
    uv, _ = cv2.projectPoints(P, res["rvec"], res["tvec"], K, None)
    uv = uv.reshape(-1, 2)
    # In real photos we cannot know whether a point is hidden behind something, only whether it
    # is inside the image. Occlusions in the test set are therefore described in the notes.
    kps = [[round(float(u), 2), round(float(v), 2), int(0 <= u < W and 0 <= v < H)] for u, v in uv]
    sq = uv[[names.index(n) for n in ("square_tl", "square_bl", "square_br", "square_tr")]]
    x0, y0 = np.clip(sq.min(0), 0, [W, H])
    x1, y1 = np.clip(sq.max(0), 0, [W, H])
    return {
        "rvec": np.round(res["rvec"], 6).tolist(),
        "tvec": np.round(res["tvec"], 6).tolist(),
        "K": np.round(K, 4).tolist(),
        "keypoint_names": names,
        "keypoints": kps,
        "bbox_xywh": [
            round(float(x0), 1),
            round(float(y0), 1),
            round(float(x1 - x0), 1),
            round(float(y1 - y0), 1),
        ],
        "distance_m": round(float(np.linalg.norm(res["tvec"])), 4),
        "tilt_deg": round(float(res["tilt_deg"]), 2),
        "tags_used": res["tags_used"],
        "gt_reprojection_px": round(float(res["reprojection_px_mean"]), 3),
    }


def build(
    images: Path,
    cam: Camera,
    geo: PadGeometry,
    out: Path,
    size: tuple[int, int] = (640, 480),
    max_reproj_px: float = 1.5,
    tag_margin: float = 0.3,
) -> dict:
    files = list_images(images)
    if not files:
        raise SystemExit(f"No photos in {images}.")
    scale = size[0] / cam.size[0]
    if abs(cam.size[1] * scale - size[1]) > 1:
        raise SystemExit(f"camera is {cam.size}, which does not shrink to {size} without stretching")
    # Undistorting bends the image edges inwards and leaves black corners. alpha=0 picks a new K
    # that zooms in just enough to hide them (a few %), so real photos never show black borders
    # the model has not seen in renders. The pose does not change; only K does (stored per image).
    K_new, _ = cv2.getOptimalNewCameraMatrix(cam.K, cam.dist, tuple(cam.size), 0)
    K_out = scaled_K(K_new, scale)
    for sub in ("images", "originals_check"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    stats = {"photos": len(files), "kept": 0, "no_pose": 0, "bad_ground_truth": 0, "tags_still_visible": 0}
    with open(out / "labels.jsonl", "w") as fl, open(out / "dropped.jsonl", "w") as fd:
        for f in files:
            img = load_image(f, cam.size[0])
            cam.check(img)
            res = estimate_pose(img, cam, geo)
            if not res["ok"]:
                stats["no_pose"] += 1
                fd.write(json.dumps({"file": f.name, "reason": res["reason"]}) + "\n")
                continue
            if res["reprojection_px_mean"] > max_reproj_px:
                stats["bad_ground_truth"] += 1
                fd.write(
                    json.dumps(
                        {
                            "file": f.name,
                            "reason": f"tag fit {res['reprojection_px_mean']:.2f} px > {max_reproj_px}",
                        }
                    )
                    + "\n"
                )
                continue
            # same pinhole camera as the renders: no distortion, 640 x 480, K scaled accordingly
            und = cv2.resize(
                cv2.undistort(img, cam.K, cam.dist, None, K_new), size, interpolation=cv2.INTER_AREA
            )
            mask = tag_mask(geo, res["rvec"], res["tvec"], K_out, size, tag_margin)
            clean = cv2.inpaint(und, mask, 5, cv2.INPAINT_TELEA)
            left = detect_tags(clean, geo.tag_family)
            if left:
                stats["tags_still_visible"] += 1
                fd.write(json.dumps({"file": f.name, "reason": f"tags {sorted(left)} still visible"}) + "\n")
                continue
            lab = label_photo(res, geo, K_out, size)
            name = f"{f.stem}.png"
            cv2.imwrite(str(out / "images" / name), clean)
            side = np.hstack([und, clean])  # before / after painting out the tags, for your eyes only
            cv2.imwrite(
                str(out / "originals_check" / f"{f.stem}.jpg"), cv2.resize(side, None, fx=0.5, fy=0.5)
            )
            fl.write(json.dumps({"image": f"images/{name}", "source": f.name, **lab}) + "\n")
            stats["kept"] += 1
    (out / "build_stats.json").write_text(json.dumps(stats, indent=1))
    return stats


def coverage(real_labels: list[dict], render_cfg: dict) -> dict:
    """How many exam photos lie outside what the model saw in training (distance, tilt)?"""
    d_lo, d_hi = render_cfg["camera"]["distance_m"]
    t_lo, t_hi = render_cfg["camera"]["tilt_deg"]
    out_d = [lab["source"] for lab in real_labels if not d_lo <= lab["distance_m"] <= d_hi]
    out_t = [lab["source"] for lab in real_labels if not t_lo <= lab["tilt_deg"] <= t_hi]
    return {
        "distance_range": [d_lo, d_hi],
        "tilt_range": [t_lo, t_hi],
        "outside_distance": out_d,
        "outside_tilt": out_t,
    }
