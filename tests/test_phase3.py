"""Phase 3 tests: the real test set builder, checked on fake photos with a known pose."""

import json

import cv2
import numpy as np

from padpose import realset, targets
from padpose.camera import Camera
from padpose.synthview import default_K, look_at, pad_plane_from_px, warp_plane
from padpose.tags import detect_tags

PAD = {**targets.load_config("configs/pad_a4.yaml"), "print_scale": 1.0}  # nominal sizes
GEO = targets.PadGeometry.from_config(PAD)
SIZE = (1280, 960)


def fake_photos(folder, poses):
    sheet, ppm, centre = targets.render_pad_sheet(PAD, px_per_mm=6)
    K = default_K(SIZE)
    folder.mkdir()
    truth = {}
    for i, (pos, target) in enumerate(poses):
        rvec, tvec = look_at(pos, target, (0, 1, 0))
        img = warp_plane(sheet, pad_plane_from_px(ppm, centre), K, rvec, tvec, SIZE, np.random.default_rng(i))
        cv2.imwrite(str(folder / f"p{i}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        truth[f"p{i}.jpg"] = (rvec.ravel(), tvec.ravel())
    return Camera(K, np.zeros(5), SIZE), truth


def test_build_paints_out_tags_and_keeps_exact_labels(tmp_path):
    poses = [
        ((0.05, -0.30, 0.55), (0, 0, 0)),
        ((-0.2, 0.1, 0.7), (0.02, 0, 0)),
        ((0.0, 0.0, 0.45), (0, 0, 0)),
    ]
    cam, truth = fake_photos(tmp_path / "photos", poses)
    stats = realset.build(tmp_path / "photos", cam, GEO, tmp_path / "out")
    assert stats["kept"] == 3 and stats["tags_still_visible"] == 0
    for line in (tmp_path / "out" / "labels.jsonl").read_text().splitlines():
        lab = json.loads(line)
        img = cv2.imread(str(tmp_path / "out" / lab["image"]))
        assert img.shape[:2] == (480, 640)
        assert detect_tags(img, GEO.tag_family) == {}  # nothing left for the model to cheat with
        rvec, tvec = truth[lab["source"]]
        assert np.linalg.norm(np.array(lab["tvec"]) - tvec) < 0.01 * np.linalg.norm(tvec)
        # keypoints are in 640x480 pixels: half of what the true pose gives at 1280x960
        _, P = GEO.keypoints_3d()
        uv, _ = cv2.projectPoints(P, rvec, tvec, cam.K, None)
        assert np.allclose(np.array(lab["keypoints"])[:, :2], uv.reshape(-1, 2) / 2, atol=1.5)
        # the pad itself is untouched: walk from the pad centre towards a square corner
        u, v = np.mean(np.array(lab["keypoints"])[:4, :2], axis=0)
        x, y = np.array(lab["keypoints"])[0, :2]
        assert img[int(v + 0.5 * (y - v)), int(u + 0.5 * (x - u))].mean() > 150  # white circle
        assert img[int(v + 0.9 * (y - v)), int(u + 0.9 * (x - u))].mean() < 100  # black square


def test_photos_without_tags_are_dropped_with_a_reason(tmp_path):
    (tmp_path / "photos").mkdir()
    cv2.imwrite(str(tmp_path / "photos" / "blank.jpg"), np.full((960, 1280, 3), 120, np.uint8))
    cam = Camera(default_K(SIZE), np.zeros(5), SIZE)
    stats = realset.build(tmp_path / "photos", cam, GEO, tmp_path / "out")
    assert stats["kept"] == 0 and stats["no_pose"] == 1
    assert "tag" in (tmp_path / "out" / "dropped.jsonl").read_text()


def test_coverage_flags_photos_outside_the_training_range():
    labs = [
        {"source": "a", "distance_m": 0.5, "tilt_deg": 20},
        {"source": "b", "distance_m": 1.4, "tilt_deg": 62},
    ]
    cov = realset.coverage(labs, targets.load_config("configs/render_a4.yaml"))
    assert cov["outside_distance"] == ["b"] and cov["outside_tilt"] == ["b"]
