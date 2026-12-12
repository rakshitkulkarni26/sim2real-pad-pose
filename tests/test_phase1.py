"""Phase 1 tests: every geometry fact is checked against an image with a known answer."""

import numpy as np
import pytest

from padpose import targets
from padpose.camera import Camera, calibrate
from padpose.synthview import board_plane_from_px, default_K, look_at, pad_plane_from_px, warp_plane
from padpose.tags import detect_tags, estimate_pose

CFG = {**targets.load_config("configs/pad.yaml"), "print_scale": 1.0}  # tests use the nominal sizes
GEO = targets.PadGeometry.from_config(CFG)
SIZE = (1280, 960)


@pytest.fixture(scope="module")
def sheet():
    return targets.render_pad_sheet(CFG)


def test_drawn_tags_are_where_the_geometry_says(sheet):
    """Detect tags on the flat printed sheet and compare corners with the 3D model.

    Catches the classic bugs: flipped y axis, wrong corner order, wrong scale.
    """
    img, ppm, (u0, v0) = sheet
    found = detect_tags(img, GEO.tag_family)
    assert sorted(found) == [0, 1, 2, 3]
    for tag_id, px in found.items():
        xyz = GEO.tag_corners_3d(tag_id)
        expected = np.c_[u0 + xyz[:, 0] / 1e-3 * ppm, v0 - xyz[:, 1] / 1e-3 * ppm]
        # the detector reports the outer black border corner, to within ~1 px
        assert np.abs(px - expected).max() < 1.5 * ppm / 10 + 1.0


def test_keypoints_sit_on_the_drawn_shapes(sheet):
    img, ppm, (u0, v0) = sheet
    for name, (x, y) in GEO.keypoints.items():
        u, v = u0 + x / 1e-3 * ppm, v0 - y / 1e-3 * ppm
        # just inside the shape (towards the pad centre) the paper must be black
        step = -2 * np.sign([u - u0, v - v0])
        if name == "arrow_tip":
            step = np.array([0, 3])
        uu, vv = int(round(u + step[0])), int(round(v + step[1]))
        assert img[vv, uu] < 128, f"{name} is not on a black shape"


@pytest.mark.parametrize("pos", [(0, 0, 0.6), (0, -0.4, 0.69), (0.5, 0.3, 0.8)])
def test_ground_truth_pose_recovers_the_true_camera(sheet, pos):
    img_sheet, ppm, centre = sheet
    cam = Camera(default_K(SIZE), np.zeros(5), SIZE)
    rvec, tvec = look_at(pos, (0, 0, 0), (0, 1, 0))
    img = warp_plane(
        img_sheet, pad_plane_from_px(ppm, centre), cam.K, rvec, tvec, SIZE, np.random.default_rng(1)
    )
    res = estimate_pose(img, cam, GEO)
    assert res["ok"]
    # Position error grows with distance (each pixel covers more metres further away), so
    # the limit is relative: within 1.5 % of the camera distance (about 1-1.5 cm here).
    # A fixed 1 cm was too strict: different OpenCV versions find tag corners a little
    # differently (sub-pixel), which moved one case to 1.1 cm.
    dist = np.linalg.norm(pos)
    assert np.linalg.norm(res["camera_position_m"] - np.array(pos)) < 0.015 * dist
    # keypoints projected with the estimated pose land within 2 px of the truth
    import cv2

    names, kp3 = GEO.keypoints_3d()
    true2d, _ = cv2.projectPoints(kp3, rvec, tvec, cam.K, cam.dist)
    est2d = np.array([res["keypoints_px"][n] for n in names])
    assert np.abs(est2d - true2d.reshape(-1, 2)).max() < 2.0


def test_too_few_tags_gives_no_pose():
    cam = Camera(default_K(SIZE), np.zeros(5), SIZE)
    blank = np.full((SIZE[1], SIZE[0], 3), 128, np.uint8)
    res = estimate_pose(blank, cam, GEO)
    assert not res["ok"] and "need" in res["reason"]


def test_calibration_recovers_known_focal_length():
    board = targets.charuco_board(CFG)
    c = CFG["calib_sheet"]
    ppm = 8
    board_img = board.generateImage(
        (c["squares"][0] * c["square_mm"] * ppm, c["squares"][1] * c["square_mm"] * ppm),
        marginSize=0,
        borderBits=1,
    )
    K = default_K(SIZE, fov_deg=60)
    centre = np.array([c["squares"][0] * c["square_mm"], c["squares"][1] * c["square_mm"]]) / 2e3
    rng = np.random.default_rng(0)
    imgs = []
    for _ in range(14):  # board seen from different sides, tilts and distances
        ang = rng.uniform(0, 2 * np.pi)
        tilt = rng.uniform(0.15, 0.6)
        d = rng.uniform(0.35, 0.5)
        pos = (
            centre[0] + d * np.sin(tilt) * np.cos(ang),
            centre[1] + d * np.sin(tilt) * np.sin(ang),
            -d * np.cos(tilt),
        )
        target = (centre[0] + rng.uniform(-0.03, 0.03), centre[1] + rng.uniform(-0.03, 0.03), 0)
        rvec, tvec = look_at(pos, target, (0, -1, 0))
        imgs.append(warp_plane(board_img, board_plane_from_px(ppm), K, rvec, tvec, SIZE, rng))
    cam, rep = calibrate(imgs, board)
    assert rep["used"] >= 10
    assert rep["rms_reprojection_px"] < 1.0
    assert abs(cam.K[0, 0] - K[0, 0]) / K[0, 0] < 0.02  # focal length within 2 %
    assert abs(cam.K[0, 2] - K[0, 2]) < 15 and abs(cam.K[1, 2] - K[1, 2]) < 15


def test_camera_rejects_other_image_size():
    cam = Camera(default_K(SIZE), np.zeros(5), SIZE)
    with pytest.raises(ValueError, match="landscape"):
        cam.check(np.zeros((1280, 960, 3), np.uint8))
