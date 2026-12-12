"""Phase 2 tests: scene sampling and label export, checked without Blender.

A tiny stand-in "renderer" (a perspective warp of the flat sheet) writes .hdf5 files
in BlenderProc's format. If the export recovers the pose we put in, the label maths
is right; the real Blender renders then only have to pass the same self-check.
"""

import json

import cv2
import h5py
import numpy as np
import pytest

from padpose import synth, targets
from padpose.scene_sampling import camera_pose, pad_to_camera, project, sample_scene
from padpose.synthview import default_K, pad_plane_from_px

PAD = {**targets.load_config("configs/pad.yaml"), "print_scale": 1.0}  # tests use the nominal sizes
RENDER = targets.load_config("configs/render.yaml")
GEO = targets.PadGeometry.from_config(PAD)
SHEET_M = [0.420, 0.297]
W, H = 640, 480
K = default_K((W, H))


def test_camera_pose_looks_at_target_from_requested_distance_and_tilt():
    target = np.array([0.1, -0.2, 0.0])
    for dist, tilt, az, roll in [(0.5, 0, 0, 0), (1.2, 40, 123, 30), (0.8, 55, 300, -170)]:
        M = camera_pose(target, dist, tilt, az, roll)
        C, R_c2w = M[:3, 3], M[:3, :3]
        assert np.isclose(np.linalg.norm(C - target), dist)
        optical_axis = R_c2w[:, 2]  # camera z in world
        assert np.isclose(np.degrees(np.arccos(-optical_axis[2])), tilt, atol=1e-6)
        assert np.allclose(R_c2w.T @ R_c2w, np.eye(3))  # a real rotation
        assert np.isclose(np.linalg.det(R_c2w), 1.0)
        # the target lands in the image centre
        uv, z = project(target[None], K, R_c2w.T, -R_c2w.T @ C)
        assert z[0] > 0 and np.allclose(uv[0], K[:2, 2], atol=1e-6)


def test_opencv_to_blender_camera_convention():
    """BlenderProc expects cameras looking down their -z with y up; OpenCV looks down +z with y down.

    render_pads.py converts with change_source_coordinate_frame(..., ["X", "-Y", "-Z"]),
    which is the same as flipping the camera's y and z axes.
    """
    M_cv = camera_pose([0, 0, 0], 1.0, 30, 45, 10)
    M_blender = M_cv @ np.diag([1, -1, -1, 1])
    assert np.allclose(-M_blender[:3, 2], M_cv[:3, 2])  # same viewing direction
    assert np.allclose(M_blender[:3, 3], M_cv[:3, 3])  # same position


def test_scene_sampling_is_reproducible_and_in_range():
    a = sample_scene(np.random.default_rng([0, 7]), RENDER)
    b = sample_scene(np.random.default_rng([0, 7]), RENDER)
    assert json.dumps(a) == json.dumps(b)  # scene i is always the same scene
    lo, hi = RENDER["camera"]["distance_m"]
    for i in range(50):
        s = sample_scene(np.random.default_rng([0, i]), RENDER)
        assert len(s["views"]) == RENDER["views_per_scene"]
        for v in s["views"]:
            assert lo <= v["distance_m"] <= hi
            assert np.asarray(v["cam2world_cv"])[2, 3] > 0  # camera above the ground


def fake_render(meta: dict, sheet, ppm, centre, hide_box=None):
    """Warp the flat texture into the camera: RGB, depth and segmentation like BlenderProc."""
    R, t = pad_to_camera(np.array(meta["cam2world_cv"]), np.array(meta["pad2world"]))
    Hm = K @ np.c_[R[:, 0], R[:, 1], t] @ pad_plane_from_px(ppm, centre)
    gray = cv2.warpPerspective(sheet, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=90)
    seg = cv2.warpPerspective(np.ones_like(sheet), Hm, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
    if hide_box is not None:  # a "distractor" in front of part of the pad
        x0, y0, x1, y1 = hide_box
        gray[y0:y1, x0:x1] = 30
        seg[y0:y1, x0:x1] = 0
    depth = np.full((H, W), np.linalg.norm(t), np.float32)
    return np.dstack([gray] * 3), depth, seg.astype(np.int32)


def write_like_blenderproc(path, rgb, depth, seg, meta):
    with h5py.File(path, "w") as f:
        f.create_dataset("colors", data=rgb)
        f.create_dataset("depth", data=depth)
        f.create_dataset("category_id_segmaps", data=seg)
        f.create_dataset("meta", data=np.bytes_(json.dumps(meta)))


@pytest.fixture(scope="module")
def fake_dataset(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("synth")
    (tmp / "hdf5").mkdir()
    sheet, ppm, centre = targets.render_pad_sheet(PAD, with_tags=False, px_per_mm=4)
    metas = []
    for i in range(6):
        scene = sample_scene(np.random.default_rng([1, i]), RENDER)
        v = scene["views"][0]
        meta = {
            "scene": i, "view": 0, "K": K.tolist(), "width": W, "height": H,
            "cam2world_cv": v["cam2world_cv"], "pad2world": scene["pad2world"],
            "distance_m": v["distance_m"], "tilt_deg": v["tilt_deg"], "ground": "procedural",
            "n_distractors": 0,
        }  # fmt: skip
        hide = (0, 0, W, H // 2 + 40) if i == 5 else None  # view 5: pad mostly hidden
        write_like_blenderproc(tmp / "hdf5" / f"{i}.hdf5", *fake_render(meta, sheet, ppm, centre, hide), meta)
        metas.append(meta)
    stats = synth.export(tmp / "hdf5", tmp / "dataset", PAD, RENDER, SHEET_M)
    return tmp / "dataset", stats, metas


def test_export_keypoints_match_the_rendered_image(fake_dataset):
    """Every visible keypoint must sit on the matching black/white edge in the image."""
    dataset, stats, metas = fake_dataset
    assert stats["failed_self_check"] == 0
    labels = synth.load_labels(dataset)
    assert len(labels) >= 3
    for lab in labels:
        img = cv2.imread(str(dataset / lab["image"]), cv2.IMREAD_GRAYSCALE)
        names = lab["keypoint_names"]
        u, v, vis = lab["keypoints"][names.index("arrow_tip")]
        if vis:  # the arrow tip is black, its surrounding is white: check a small patch is mixed
            patch = img[int(v) - 3 : int(v) + 4, int(u) - 3 : int(u) + 4]
            assert patch.min() < 100 and patch.max() > 150
        # the pose in the label reprojects to the labelled keypoints
        _, P = GEO.keypoints_3d()
        uv, _ = cv2.projectPoints(P, np.array(lab["rvec"]), np.array(lab["tvec"]), K, None)
        assert np.allclose(uv.reshape(-1, 2), np.array(lab["keypoints"])[:, :2], atol=0.02)


def test_export_drops_hidden_pads_and_writes_all_files(fake_dataset):
    dataset, stats, _ = fake_dataset
    assert stats["rendered"] == 6
    assert stats["kept"] + stats["too_hidden"] == 6
    for lab in synth.load_labels(dataset):
        for sub in ("images", "depth", "masks"):
            assert (dataset / lab["image"].replace("images/", f"{sub}/")).exists()


def test_self_check_catches_labels_that_disagree_with_the_render():
    """If the labels' poses do not match what Blender drew (wrong convention, wrong pad
    rotation, ...), the projected sheet and the rendered mask stop overlapping: export refuses it."""
    sheet, ppm, centre = targets.render_pad_sheet(PAD, with_tags=False, px_per_mm=4)
    M = np.array(camera_pose([0, 0, 0], 0.9, 25, 40, 0))
    meta = {
        "K": K.tolist(),
        "width": W,
        "height": H,
        "cam2world_cv": M.tolist(),
        "pad2world": np.eye(4).tolist(),
    }
    rgb, depth, seg = fake_render(meta, sheet, ppm, centre)
    wrong = dict(meta, pad2world=_yaw(np.radians(90)).tolist())  # labels say: pad turned by 90 deg
    lab_ok = synth.label_view(meta, seg, GEO, SHEET_M)
    lab_bad = synth.label_view(wrong, seg, GEO, SHEET_M)
    assert lab_ok["sheet_iou"] > 0.97
    assert lab_bad["sheet_iou"] < RENDER["export"]["min_sheet_iou"]


def _yaw(a):
    M = np.eye(4)
    M[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return M


def test_prepare_writes_texture_without_tags(tmp_path):
    cfg = dict(RENDER, camera_file=str(tmp_path / "missing.yaml"))
    st = synth.prepare(PAD, cfg, tmp_path / "setup")
    tex = cv2.imread(st["texture"], cv2.IMREAD_GRAYSCALE)
    assert tex.shape == (round(297 * 4), round(420 * 4))
    from padpose.tags import detect_tags

    assert detect_tags(tex, GEO.tag_family) == {}  # no tags for the model to cheat with
    assert np.allclose(st["sheet_m"], SHEET_M)


def test_self_check_catches_an_empty_mask(tmp_path):
    """Blender once rendered every object with index 0, so the mask was empty. Export must flag
    that as a failed self-check, not quietly drop the views as 'pad hidden'."""
    sheet, ppm, centre = targets.render_pad_sheet(PAD, with_tags=False, px_per_mm=4)
    M = np.array(camera_pose([0, 0, 0], 0.9, 25, 40, 0))
    meta = {
        "K": K.tolist(),
        "width": W,
        "height": H,
        "cam2world_cv": M.tolist(),
        "pad2world": np.eye(4).tolist(),
    }
    rgb, depth, seg = fake_render(meta, sheet, ppm, centre)
    (tmp_path / "hdf5").mkdir()
    far = np.full_like(depth, 50.0)  # nothing in front of the pad
    write_like_blenderproc(tmp_path / "hdf5" / "0.hdf5", rgb, far, np.zeros_like(seg), meta)
    # same empty mask, but a box stands on the pad (depth 10 cm in front): honestly hidden, not a bug
    write_like_blenderproc(
        tmp_path / "hdf5" / "1.hdf5", rgb, np.full_like(depth, 0.1), np.zeros_like(seg), meta
    )
    stats = synth.export(tmp_path / "hdf5", tmp_path / "dataset", PAD, RENDER, SHEET_M)
    assert stats["failed_self_check"] == 1 and stats["too_hidden"] == 1 and stats["kept"] == 0
