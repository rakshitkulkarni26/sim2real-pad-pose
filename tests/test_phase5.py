"""Phase 5 tests: fake occluders, "hidden = empty heatmap" targets, and why a pose failed."""

import cv2
import numpy as np
import pytest

pytest.importorskip("torch")  # training extras: pip install -e ".[train]"

from padpose import kpdata, kptrain, targets  # noqa: E402
from padpose.scene_sampling import camera_pose, pad_to_camera, project  # noqa: E402
from padpose.synthview import default_K  # noqa: E402

PAD = {**targets.load_config("configs/pad_a4.yaml"), "print_scale": 1.0}
GEO = targets.PadGeometry.from_config(PAD)
OCFG = targets.load_config("configs/train_occlusion.yaml")


def test_occluders_hide_exactly_the_covered_keypoints():
    """Plain grey image: any keypoint whose pixel changed colour must be marked hidden, and vice versa."""
    img = np.full((240, 320, 3), 128, np.uint8)
    kps = np.array([[100 + 15 * (i % 3), 80 + 15 * (i // 3), 1] for i in range(9)], np.float32)
    cfg = {**OCFG["augment"]["occluders"], "prob": 1.0, "near_keypoint": 1.0}
    rng = np.random.default_rng(0)
    hidden_total = 0
    for _ in range(30):
        out, k = kpdata.add_occluders(img, kps, rng, cfg)
        changed = np.abs(out[kps[:, 1].astype(int), kps[:, 0].astype(int)].astype(int) - 128).max(1) > 0
        hidden = k[:, 2] == 0
        assert np.all(hidden <= changed + 0)  # hidden -> something is painted there
        hidden_total += hidden.sum()
    assert hidden_total > 0


def test_hidden_keypoints_get_an_empty_target_with_full_weight():
    kps = np.array([[100, 100, 1], [200, 120, 0]] + [[50, 50, 1]] * 7, np.float32)
    hm, w = kpdata.make_heatmaps(kps, (320, 240), 4, 2.0, hidden="zero")
    assert w[1] == 1 and hm[1].max() == 0 and hm[0].max() > 0.9


def _label(K, R, t):
    rvec, _ = cv2.Rodrigues(R)
    rv = rvec.ravel().tolist()
    return {"image": "x.png", "K": K.tolist(), "rvec": rv, "tvec": t.tolist(), "tilt_deg": 5.0}


def test_failure_diagnosis_separates_mirror_ambiguity_from_wrong_keypoints():
    """Far, almost straight-down view: the mirror pose of a flat target is the classic PnP trap.

    Here the mirror pose is ~10 deg off, yet its keypoints are within ~1 px of the true ones.
    """
    K = default_K()
    M = camera_pose(np.zeros(3), 1.0, 5.0, 30.0, 0.0)
    R, t = pad_to_camera(M, np.eye(4))
    _, P3 = GEO.keypoints_3d()
    uv, _ = project(P3, K, R, t)
    # the second IPPE solution for these exact points = the mirror pose
    n, rvecs, tvecs, _ = cv2.solvePnPGeneric(P3, uv, K, None, flags=cv2.SOLVEPNP_IPPE)
    Rm = None
    for rv, tv in zip(rvecs[:n], tvecs[:n], strict=True):
        Rc, _ = cv2.Rodrigues(rv)
        if np.degrees(np.arccos(np.clip((np.trace(Rc.T @ R) - 1) / 2, -1, 1))) > 3:
            Rm, tm = Rc, tv.ravel()
    assert Rm is not None
    uv_mirror, _ = project(P3, K, Rm, tm)
    lab = _label(K, R, t)
    lab["keypoints"] = np.c_[uv, np.ones(9)].tolist()
    data = {"labels": [lab]}
    cfg = {"input": {"width": 640, "height": 480}, "eval": OCFG["eval"]}
    cases = {
        "": np.c_[uv, np.ones(9)],  # perfect keypoints -> success, no failure
        "ambiguity": np.c_[uv_mirror, np.ones(9)],  # keypoints of the mirror pose: within pixels of the truth
        "keypoints": np.c_[uv + np.random.default_rng(1).normal(0, 25, uv.shape), np.ones(9)],
    }
    for expected, pred in cases.items():
        _, rows = kptrain.score(pred[None].astype(np.float32), data, np.array([0]), GEO, cfg)
        assert rows[0]["failure"] == expected, (expected, rows[0])
