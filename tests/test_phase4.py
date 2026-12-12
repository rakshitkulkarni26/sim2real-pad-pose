"""Phase 4 tests: heatmaps, augmentation, keypoints -> pose, and a tiny training run (CPU)."""

import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")  # training extras: pip install -e ".[train]"

from padpose import kpdata, kpmodel, kptrain, targets  # noqa: E402
from padpose.scene_sampling import camera_pose, pad_to_camera, project  # noqa: E402
from padpose.synthview import default_K, pad_plane_from_px  # noqa: E402

PAD = {**targets.load_config("configs/pad_a4.yaml"), "print_scale": 1.0}
GEO = targets.PadGeometry.from_config(PAD)
TCFG = targets.load_config("configs/train.yaml")


def test_heatmap_roundtrip_is_subpixel():
    rng = np.random.default_rng(0)
    kps = np.c_[rng.uniform(10, 310, 9), rng.uniform(10, 230, 9), np.ones(9)].astype(np.float32)
    hm, w = kpdata.make_heatmaps(kps, (320, 240), 4, 2.0)
    assert hm.shape == (9, 60, 80) and w.sum() == 9
    dec = kpdata.decode_heatmaps(hm, 4)
    assert np.abs(dec[:, :2] - kps[:, :2]).max() < 0.5
    assert np.all(dec[:, 2] > 0.9)


def test_invisible_keypoints_get_no_blob_and_no_weight():
    kps = np.array([[100, 100, 1], [200, 120, 0]] + [[50, 50, 1]] * 7, np.float32)
    hm, w = kpdata.make_heatmaps(kps, (320, 240), 4, 2.0)
    assert w[1] == 0 and hm[1].max() == 0


def test_augmentation_moves_keypoints_with_the_image():
    """Draw a dot at every keypoint, augment, and find the dots again where the labels say."""
    img = np.full((240, 320, 3), 128, np.uint8)
    kps = np.array([[60 + 25 * i, 80 + 9 * i, 1] for i in range(9)], np.float32)
    for u, v, _ in kps:
        cv2.circle(img, (int(u), int(v)), 3, (255, 255, 255), -1)
    cfg = {**TCFG["augment"], "brightness": 0, "contrast": 0, "saturation": 0, "hue_deg": 0,
           "blur_prob": 0, "noise_std": 0, "jpeg_prob": 0}  # fmt: skip
    for seed in range(5):
        out, k2 = kpdata.augment(img, kps, np.random.default_rng(seed), cfg)
        for u, v, vis in k2:
            if vis:
                assert out[int(round(v)), int(round(u))].mean() > 200


def test_split_by_scene_keeps_scenes_together():
    labels = [{"scene": s} for s in range(50) for _ in range(4)]
    tr, va = kpdata.split_by_scene(labels, 0.1)
    assert len(va) == 20 and not {labels[i]["scene"] for i in tr} & {labels[i]["scene"] for i in va}


def _true_pose_keypoints():
    K = default_K((640, 480))
    M = camera_pose([0, 0, 0], 0.7, 30, 20, 10)
    R, t = pad_to_camera(M, np.eye(4))
    _, P3 = GEO.keypoints_3d()
    uv, _ = project(P3, K, R, t)
    return K, R, t, P3, uv


def test_pose_from_perfect_keypoints_is_exact():
    K, R, t, P3, uv = _true_pose_keypoints()
    res = kpmodel.pose_from_keypoints(np.c_[uv, np.ones(9)], P3, K, 0.25)
    rvec_gt, _ = cv2.Rodrigues(R)
    r, d = kpmodel.pose_errors(res[0], res[1], rvec_gt.ravel(), t)
    assert r < 0.01 and d < 1e-4


def test_pose_survives_one_wrong_keypoint():
    """An occluded keypoint predicted in a wrong place is detected and left out."""
    K, R, t, P3, uv = _true_pose_keypoints()
    kps = np.c_[uv, np.ones(9)]
    kps[3, :2] += [60, -40]
    rvec, tvec, used = kpmodel.pose_from_keypoints(kps, P3, K, 0.25)
    r, d = kpmodel.pose_errors(rvec, tvec, cv2.Rodrigues(R)[0].ravel(), t)
    assert not used[3] and r < 0.05 and d < 1e-3


def test_too_few_confident_keypoints_gives_no_pose():
    K, _, _, P3, uv = _true_pose_keypoints()
    kps = np.c_[uv, [0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]]
    assert kpmodel.pose_from_keypoints(kps, P3, K, 0.25) is None


def test_network_output_size():
    net = kpmodel.KeypointNet(pretrained=False).eval()
    with torch.no_grad():
        assert net(torch.zeros(1, 3, 240, 320)).shape == (1, 9, 60, 80)


@pytest.fixture(scope="module")
def tiny_synth(tmp_path_factory):
    """12 fake renders (warped pad texture) in the synthetic label format."""
    out = tmp_path_factory.mktemp("tiny")
    (out / "images").mkdir()
    sheet, ppm, centre = targets.render_pad_sheet(PAD, with_tags=False, px_per_mm=3)
    K = default_K((640, 480))
    names, P3 = GEO.keypoints_3d()
    lines = []
    for i in range(12):
        M = camera_pose([0, 0, 0], 0.5 + 0.03 * i, 5 * i % 40, 30 * i, 0)
        R, t = pad_to_camera(M, np.eye(4))
        H = K @ np.c_[R[:, 0], R[:, 1], t] @ pad_plane_from_px(ppm, centre)
        img = cv2.warpPerspective(sheet, H, (640, 480), borderValue=100)
        cv2.imwrite(str(out / "images" / f"{i}.png"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        uv, _ = project(P3, K, R, t)
        lines.append(json.dumps({
            "image": f"images/{i}.png", "rvec": cv2.Rodrigues(R)[0].ravel().tolist(), "tvec": t.tolist(),
            "K": K.tolist(), "keypoint_names": names, "keypoints": [[float(u), float(v), 1] for u, v in uv],
            "scene": i // 2, "tilt_deg": 5 * i % 40,
        }))  # fmt: skip
    (out / "labels.jsonl").write_text("\n".join(lines))
    return out


def test_tiny_training_and_evaluation_run_end_to_end(tiny_synth, tmp_path):
    cfg = json.loads(json.dumps(TCFG))
    cfg["synth"] = str(tiny_synth)
    cfg["input"] = {"width": 160, "height": 128}
    cfg["model"]["pretrained"] = False
    cfg["val_fraction"] = 0.2
    cfg["train"].update(epochs=3, batch_size=4, workers=0, amp=False)
    run = tmp_path / "run"
    res = kptrain.train(cfg, PAD, run)
    hist = res["history"]
    assert len(hist) == 3 and hist[-1]["train_loss"] < hist[0]["train_loss"]  # it learns something
    assert (run / "best.pt").exists() and (run / "curves.png").exists()
    groups, out = kptrain.evaluate(run, tiny_synth, PAD)
    assert groups["all"]["n"] == 12 and (out / "summary.json").exists()
    assert len(list((out / "overlays").glob("*.png"))) == 12
