"""Phase 7 tests: ONNX export, calibrating the video mode, frame -> exam-image geometry, video run."""

import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")  # training extras: pip install -e ".[train]"
pytest.importorskip("onnxruntime")  # deployment extras: pip install -e ".[deploy]"

from padpose import deploy, targets  # noqa: E402
from padpose.camera import Camera  # noqa: E402
from padpose.kpmodel import KeypointNet  # noqa: E402
from padpose.synthview import board_plane_from_px, default_K, look_at, warp_plane  # noqa: E402

PAD = {**targets.load_config("configs/pad_a4.yaml"), "print_scale": 1.0}
GEO = targets.PadGeometry.from_config(PAD)
VSIZE = (1280, 720)  # a 16:9 video frame


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """An untrained model saved like a real run (weights are random: geometry and plumbing only)."""
    run = tmp_path_factory.mktemp("run")
    cfg = targets.load_config("configs/train.yaml")
    torch.manual_seed(0)
    torch.save({"model": KeypointNet(pretrained=False).state_dict(), "cfg": cfg}, run / "best.pt")
    return run


def test_onnx_export_gives_the_same_keypoints(run_dir):
    r = deploy.export_onnx(run_dir)
    assert (run_dir / "model.onnx").exists()
    assert r["max_heatmap_difference"] < 1e-3 and r["max_keypoint_difference_px"] < 0.01


def _write_video(path, frames, fps=30):
    h, w = frames[0].shape[:2]
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        wr.write(f)
    wr.release()


def test_video_calibration_recovers_a_known_camera(tmp_path):
    """A 16:9 clip of the board (camera moving around it) must give back the K it was made with."""
    board = targets.charuco_board(PAD)
    c = PAD["calib_sheet"]
    ppm = 8
    board_img = board.generateImage(
        (c["squares"][0] * c["square_mm"] * ppm, c["squares"][1] * c["square_mm"] * ppm),
        marginSize=0,
        borderBits=1,
    )
    K = default_K(VSIZE, fov_deg=62)
    centre = np.array([c["squares"][0] * c["square_mm"], c["squares"][1] * c["square_mm"]]) / 2e3
    rng = np.random.default_rng(1)
    frames = []
    for k in range(60):
        ang = 2 * np.pi * k / 60
        tilt, d = 0.2 + 0.35 * (k % 7) / 6, 0.38 + 0.1 * (k % 5) / 4
        pos = (
            centre[0] + d * np.sin(tilt) * np.cos(ang),
            centre[1] + d * np.sin(tilt) * np.sin(ang),
            -d * np.cos(tilt),
        )
        target = (centre[0] + 0.04 * np.cos(3 * ang), centre[1] + 0.03 * np.sin(2 * ang), 0)
        rvec, tvec = look_at(pos, target, (0, -1, 0))
        frames.append(warp_plane(board_img, board_plane_from_px(ppm), K, rvec, tvec, VSIZE, rng))
    _write_video(tmp_path / "calib.mp4", frames)
    cam, rep, used = deploy.calibrate_video(tmp_path / "calib.mp4", board, long_side=VSIZE[0])
    assert cam.size == VSIZE and len(used) >= 15
    assert abs(cam.K[0, 0] - K[0, 0]) / K[0, 0] < 0.02
    assert abs(cam.K[0, 2] - K[0, 2]) < 15 and abs(cam.K[1, 2] - K[1, 2]) < 15


def test_frame_to_exam_image_keeps_the_geometry(run_dir):
    """Dots drawn where a distorted 16:9 camera sees the keypoints must land, after undistort + crop +
    resize, exactly where the estimator's K says they are in the 640 x 480 image."""
    K = default_K(VSIZE, fov_deg=62)
    dist = np.array([0.12, -0.25, 0.0, 0.0, 0.0])
    cam = Camera(K, dist, VSIZE)
    est = deploy.PoseEstimator(run_dir, cam, GEO, "torch", "cpu")
    rvec, tvec = look_at((0.1, -0.3, 0.55), (0, 0, 0), (0, 1, 0))
    uv, _ = cv2.projectPoints(est.P3, rvec, tvec, K, dist)
    frame = np.zeros((VSIZE[1], VSIZE[0], 3), np.uint8)
    for u, v in uv.reshape(-1, 2):
        cv2.circle(frame, (round(u * 16), round(v * 16)), 6 * 16, (255, 255, 255), -1, cv2.LINE_AA, shift=4)
    img = cv2.cvtColor(est.prepare(frame), cv2.COLOR_BGR2GRAY).astype(float)
    expected, _ = cv2.projectPoints(est.P3, rvec, tvec, est.K, None)
    for u, v in expected.reshape(-1, 2):
        x0, y0 = int(u) - 8, int(v) - 8
        patch = img[y0 : y0 + 17, x0 : x0 + 17]
        ys, xs = np.mgrid[0:17, 0:17]
        cu, cv_ = (patch * xs).sum() / patch.sum() + x0, (patch * ys).sum() / patch.sum() + y0
        assert np.hypot(cu - u, cv_ - v) < 0.7  # sub-pixel: the K bookkeeping is right


def test_video_run_writes_mp4_gif_and_csv(run_dir, tmp_path):
    cam = Camera(default_K(VSIZE, 62), np.zeros(5), VSIZE)
    est = deploy.PoseEstimator(
        run_dir, cam, GEO, "onnx" if (run_dir / "model.onnx").exists() else "torch", "cpu"
    )
    rng = np.random.default_rng(0)
    _write_video(
        tmp_path / "clip.mp4", [rng.integers(0, 255, (VSIZE[1], VSIZE[0], 3), np.uint8) for _ in range(12)]
    )
    s = deploy.run_video(est, GEO, tmp_path / "clip.mp4", tmp_path / "out", gif_seconds=1)
    for f in ("demo.mp4", "demo.gif", "frames.csv", "summary.json"):
        assert (tmp_path / "out" / f).exists()
    assert s["frames"] == 12 and json.loads((tmp_path / "out" / "summary.json").read_text())["frames"] == 12
