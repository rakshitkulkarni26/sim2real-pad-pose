"""Phase 7: from a trained model to a fast pose estimator that runs on video.

- ``export_onnx``      the network as ONNX, the standard format for deployment (ONNX Runtime, TensorRT)
- ``calibrate_video``  the phone's *video* mode has its own K: calibrate it from a clip of the board
- ``PoseEstimator``    one frame in -> keypoints + pose out, the same steps as the real exam
- ``benchmark``        milliseconds per step, PyTorch (GPU / CPU) vs ONNX Runtime (CPU)
- ``run_video``        draw the result on every frame, write an MP4, a GIF and a per-frame CSV

Every frame goes through exactly the steps the exam photos went through:
undistort (alpha = 0, no black corners) -> centre crop to 4:3 -> 640 x 480 -> network at 320 x 240
-> keypoints back to 640 x 480 -> PnP with the K of that image.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera, calibrate, coverage_image
from .kpdata import decode_heatmaps
from .kpmodel import pose_errors, pose_from_keypoints
from .realset import tag_mask
from .tags import estimate_pose
from .targets import PadGeometry

EXAM_SIZE = (640, 480)  # the real exam images (and the renders) are 640 x 480


# ------------------------------------------------------------------ ONNX
def export_onnx(run_dir: Path) -> dict:
    """Save best.pt as model.onnx and check that both give the same heatmaps and keypoints."""
    import onnxruntime as ort
    import torch

    from .kptrain import load_model

    model, cfg, _ = load_model(run_dir, torch.device("cpu"))
    model.eval()
    w, h = cfg["input"]["width"], cfg["input"]["height"]
    x = torch.rand(1, 3, h, w)
    out = run_dir / "model.onnx"
    batch = torch.export.Dim("batch", min=1, max=64)
    torch.onnx.export(
        model,
        (x,),
        out,
        input_names=["image"],
        output_names=["heatmaps"],
        dynamic_shapes=({0: batch},),
        opset_version=18,
        dynamo=True,
        external_data=False,  # one self-contained file (weights inside), easy to copy to a robot
        verbose=False,
    )
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    xs = torch.rand(4, 3, h, w)  # a batch of 4 also checks the dynamic batch size
    with torch.no_grad():
        ref = model(xs).numpy()
    got = sess.run(None, {"image": xs.numpy()})[0]
    stride = cfg["heatmap"]["stride"]
    kp_diff = max(
        float(np.abs(decode_heatmaps(a, stride)[:, :2] - decode_heatmaps(b, stride)[:, :2]).max())
        for a, b in zip(ref, got, strict=True)
    )
    report = {
        "file": str(out),
        "size_mb": round(out.stat().st_size / 1e6, 1),
        "input": f"image (batch, 3, {h}, {w}) float RGB 0..1",
        "output": f"heatmaps (batch, 9, {h // stride}, {w // stride})",
        "max_heatmap_difference": float(np.abs(ref - got).max()),
        "max_keypoint_difference_px": kp_diff,
    }
    (run_dir / "onnx_check.json").write_text(json.dumps(report, indent=2))
    return report


class _Backend:
    """Heatmaps for a batch of 320x240 BGR images, from PyTorch or ONNX Runtime."""

    def __init__(self, run_dir: Path, kind: str = "torch", device: str = "auto"):
        import torch

        from .kptrain import load_model

        dev = None if device == "auto" else torch.device(device)
        model, self.cfg, self.dev = load_model(run_dir, dev)
        self.kind = kind
        if kind == "torch":
            self.model = model.eval()
        elif kind == "onnx":
            import onnxruntime as ort

            path = run_dir / "model.onnx"
            if not path.exists():
                raise SystemExit(f"{path} not found: run  padpose export --run {run_dir}  first")
            self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        else:
            raise ValueError(kind)

    def __call__(self, imgs_bgr: np.ndarray) -> np.ndarray:
        x = np.ascontiguousarray(imgs_bgr[..., ::-1].transpose(0, 3, 1, 2), np.float32) / 255.0
        if self.kind == "onnx":
            return self.sess.run(None, {"image": x})[0]
        import torch

        with torch.no_grad():
            y = self.model(torch.from_numpy(x).to(self.dev))
            return y.float().cpu().numpy()  # .cpu() waits for the GPU, so timing is honest


# ------------------------------------------------------------------ the camera for video
def _sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def read_frames(video: Path, long_side: int | None = None, step: int = 1):
    """Yield (index, frame) from a video (upright, as the phone shows it), longer side resized to
    ``long_side`` (keeps the aspect ratio; works for landscape and portrait clips)."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            if long_side and max(frame.shape[:2]) != long_side:
                f = long_side / max(frame.shape[:2])
                size = (round(frame.shape[1] * f), round(frame.shape[0] * f))
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            yield i, frame
        i += 1
    cap.release()


def video_info(video: Path) -> dict:
    cap = cv2.VideoCapture(str(video))
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)) or 30.0,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info


def calibrate_video(video: Path, board, long_side: int = 1280, n_bins: int = 40, min_corners: int = 12):
    """Calibrate the video mode: split the clip into n_bins time slices, keep the sharpest
    frame with enough board corners from each slice (moving phone = motion blur)."""
    info = video_info(video)
    best: dict[int, tuple[float, np.ndarray]] = {}
    total = max(info["frames"], 1)
    from .camera import detect_charuco

    for i, frame in read_frames(video, long_side, step=2):
        b = min(n_bins - 1, i * n_bins // total)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        s = _sharpness(gray)
        if b in best and best[b][0] >= s:
            continue
        _, ids = detect_charuco(gray, board)
        if ids is not None and len(ids) >= min_corners:
            best[b] = (s, frame)
    frames = [f for _, f in (best[k] for k in sorted(best))]
    if len(frames) < 8:
        raise SystemExit(f"only {len(frames)} usable board frames; film the board slowly, 15-30 s")
    cam, rep = calibrate(frames, board, min_corners=min_corners)
    rep["video"] = info
    return cam, rep, frames


# ------------------------------------------------------------------ one frame -> pose
class PoseEstimator:
    """inpaint_tags: if the printed pad still has its AprilTags, find them in every frame, keep the
    pose they give as the true pose (answer key), and paint them out before the network sees the
    frame - exactly as for the real exam photos. Not part of the timed pipeline."""

    def __init__(
        self,
        run_dir: Path,
        camera: Camera,
        geo: PadGeometry,
        backend: str = "torch",
        device="auto",
        inpaint_tags: bool = False,
        max_tag_err_px: float = 1.5,
    ):
        self.net = _Backend(run_dir, backend, device)
        self.geo, self.inpaint_tags, self.max_tag_err_px = geo, inpaint_tags, max_tag_err_px
        cfg = self.net.cfg
        self.in_size = (cfg["input"]["width"], cfg["input"]["height"])
        self.stride = cfg["heatmap"]["stride"]
        self.min_conf = cfg["eval"]["min_confidence"]
        _, self.P3 = geo.keypoints_3d()
        self.cam = camera
        W, H = camera.size
        # same undistortion as the exam: alpha = 0 zooms in just enough to hide black corners
        K_new, _ = cv2.getOptimalNewCameraMatrix(camera.K, camera.dist, (W, H), 0)
        self.K_und = K_new  # K of the whole undistorted frame
        self.maps = cv2.initUndistortRectifyMap(camera.K, camera.dist, None, K_new, (W, H), cv2.CV_16SC2)
        # centre crop to 4:3 (video is 16:9), then scale to 640 x 480
        cw, ch = (round(H * 4 / 3), H) if W / H > 4 / 3 else (W, round(W * 3 / 4))
        self.crop = ((W - cw) // 2, (H - ch) // 2, cw, ch)
        s = EXAM_SIZE[0] / cw
        K = K_new.copy()
        K[0, 2] -= self.crop[0]
        K[1, 2] -= self.crop[1]
        K[:2] *= s
        self.K = K

    def prepare(self, frame: np.ndarray, keep_crop: bool = False):
        """Camera frame (camera.size) -> the 640 x 480 image the exam would have used."""
        if (frame.shape[1], frame.shape[0]) != tuple(self.cam.size):
            frame = cv2.resize(frame, tuple(self.cam.size), interpolation=cv2.INTER_AREA)
        und = cv2.remap(frame, *self.maps, cv2.INTER_LINEAR)
        x, y, w, h = self.crop
        crop = und[y : y + h, x : x + w]
        img = cv2.resize(crop, EXAM_SIZE, interpolation=cv2.INTER_AREA)
        return (img, und) if keep_crop else img

    def answer_key(self, img: np.ndarray, und: np.ndarray):
        """True pose from the tags and the 640 x 480 image with the tags painted out.

        The tags are searched in the whole undistorted frame, not only in the 4:3 crop, so tags at
        or beyond the crop's edge still give the pose (and are still painted out)."""
        cam = Camera(self.K_und, np.zeros(5), (und.shape[1], und.shape[0]))
        gt = estimate_pose(und, cam, self.geo)
        x0, y0, cw, _ = self.crop
        s = EXAM_SIZE[0] / cw
        if gt["ok"]:
            mask = tag_mask(self.geo, gt["rvec"], gt["tvec"], self.K, EXAM_SIZE)
        else:  # pose unknown: still paint out whatever tags were seen
            mask = np.zeros(EXAM_SIZE[::-1], np.uint8)
            for c in gt.get("tags", {}).values():
                m = c.mean(0)
                c = (m + (c - m) * 1.3 - (x0, y0)) * s
                cv2.fillPoly(mask, [np.round(c).astype(np.int32)], 255)
        clean = cv2.inpaint(img, mask, 5, cv2.INPAINT_TELEA) if mask.any() else img
        if gt["ok"] and gt["reprojection_px_mean"] <= self.max_tag_err_px:
            return clean, {"rvec": gt["rvec"], "tvec": gt["tvec"], "fit_px": gt["reprojection_px_mean"]}
        return clean, None

    def __call__(self, frame: np.ndarray) -> dict:
        truth, prep_ms = None, 0.0
        if self.inpaint_tags:  # answer key + painting out the tags: not timed, not part of deployment
            tp = time.perf_counter()
            img, crop = self.prepare(frame, keep_crop=True)
            prep_ms = (time.perf_counter() - tp) * 1e3
            img, truth = self.answer_key(img, crop)
        t0 = time.perf_counter()
        if not self.inpaint_tags:
            img = self.prepare(frame)
        small = cv2.resize(img, self.in_size, interpolation=cv2.INTER_AREA)
        t1 = time.perf_counter()
        hm = self.net(small[None])[0]
        t2 = time.perf_counter()
        kps = decode_heatmaps(hm, self.stride)
        kps[:, :2] *= EXAM_SIZE[0] / self.in_size[0]
        res = pose_from_keypoints(kps, self.P3, self.K, self.min_conf)
        t3 = time.perf_counter()
        out = {
            "truth": truth,
            "image": img,
            "kps": kps,
            "ok": res is not None,
            "ms": {"prepare": (t1 - t0) * 1e3 + prep_ms, "network": (t2 - t1) * 1e3, "pose": (t3 - t2) * 1e3},
        }
        if res is not None:
            rvec, tvec, used = res
            R, _ = cv2.Rodrigues(rvec)
            out.update(
                rvec=rvec,
                tvec=tvec,
                used=used,
                distance_m=float(np.linalg.norm(tvec)),
                tilt_deg=float(np.degrees(np.arccos(min(1.0, abs(R[2, 2]))))),
            )
            if truth is not None:
                r, t = pose_errors(rvec.ravel(), tvec.ravel(), truth["rvec"], truth["tvec"])
                d = float(np.linalg.norm(truth["tvec"]))
                out.update(rot_err_deg=r, trans_err_m=t, success=int(r <= 5 and t <= 0.05 * d))
        return out


# ------------------------------------------------------------------ speed
def benchmark(run_dir: Path, camera: Camera, geo: PadGeometry, frame: np.ndarray, n: int = 100) -> dict:
    """Median milliseconds per frame (batch 1, as on a robot), each backend that is available."""
    import torch

    setups = [("PyTorch GPU", "torch", "cuda")] if torch.cuda.is_available() else []
    setups += [("PyTorch CPU", "torch", "cpu")]
    if (run_dir / "model.onnx").exists():
        setups += [("ONNX Runtime CPU", "onnx", "cpu")]
    results = {}
    for name, kind, dev in setups:
        est = PoseEstimator(run_dir, camera, geo, kind, dev)
        for _ in range(10):  # warm-up: first calls allocate memory and pick algorithms
            est(frame)
        rows = [est(frame)["ms"] for _ in range(n)]
        med = {k: float(np.median([r[k] for r in rows])) for k in rows[0]}
        total = float(np.median([sum(r.values()) for r in rows]))
        results[name] = {
            **{f"{k}_ms": round(v, 2) for k, v in med.items()},
            "total_ms": round(total, 2),
            "fps": round(1000 / total, 1),
        }
    results["_info"] = {
        "frames": n,
        "batch": 1,
        "cpu_threads": torch.get_num_threads(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (run_dir / "benchmark.json").write_text(json.dumps(results, indent=2))
    return results


# ------------------------------------------------------------------ video
def draw(
    res: dict, K: np.ndarray, geo: PadGeometry, scale: float = 1.5, fps: float | None = None
) -> np.ndarray:
    img = cv2.resize(res["image"], None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    S = np.diag([scale, scale, 1.0]) @ K
    for i, (u, v, c) in enumerate(res["kps"]):
        used = res["ok"] and bool(res["used"][i])
        p = (int(u * scale), int(v * scale))
        if c >= 0.25:
            cv2.circle(img, p, 6, (40, 40, 230) if used else (0, 160, 255), -1 if used else 2, cv2.LINE_AA)
    o = np.asarray(geo.outline, np.float64).reshape(-1, geo.outline.shape[-1])
    if res.get("truth") is not None:  # true pad outline from the tags: thin white
        t = res["truth"]
        pts, _ = cv2.projectPoints(np.c_[o[:, :2], np.zeros(len(o))], t["rvec"], t["tvec"], S, None)
        cv2.polylines(
            img, [np.round(pts.reshape(-1, 2)).astype(np.int32)], True, (255, 255, 255), 1, cv2.LINE_AA
        )
    if res["ok"]:
        o = np.asarray(geo.outline, np.float64).reshape(-1, geo.outline.shape[-1])
        outline = np.c_[o[:, :2], np.zeros(len(o))]  # the black square, z = 0
        pts, _ = cv2.projectPoints(outline, res["rvec"], res["tvec"], S, None)
        cv2.polylines(
            img, [np.round(pts.reshape(-1, 2)).astype(np.int32)], True, (60, 220, 60), 2, cv2.LINE_AA
        )
        L = 0.06
        ax, _ = cv2.projectPoints(
            np.array([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, L]], float), res["rvec"], res["tvec"], S, None
        )
        ax = ax.reshape(-1, 2).astype(int)
        for j, col in ((1, (0, 0, 255)), (2, (0, 200, 0)), (3, (255, 80, 0))):  # x red, y green, z blue
            cv2.arrowedLine(img, tuple(ax[0]), tuple(ax[j]), col, 3, cv2.LINE_AA, tipLength=0.2)
        n_used = int(res["used"].sum())
        text = f"distance {res['distance_m']:.2f} m   tilt {res['tilt_deg']:.0f} deg   points {n_used}/9"
    else:
        text = "no pose (fewer than 4 confident keypoints)"
    ms = sum(res["ms"].values())
    text2 = f"{ms:.0f} ms per frame" + (f"  ({fps:.0f} FPS)" if fps else "")
    if "rot_err_deg" in res:
        text2 += f"   error vs tags {res['rot_err_deg']:.1f} deg / {res['trans_err_m'] * 1000:.0f} mm"
    cv2.rectangle(img, (0, 0), (img.shape[1], 58), (0, 0, 0), -1)
    cv2.putText(img, text, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        img,
        text2 + "   trained on renders only",
        (12, 49),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 230, 180),
        1,
        cv2.LINE_AA,
    )
    return img


def run_video(
    est: PoseEstimator,
    geo: PadGeometry,
    video: Path,
    out_dir: Path,
    gif_start: float = 0.0,
    gif_seconds: float = 8.0,
) -> dict:
    from PIL import Image

    info = video_info(video)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = None
    gif = []
    g0, g1 = int(gif_start * info["fps"]), int((gif_start + gif_seconds) * info["fps"])
    gif_every = max(1, round(info["fps"] / 10))  # 10 frames per second in the GIF
    rows, times = [], []
    for i, frame in read_frames(video):
        res = est(frame)
        times.append(sum(res["ms"].values()))
        fps = 1000 / np.median(times[-30:])
        vis = draw(res, est.K, geo, fps=fps)
        if writer is None:
            writer = cv2.VideoWriter(
                str(out_dir / "demo.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                info["fps"],
                (vis.shape[1], vis.shape[0]),
            )
        writer.write(vis)
        if g0 <= i < g1 and (i - g0) % gif_every == 0:
            small = cv2.resize(
                vis, (360, round(vis.shape[0] * 360 / vis.shape[1])), interpolation=cv2.INTER_AREA
            )
            gif.append(Image.fromarray(small[..., ::-1]))
        rows.append(
            {
                "frame": i,
                "pose": int(res["ok"]),
                "points_used": int(res["used"].sum()) if res["ok"] else 0,
                "distance_m": round(res.get("distance_m", float("nan")), 3),
                "tilt_deg": round(res.get("tilt_deg", float("nan")), 1),
                "ms": round(times[-1], 1),
                "truth": int(res["truth"] is not None),
                "rot_err_deg": round(res.get("rot_err_deg", float("nan")), 2),
                "trans_err_mm": round(res.get("trans_err_m", float("nan")) * 1000, 1),
                "success": res.get("success", ""),
            }
        )
    if writer is None:
        raise SystemExit(f"no frames read from {video}")
    writer.release()
    if gif:
        gif[0].save(out_dir / "demo.gif", save_all=True, append_images=gif[1:], duration=100, loop=0)
    with open(out_dir / "frames.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    d = np.array([r["distance_m"] for r in rows if r["pose"]])
    summary = {
        "video": str(video),
        "frames": len(rows),
        "video_fps": info["fps"],
        "pose_found": round(float(np.mean([r["pose"] for r in rows])), 3),
        "median_ms_per_frame": round(float(np.median(times)), 1),
        "processing_fps": round(1000 / float(np.median(times)), 1),
        # frame-to-frame change of the distance: how much the pose jitters (camera moves slowly)
        "distance_jitter_mm_median": round(float(np.median(np.abs(np.diff(d)))) * 1000, 1)
        if len(d) > 2
        else None,
    }
    graded = [r for r in rows if r["truth"]]  # frames where the tags gave a trustworthy answer key
    if graded:
        rot = np.array([r["rot_err_deg"] for r in graded])  # nan where the network found no pose
        tr = np.array([r["trans_err_mm"] for r in graded])
        summary["answer_key"] = {
            "frames_with_true_pose": len(graded),
            "network_pose_found": round(float(np.mean(~np.isnan(rot))), 3),
            "success_rate": round(float(np.mean([r["success"] == 1 for r in graded])), 3),
            "median_rot_err_deg": round(float(np.nanmedian(rot)), 2),
            "median_trans_err_mm": round(float(np.nanmedian(tr)), 1),
            "rot_err_within": {
                f"{k}deg": round(float(np.mean(np.nan_to_num(rot, nan=1e9) <= k)), 3) for k in (2, 5, 10)
            },
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def save_video_calibration(cam: Camera, rep: dict, frames: list[np.ndarray], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cam.save(out / "camera.yaml")
    cv2.imwrite(str(out / "coverage.png"), coverage_image(cam.size, rep.pop("_img_pts")))
    cv2.imwrite(str(out / "undistort_example.png"), np.hstack([frames[0], cam.undistort(frames[0])]))
    (out / "calibration_report.json").write_text(json.dumps(rep, indent=2))
