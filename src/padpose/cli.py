"""Command line: ``padpose <command>``. Run ``padpose -h`` for the list."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import targets
from .camera import Camera, calibrate, coverage_image, list_images, load_image
from .synthview import default_K, look_at, pad_plane_from_px, warp_plane
from .tags import draw_pose, estimate_pose, to_json


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="padpose", description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/pad.yaml"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("targets", help="make the printable PDFs (pad sheet A3, calibration board A4)")
    t.add_argument("--out", type=Path, default=Path("outputs/targets"))
    d = sub.add_parser("demo", help="fake photos of the pad with known pose -> ground-truth check")
    d.add_argument("--out", type=Path, default=Path("outputs/demo"))
    c = sub.add_parser("calibrate", help="calibrate your camera from photos of the A4 board")
    c.add_argument("--images", type=Path, default=Path("data/raw/calib"))
    c.add_argument("--out", type=Path, default=Path("outputs/calib"))
    g = sub.add_parser("gtpose", help="ground-truth pad pose for real photos (from the AprilTags)")
    g.add_argument("--images", type=Path, default=Path("data/raw/real"))
    g.add_argument("--camera", type=Path, default=Path("outputs/calib/camera.yaml"))
    g.add_argument("--out", type=Path, default=Path("outputs/gtpose"))
    s = sub.add_parser("synth", help="synthetic data: prepare -> (blenderproc) -> export -> preview")
    s.add_argument("step", choices=["prepare", "export", "preview"])
    s.add_argument("--render-config", type=Path, default=Path("configs/render.yaml"))
    s.add_argument("--setup", type=Path, default=Path("outputs/synth/setup"))
    s.add_argument("--hdf5", type=Path, default=Path("outputs/synth/hdf5"))
    s.add_argument("--dataset", type=Path, default=Path("outputs/synth/dataset"))
    r = sub.add_parser("realset", help="real test set: ground truth, undistort, paint out tags, labels")
    r.add_argument("--images", type=Path, default=Path("data/raw/real"))
    r.add_argument("--camera", type=Path, default=Path("outputs/calib/camera.yaml"))
    r.add_argument("--out", type=Path, default=Path("outputs/realset"))
    r.add_argument("--render-config", type=Path, default=Path("configs/render.yaml"))
    r.add_argument("--synth", type=Path, default=Path("outputs/synth/dataset"), help="to compare coverage")
    t = sub.add_parser("train", help="train the keypoint model on the synthetic dataset")
    t.add_argument("--train-config", type=Path, default=Path("configs/train.yaml"))
    t.add_argument("--run", type=Path, default=None, help="output folder (default runs/<date-time>)")
    t.add_argument("--epochs", type=int, default=None, help="override the number of epochs")
    t.add_argument("--no-augment", action="store_true", help="switch augmentation off (research question 2)")
    t.add_argument("--limit", type=int, default=None, help="use only this many training images (quick test)")
    e = sub.add_parser("evaluate", help="score a trained model on a dataset (synthetic or real)")
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--set", type=Path, nargs="+", required=True, help="dataset folder(s) with labels.jsonl")
    e.add_argument(
        "--render-config", type=Path, default=None, help="to split inside / outside training range"
    )
    x = sub.add_parser("export", help="save the trained network as ONNX and check it matches PyTorch")
    x.add_argument("--run", type=Path, required=True)
    cv = sub.add_parser("calib-video", help="calibrate the phone's video mode from a clip of the A4 board")
    cv.add_argument("--video", type=Path, required=True)
    cv.add_argument("--out", type=Path, default=Path("outputs/calib_video"))
    b = sub.add_parser("benchmark", help="milliseconds per frame: PyTorch GPU / CPU and ONNX Runtime CPU")
    b.add_argument("--run", type=Path, required=True)
    b.add_argument("--camera", type=Path, default=Path("outputs/calib/camera.yaml"))
    b.add_argument("--frames", type=int, default=100)
    v = sub.add_parser("video", help="run the pose estimator on a video: MP4 + GIF + per-frame CSV")
    v.add_argument("--run", type=Path, required=True)
    v.add_argument("--video", type=Path, required=True)
    v.add_argument("--camera", type=Path, default=Path("outputs/calib_video/camera.yaml"))
    v.add_argument("--backend", choices=["torch", "onnx"], default="torch")
    v.add_argument("--out", type=Path, default=None, help="default runs/<run>/video_<name>")
    v.add_argument("--gif-start", type=float, default=0.0, help="seconds into the video")
    v.add_argument("--gif-seconds", type=float, default=8.0)
    v.add_argument(
        "--tags",
        choices=["inpaint", "none"],
        default="none",
        help="inpaint: the pad still has its tags - use them as the answer key and paint them out",
    )
    args = ap.parse_args(argv)
    cfg = targets.load_config(args.config)
    {
        "targets": _targets,
        "demo": _demo,
        "calibrate": _calibrate,
        "gtpose": _gtpose,
        "synth": _synth,
        "realset": _realset,
        "train": _train,
        "evaluate": _evaluate,
        "export": _export,
        "calib-video": _calib_video,
        "benchmark": _benchmark,
        "video": _video,
    }[args.cmd](cfg, args)


def _targets(cfg, args) -> None:
    for f in targets.write_targets(cfg, args.out):
        print(f"  wrote {f}")
    print("\nPrint the PDFs at 100 % / 'actual size' (not 'fit to page'),")
    print("then measure the 100 mm bar with a ruler. If it is off, set print_scale in configs/pad.yaml.")


def _demo(cfg, args) -> None:
    """Render the pad sheet from known camera poses and check we recover them."""
    geo = targets.PadGeometry.from_config(cfg)
    sheet, ppm, centre = targets.render_pad_sheet(cfg)
    size = (1280, 960)
    cam = Camera(default_K(size), np.zeros(5), size)
    rng = np.random.default_rng(0)
    views = [  # camera position in the pad frame (metres): above, behind, to the side
        ("straight_down_0.6m", (0.0, 0.0, 0.6)),
        ("tilted_30deg_0.8m", (0.0, -0.40, 0.69)),
        ("side_47deg_1.0m", (0.70, -0.2, 0.68)),
        ("far_and_low_1.5m", (-0.4, -1.3, 0.6)),  # tags become too small: expected to fail
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{'view':<20}{'true distance':>14}{'estimated':>11}{'position error':>16}{'tags':>14}")
    for name, pos in views:
        rvec, tvec = look_at(pos, (0, 0, 0), (0, 1, 0))
        img = warp_plane(sheet, pad_plane_from_px(ppm, centre), cam.K, rvec, tvec, size, rng)
        res = estimate_pose(img, cam, geo)
        cv2.imwrite(str(args.out / f"{name}_photo.png"), img)
        cv2.imwrite(str(args.out / f"{name}_pose.png"), draw_pose(img, res, cam, geo))
        if res["ok"]:
            est = res["camera_position_m"]
            err = np.linalg.norm(est - np.array(pos))
            print(
                f"{name:<20}{np.linalg.norm(pos):>13.3f}m{np.linalg.norm(est):>10.3f}m"
                f"{err * 1000:>13.1f} mm{str(res['tags_used']):>14}"
            )
        else:
            print(f"{name:<20}{np.linalg.norm(pos):>13.3f}m   no pose: {res['reason']}")
    print(f"\nImages: {args.out}  (*_photo.png = what the camera sees, *_pose.png = result)")


def _calibrate(cfg, args) -> None:
    files = list_images(args.images)
    if not files:
        raise SystemExit(f"No photos in {args.images}. Put 15-25 photos of the A4 board there.")
    width = cfg["camera"]["image_width"]
    imgs = [load_image(f, width) for f in files]
    cam, rep = calibrate(imgs, targets.charuco_board(cfg))
    args.out.mkdir(parents=True, exist_ok=True)
    cam.save(args.out / "camera.yaml")
    cv2.imwrite(str(args.out / "coverage.png"), coverage_image(cam.size, rep.pop("_img_pts")))
    side = np.hstack([imgs[0], cam.undistort(imgs[0])])
    cv2.imwrite(str(args.out / "undistort_example.png"), side)
    for r, f in zip(rep["per_image"], files, strict=True):
        r["file"] = f.name
    (args.out / "calibration_report.json").write_text(json.dumps(rep, indent=2))
    print(f"Photos: {rep['images']}, used: {rep['used']}")
    print(f"RMS reprojection error: {rep['rms_reprojection_px']:.3f} px   (good: below 0.5-1.0)")
    print(f"fx = {rep['fx']:.1f}  fy = {rep['fy']:.1f}  cx = {rep['cx']:.1f}  cy = {rep['cy']:.1f}")
    print(f"distortion: {np.round(rep['dist'], 4).tolist()}")
    bad = [r for r in rep["per_image"] if r.get("reprojection_px", 0) > 1.0 or r["corners"] < 8]
    for r in bad:
        print(f"  check {r['file']}: corners {r['corners']}, error {r.get('reprojection_px', '-')}")
    print(f"\nSaved {args.out}/camera.yaml, coverage.png, undistort_example.png")


def _gtpose(cfg, args) -> None:
    files = list_images(args.images)
    if not files:
        raise SystemExit(f"No photos in {args.images}.")
    cam = Camera.load(args.camera)
    geo = targets.PadGeometry.from_config(cfg)
    (args.out / "overlays").mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with open(args.out / "labels.jsonl", "w") as fh:
        for f in files:
            img = load_image(f, cam.size[0])
            cam.check(img)
            res = estimate_pose(img, cam, geo)
            n_ok += res["ok"]
            fh.write(json.dumps({"file": f.name, **to_json(res)}) + "\n")
            cv2.imwrite(str(args.out / "overlays" / f"{f.stem}.jpg"), draw_pose(img, res, cam, geo))
            msg = (
                (
                    f"height {res['camera_position_m'][2]:.2f} m, tilt {res['tilt_deg']:.0f} deg, "
                    f"reproj {res['reprojection_px_mean']:.2f} px"
                )
                if res["ok"]
                else res["reason"]
            )
            print(f"  {f.name}: {msg}")
    print(f"\nPose found in {n_ok}/{len(files)} photos. Labels: {args.out}/labels.jsonl")


def _synth(cfg, args) -> None:
    from . import synth

    rcfg = targets.load_config(args.render_config)
    if args.step == "prepare":
        st = synth.prepare(cfg, rcfg, args.setup)
        print(f"  texture : {st['texture']}  (pad without tags)")
        print(f"  camera  : {st['width']}x{st['height']}, {st['K_source']}")
        print(f"  ground  : mode {rcfg['ground']['mode']}, {len(st['ground_photos'])} photos")
        print(
            f"\nNext: blenderproc run scripts/render_pads.py {args.setup}/setup.json {args.hdf5} --scenes 5"
        )
    elif args.step == "export":
        st = json.loads((args.setup / "setup.json").read_text())
        # the "export" rules may change any time; everything else must match what Blender used
        if {k: v for k, v in st["render"].items() if k != "export"} != {
            k: v for k, v in rcfg.items() if k != "export"
        }:
            print(
                f"  WARNING: {args.render_config} changed after 'synth prepare'. The renders used the old\n"
                "  settings stored in setup.json. Run 'synth prepare' again, then render again.\n"
            )
        stats = synth.export(args.hdf5, args.dataset, cfg, rcfg, st["sheet_m"])
        print(f"  rendered views     : {stats['rendered']}")
        print(f"  kept               : {stats['kept']}")
        print(f"  dropped, pad hidden: {stats['too_hidden']}")
        print(f"  dropped, too bright: {stats.get('overexposed_dropped', 0)}  (more than 60 % pure white)")
        print(f"  failed self-check  : {stats['failed_self_check']}  (should be 0)")
        print(f"  mean brightness    : {stats['mean_brightness']}  (0-255; your real photos are about 110)")
        print(f"  very bright, kept  : {stats['overexposed']}  (a third or more pure white)")
        print(f"\nDataset: {args.dataset}  (images/, depth/, masks/, labels.jsonl, dropped.jsonl)")
    else:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        out = args.dataset / "preview"
        out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "contact_sheet.png"), synth.contact_sheet(args.dataset))
        labs = synth.load_labels(args.dataset)
        fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
        ax[0].hist([lab["distance_m"] for lab in labs], 20, color="#3b6ea5")
        ax[0].set_xlabel("camera distance (m)")
        ax[1].hist([lab["tilt_deg"] for lab in labs], 20, color="#3b6ea5")
        ax[1].set_xlabel("tilt from straight down (deg)")
        ax[2].hist(
            [sum(k[2] for k in lab["keypoints"]) for lab in labs], np.arange(11) - 0.5, color="#3b6ea5"
        )
        ax[2].set_xlabel("visible keypoints (of 9)")
        ax[3].hist([np.sqrt(lab["bbox_xywh"][2] * lab["bbox_xywh"][3]) for lab in labs], 20, color="#3b6ea5")
        ax[3].set_xlabel("pad size in image (px, sqrt of box area)")
        for a in ax:
            a.set_ylabel("images")
        fig.tight_layout()
        fig.savefig(out / "statistics.png", dpi=110)
        print(f"  {len(labs)} images. Wrote {out}/contact_sheet.png and {out}/statistics.png")


def _realset(cfg, args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from . import realset, synth

    geo = targets.PadGeometry.from_config(cfg)
    stats = realset.build(args.images, Camera.load(args.camera), geo, args.out)
    print(f"  photos                  : {stats['photos']}")
    print(f"  kept                    : {stats['kept']}")
    print(f"  dropped, no pose        : {stats['no_pose']}  (fewer than 2 tags found)")
    print(f"  dropped, bad tag fit    : {stats['bad_ground_truth']}  (answer key not trustworthy)")
    print(f"  dropped, tags still seen: {stats['tags_still_visible']}  (should be 0)")
    labs = synth.load_labels(args.out) if stats["kept"] else []
    if not labs:
        return
    cov = realset.coverage(labs, targets.load_config(args.render_config))
    print("\n  Outside the training range (the model never practised these):")
    print(
        f"    distance {cov['distance_range']} m : {len(cov['outside_distance'])}  "
        f"{cov['outside_distance'][:6]}"
    )
    print(f"    tilt {cov['tilt_range']} deg     : {len(cov['outside_tilt'])}  {cov['outside_tilt'][:6]}")
    prev = args.out / "preview"
    prev.mkdir(exist_ok=True)
    cv2.imwrite(str(prev / "contact_sheet.png"), synth.contact_sheet(args.out, n=16))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    syn = synth.load_labels(args.synth) if (args.synth / "labels.jsonl").exists() else []
    for a, key, unit in ((ax[0], "distance_m", "camera distance (m)"), (ax[1], "tilt_deg", "tilt (deg)")):
        if syn:
            a.hist([x[key] for x in syn], 30, density=True, color="#9db7d6", label=f"synthetic ({len(syn)})")
        a.hist([x[key] for x in labs], 15, density=True, histtype="step", lw=2, color="#d0452f",
               label=f"real ({len(labs)})")  # fmt: skip
        a.set_xlabel(unit)
        a.set_yticks([])
        a.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(prev / "coverage.png", dpi=110)
    print(
        f"\n  Wrote {args.out}: labels.jsonl, images/, originals_check/, "
        "preview/contact_sheet.png, preview/coverage.png"
    )


def _train(cfg, args) -> None:
    import time

    from . import kptrain

    tcfg = targets.load_config(args.train_config)
    if args.epochs:
        tcfg["train"]["epochs"] = args.epochs
    if args.no_augment:
        tcfg["augment"]["enabled"] = False
    run = args.run or Path("runs") / time.strftime("%Y%m%d-%H%M%S")
    kptrain.train(tcfg, cfg, run, limit=args.limit)
    print(f"\nNext: padpose --config <pad config> evaluate --run {run} --set outputs/realset/set1")


def _evaluate(cfg, args) -> None:
    from . import kptrain

    rcfg = targets.load_config(args.render_config) if args.render_config else None
    for ds in args.set:
        groups, out = kptrain.evaluate(args.run, ds, cfg, rcfg)
        print(f"\n  {ds}  ->  {out}")
        for name, s in groups.items():
            if s.get("n"):
                print(
                    f"    {name:24s} n={s['n']:4d}  kp error {s['kp_err_px_median']} px  "
                    f"PCK@5 {s['pck5']:.0%}  "
                    f"rot {s['rot_err_deg_median']} deg  pos {s['trans_err_cm_median']} cm  "
                    f"success {s['success_rate']:.0%}"
                )
                f = s.get("failures", {})
                if any(f.values()):
                    print(
                        f"    {'':24s} failed because: wrong keypoints {f['keypoints']}, "
                        f"mirror-pose ambiguity {f['ambiguity']}, no pose {f['no_pose']}"
                    )


# ------------------------------------------------------------------ Phase 7: deployment
def _export(cfg, args) -> None:
    from . import deploy

    r = deploy.export_onnx(args.run)
    print(f"  wrote {r['file']} ({r['size_mb']} MB)")
    print(f"  input  {r['input']}\n  output {r['output']}")
    print(
        f"  ONNX vs PyTorch: heatmaps differ by at most {r['max_heatmap_difference']:.2e}, "
        f"keypoints by at most {r['max_keypoint_difference_px']:.4f} px"
    )


def _calib_video(cfg, args) -> None:
    from . import deploy

    cam, rep, frames = deploy.calibrate_video(args.video, targets.charuco_board(cfg))
    deploy.save_video_calibration(cam, rep, frames, args.out)
    v = rep["video"]
    print(f"  video {v['width']}x{v['height']} at {v['fps']:.0f} fps, {v['frames']} frames")
    print(f"  board frames used: {rep['used']} of {rep['images']} picked (sharpest per time slice)")
    print(f"  RMS reprojection error: {rep['rms_reprojection_px']:.3f} px   (good: below 0.5-1.0)")
    print(f"  fx = {rep['fx']:.1f}  fy = {rep['fy']:.1f}  cx = {rep['cx']:.1f}  cy = {rep['cy']:.1f}")
    print(f"  (in pixels of {cam.size[0]}x{cam.size[1]})")
    print(f"  distortion: {np.round(rep['dist'], 4).tolist()}")
    print(f"\nSaved {args.out}/camera.yaml, coverage.png (check: corners everywhere?), undistort_example.png")


def _benchmark(cfg, args) -> None:
    from . import deploy

    cam = Camera.load(args.camera)
    geo = targets.PadGeometry.from_config(cfg)
    frame = np.random.default_rng(0).integers(0, 255, (cam.size[1], cam.size[0], 3), np.uint8)
    res = deploy.benchmark(args.run, cam, geo, frame, args.frames)
    info = res.pop("_info")
    print(f"  batch 1, median of {info['frames']} frames")
    print(f"  GPU: {info['gpu']}, CPU threads: {info['cpu_threads']}")
    print(f"  {'':18s} {'prepare':>9s} {'network':>9s} {'pose':>7s} {'total':>8s} {'FPS':>6s}")
    for name, r in res.items():
        print(
            f"  {name:18s} {r['prepare_ms']:7.1f} ms {r['network_ms']:7.1f} ms {r['pose_ms']:5.1f} ms "
            f"{r['total_ms']:6.1f} ms {r['fps']:6.1f}"
        )
    print(f"\n  saved {args.run}/benchmark.json")


def _video(cfg, args) -> None:
    from . import deploy

    cam = Camera.load(args.camera)
    geo = targets.PadGeometry.from_config(cfg)
    est = deploy.PoseEstimator(args.run, cam, geo, args.backend, inpaint_tags=args.tags == "inpaint")
    out = args.out or args.run / f"video_{args.video.stem}"
    s = deploy.run_video(est, geo, args.video, out, args.gif_start, args.gif_seconds)
    print(f"  {s['frames']} frames, pose found in {s['pose_found']:.0%}")
    print(f"  {s['median_ms_per_frame']} ms per frame ({s['processing_fps']} FPS, backend {args.backend})")
    print(f"  distance jitter frame to frame: median {s['distance_jitter_mm_median']} mm")
    a = s.get("answer_key")
    if a:
        w = a["rot_err_within"]
        print(f"\n  graded against the tags on {a['frames_with_true_pose']} frames (tags painted out first):")
        print(f"    network pose found {a['network_pose_found']:.0%}, success {a['success_rate']:.0%}")
        print(
            f"    median error: rotation {a['median_rot_err_deg']} deg, "
            f"position {a['median_trans_err_mm']} mm"
        )
        print(f"    rotation error <= 2 / 5 / 10 deg: {w['2deg']:.0%} / {w['5deg']:.0%} / {w['10deg']:.0%}")
    print(f"\n  saved {out}/demo.mp4, demo.gif, frames.csv, summary.json")
