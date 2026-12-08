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
    args = ap.parse_args(argv)
    cfg = targets.load_config(args.config)
    {"targets": _targets, "demo": _demo, "calibrate": _calibrate, "gtpose": _gtpose}[args.cmd](cfg, args)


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
