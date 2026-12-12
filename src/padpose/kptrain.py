"""Training and evaluation of the keypoint model.

    padpose train     -> runs/<name>/: best.pt, history.csv, curves.png, config.yaml
    padpose evaluate  -> runs/<name>/eval_<set>/: per_image.csv, summary.json, overlays/

Scores, from simple to strict:
- keypoint error: pixel distance between predicted and true keypoints (640x480 pixels)
- PCK@5: share of keypoints within 5 px of the truth
- rotation / translation error of the pose computed from the keypoints (PnP)
- success: rotation within 5 deg AND translation within 5 % of the distance
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from .kpdata import LABEL_H, LABEL_W, augment, decode_heatmaps, load_set, make_heatmaps, split_by_scene
from .kpmodel import KeypointNet, pose_errors, pose_from_keypoints, to_tensor
from .targets import PadGeometry


class KeypointDataset(Dataset):
    def __init__(self, data: dict, idx: np.ndarray, cfg: dict, train: bool):
        self.images, self.kps, self.idx = data["images"], data["keypoints"], idx
        self.cfg, self.train = cfg, train
        self.size = (cfg["input"]["width"], cfg["input"]["height"])
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        img, kps = self.images[j], self.kps[j]
        if self.train and self.cfg["augment"]["enabled"]:
            img, kps = augment(img, kps, self.rng, self.cfg["augment"])
        h = self.cfg["heatmap"]
        hm, w = make_heatmaps(kps, self.size, h["stride"], h["sigma"], h.get("hidden", "ignore"))
        return img, hm, w


def _worker_init(worker_id: int) -> None:  # different random augmentation in every worker
    cv2.setNumThreads(1)  # OpenCV's own threads in every worker fight each other and PyTorch
    ds = torch.utils.data.get_worker_info().dataset
    ds.rng = np.random.default_rng(torch.initial_seed() % 2**32)


def _collate(batch):
    imgs, hms, ws = zip(*batch, strict=True)
    return to_tensor(np.stack(imgs)), torch.from_numpy(np.stack(hms)), torch.from_numpy(np.stack(ws))


def heatmap_loss(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Mean squared error per pixel, for the keypoints with weight 1 (see make_heatmaps)."""
    per_kp = ((pred.float() - target) ** 2).mean(dim=(2, 3))  # (B, K)
    return (per_kp * weight).sum() / weight.sum().clamp(min=1) * 1000


@torch.no_grad()
def predict(model, images: np.ndarray, stride: int, device, batch: int = 32) -> np.ndarray:
    """Keypoints (N, 9, 3) in the pixels of the given images: u, v, confidence."""
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        hm = model(to_tensor(images[i : i + batch]).to(device)).float().cpu().numpy()
        out.extend(decode_heatmaps(h, stride) for h in hm)
    return np.array(out, np.float32)


def score(
    pred: np.ndarray, data: dict, idx: np.ndarray, geo: PadGeometry, cfg: dict
) -> tuple[dict, list[dict]]:
    """Compare predictions with the labels: keypoint pixels and pose. Pixels in 640x480."""
    W, H = cfg["input"]["width"], cfg["input"]["height"]
    _, P3 = geo.keypoints_3d()
    ev = cfg["eval"]
    rows = []
    for p, j in zip(pred, idx, strict=True):
        lab = data["labels"][j]
        p = p.copy()
        p[:, 0] *= LABEL_W / W
        p[:, 1] *= LABEL_H / H
        gt = np.array(lab["keypoints"], np.float32)
        vis = gt[:, 2] > 0
        d = np.linalg.norm(p[:, :2] - gt[:, :2], axis=1)[vis]
        row = {
            "image": lab["image"],
            "kp_err_px": float(np.mean(d)) if len(d) else math.nan,
            "kp_err_max_px": float(np.max(d)) if len(d) else math.nan,
            "pck5": float(np.mean(d < 5)) if len(d) else math.nan,
            "distance_m": float(np.linalg.norm(lab["tvec"])),
            "tilt_deg": lab.get("tilt_deg"),
        }
        res = pose_from_keypoints(p, P3, np.array(lab["K"]), ev["min_confidence"])
        if res is None:
            row.update(rot_err_deg=math.nan, trans_err_m=math.nan, used_kps=0, success=0, failure="no_pose")
        else:
            rvec, tvec, used = res
            r, t = pose_errors(rvec, tvec, lab["rvec"], lab["tvec"])
            ok = r <= ev["success_rot_deg"] and t <= ev["success_trans_frac"] * row["distance_m"]
            row.update(rot_err_deg=r, trans_err_m=t, used_kps=int(used.sum()), success=int(ok))
            row["failure"] = "" if ok else _why_failed(p, used, P3, lab, ev, row["distance_m"])
        rows.append(row)
    return summarize(rows), rows


FAILURES = ("keypoints", "ambiguity", "no_pose")


def _why_failed(p, used, P3, lab, ev, dist, good_px: float = 3.0) -> str:
    """Diagnosis for a failed pose (uses the true pose, so only for reporting, never for predicting).

    "keypoints": at least one keypoint used for PnP is more than good_px off -> the network's fault.
    "ambiguity": all used keypoints are within good_px of the truth and the pose is still wrong ->
    the geometry's fault: a small or nearly frontal flat target has a second, mirror-like pose that
    explains almost the same pixels (IPPE returns both; a few pixels decide between them).
    """
    rvec, _ = cv2.Rodrigues(np.asarray(lab["rvec"], np.float64).reshape(3, 1))
    true_uv, _ = cv2.projectPoints(P3, rvec, np.asarray(lab["tvec"], np.float64), np.asarray(lab["K"]), None)
    d = np.linalg.norm(p[used, :2] - true_uv.reshape(-1, 2)[used], axis=1)
    return "ambiguity" if d.max() <= good_px else "keypoints"


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}

    def med(key):
        v = [r[key] for r in rows if not math.isnan(r[key])]
        return round(float(np.median(v)), 3) if v else None

    return {
        "n": len(rows),
        "kp_err_px_median": med("kp_err_px"),
        "pck5": round(float(np.nanmean([r["pck5"] for r in rows])), 3),
        "rot_err_deg_median": med("rot_err_deg"),
        "trans_err_cm_median": None if med("trans_err_m") is None else round(med("trans_err_m") * 100, 2),
        "pose_found": round(float(np.mean([r["used_kps"] > 0 for r in rows])), 3),
        "success_rate": round(float(np.mean([r["success"] for r in rows])), 3),
        "failures": {k: sum(r.get("failure") == k for r in rows) for k in FAILURES},
    }


def device_auto() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ training
def train(cfg: dict, pad_cfg: dict, run_dir: Path, limit: int | None = None) -> dict:
    torch.manual_seed(cfg["train"]["seed"])
    dev = device_auto()
    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = True  # pick the fastest convolution method for this input size
    size = (cfg["input"]["width"], cfg["input"]["height"])
    stride = cfg["heatmap"]["stride"]
    data = load_set(Path(cfg["synth"]), size)
    tr_idx, va_idx = split_by_scene(data["labels"], cfg["val_fraction"], cfg["train"]["seed"])
    dark = {
        i for i, lab in enumerate(data["labels"]) if lab.get("brightness", 255) < cfg.get("min_brightness", 0)
    }
    tr_idx = np.array([i for i in tr_idx if i not in dark], int)
    va_idx = np.array([i for i in va_idx if i not in dark], int)
    if limit:  # quick tests: a small subset
        tr_idx, va_idx = tr_idx[:limit], va_idx[: max(4, limit // 8)]
    geo = PadGeometry.from_config(pad_cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"train": cfg, "pad": pad_cfg}))
    print(
        f"  device {dev} | train {len(tr_idx)} images | validation {len(va_idx)} images (other scenes)"
        f" | skipped {len(dark)} almost black renders"
    )

    t = cfg["train"]
    loader = DataLoader(
        KeypointDataset(data, tr_idx, cfg, train=True),
        batch_size=t["batch_size"], shuffle=True, num_workers=t["workers"],
        drop_last=len(tr_idx) > t["batch_size"],
        collate_fn=_collate, worker_init_fn=_worker_init, persistent_workers=t["workers"] > 0,
    )  # fmt: skip
    model = KeypointNet(pretrained=cfg["model"]["pretrained"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    steps = t["epochs"] * max(1, len(loader))
    # warm up for the first 10 % of steps, then slowly lower the learning rate (at least 2 warm-up steps)
    warm = min(0.5, max(0.1, 2.5 / steps))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t["lr"], total_steps=steps, pct_start=warm)
    use_amp = t["amp"] and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history, best = [], None
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        t0, losses, t_wait = time.time(), [], 0.0
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tw = time.time()
        for x, hm, w in loader:
            t_wait += time.time() - tw  # time spent waiting for the next batch of images
            x, hm, w = x.to(dev, non_blocking=True), hm.to(dev), w.to(dev)
            with torch.autocast(dev.type, enabled=use_amp):
                loss = heatmap_loss(model(x), hm, w)
            if not torch.isfinite(loss):
                raise SystemExit(
                    "Loss became NaN/inf: the network broke. If amp is true in configs/train.yaml, set it to "
                    "false (GTX 16xx cards); otherwise lower lr."
                )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
            tw = time.time()
        pred = predict(model, data["images"][va_idx], stride, dev)
        val, _ = score(pred, data, va_idx, geo, cfg)
        rec = {
            "epoch": epoch,
            "train_loss": round(float(np.mean(losses)), 4),
            "seconds": round(time.time() - t0, 1),
        }
        if epoch == 1:  # where does the time go?
            mem = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0
            print(
                f"  (epoch 1 timing: {t_wait:.0f} s waiting for images, "
                f"{rec['seconds'] - t_wait:.0f} s on the {dev.type.upper()}; peak GPU memory {mem:.1f} GB)",
                flush=True,
            )
        rec.update({f"val_{k}": v for k, v in val.items() if k != "n"})
        history.append(rec)
        print(
            f"  epoch {epoch:3d}/{t['epochs']}  loss {rec['train_loss']:.3f}  val kp error "
            f"{val['kp_err_px_median']} px  rot {val['rot_err_deg_median']} deg  "
            f"success {val['success_rate']:.0%}  ({rec['seconds']} s)",
            flush=True,
        )
        key = (val["success_rate"], -(val["kp_err_px_median"] or 1e9))
        if best is None or key > best[0]:
            best = (key, epoch)
            torch.save(
                {"model": model.state_dict(), "cfg": cfg, "epoch": epoch, "val": val}, run_dir / "best.pt"
            )
    _write_history(history, run_dir)
    print(f"  best epoch {best[1]} -> {run_dir / 'best.pt'}")
    return {"history": history, "best_epoch": best[1]}


def _write_history(history: list[dict], run_dir: Path) -> None:
    with open(run_dir / "history.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(history[0]))
        wr.writeheader()
        wr.writerows(history)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    ax[0].plot(ep, [h["train_loss"] for h in history], color="#3b6ea5")
    ax[0].set_title("training loss (lower = better)")
    ax[1].plot(ep, [h["val_kp_err_px_median"] for h in history], color="#d0452f")
    ax[1].set_title("validation keypoint error (px)")
    ax[2].plot(ep, [100 * h["val_success_rate"] for h in history], color="#2a9d5b")
    ax[2].set_title("validation pose success (%)")
    for a in ax:
        a.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(run_dir / "curves.png", dpi=110)
    plt.close(fig)


# ------------------------------------------------------------------ evaluation
def load_model(run_dir: Path, dev=None):
    dev = dev or device_auto()
    ck = torch.load(run_dir / "best.pt", map_location=dev, weights_only=False)
    model = KeypointNet(pretrained=False).to(dev)
    model.load_state_dict(ck["model"])
    return model, ck["cfg"], dev


def evaluate(
    run_dir: Path, dataset: Path, pad_cfg: dict, render_cfg: dict | None = None, n_overlays: int = 12
):
    model, cfg, dev = load_model(run_dir)
    size = (cfg["input"]["width"], cfg["input"]["height"])
    data = load_set(dataset, size)
    idx = np.arange(len(data["labels"]))
    pred = predict(model, data["images"], cfg["heatmap"]["stride"], dev)
    summary, rows = score(pred, data, idx, PadGeometry.from_config(pad_cfg), cfg)
    out = run_dir / f"eval_{dataset.name}"
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    groups = {"all": summary}
    if render_cfg:  # report photos inside / outside what the model was trained on separately
        d_lo, d_hi = render_cfg["camera"]["distance_m"]
        t_lo, t_hi = render_cfg["camera"]["tilt_deg"]
        for r in rows:
            r["in_training_range"] = int(
                d_lo <= r["distance_m"] <= d_hi and t_lo <= (r["tilt_deg"] or 0) <= t_hi
            )
        groups["inside_training_range"] = summarize([r for r in rows if r["in_training_range"]])
        groups["outside_training_range"] = summarize([r for r in rows if not r["in_training_range"]])
    with open(out / "per_image.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    (out / "summary.json").write_text(json.dumps(groups, indent=1))
    W, H = size
    for i in np.linspace(0, len(idx) - 1, min(n_overlays, len(idx))).astype(int):
        lab = data["labels"][i]
        img = cv2.imread(str(dataset / lab["image"]))
        draw_prediction(img, pred[i], np.array(lab["keypoints"]), LABEL_W / W, cfg["eval"]["min_confidence"])
        cv2.imwrite(str(out / "overlays" / Path(lab["image"]).name), img)
    return groups, out


def draw_prediction(img, pred, gt, scale, min_conf):
    """Green rings = truth, red dots = prediction (hollow if too unsure to be used)."""
    for u, v, vis in gt:
        if vis:
            cv2.circle(img, (int(u), int(v)), 7, (60, 200, 60), 2, cv2.LINE_AA)
    for u, v, c in pred:
        cv2.circle(
            img, (int(u * scale), int(v * scale)), 4, (40, 40, 230), -1 if c >= min_conf else 1, cv2.LINE_AA
        )
