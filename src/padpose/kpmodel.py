"""The keypoint network and the step from keypoints to a 6-DoF pose.

Network: a ResNet-18 (a CNN) reads the image; a small decoder brings the features back up
to 1/4 of the input size and outputs one heatmap per keypoint. The brightest spot of a
heatmap is where the network thinks that keypoint is.

Pose: the 9 keypoints are points of the flat pad with known positions (in mm), so the same
PnP maths as for the tags (Lesson 1) turns them into the pad's position and rotation.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class KeypointNet(nn.Module):
    """ResNet-18 encoder + light feature-pyramid decoder -> K heatmaps at stride 4."""

    def __init__(self, n_keypoints: int = 9, pretrained: bool = True, width: int = 128):
        super().__init__()
        import torchvision

        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])  # strides 4, 8, 16, 32
        self.lateral = nn.ModuleList([nn.Conv2d(c, width, 1) for c in (64, 128, 256, 512)])
        self.smooth = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
        )  # fmt: skip
        self.head = nn.Conv2d(width, n_keypoints, 1)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) RGB in 0..1. Returns (B, K, H/4, W/4)."""
        x = self.stem((x - self.mean) / self.std)
        feats = []
        for layer in self.layers:
            x = layer(x)
            feats.append(x)
        y = self.lateral[3](feats[3])
        for i in (2, 1, 0):  # coarse to fine: upsample and add the finer feature map
            skip = self.lateral[i](feats[i])
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False) + skip
        return self.head(self.smooth(y))


def to_tensor(images_bgr: np.ndarray) -> torch.Tensor:
    """(B, H, W, 3) uint8 BGR -> (B, 3, H, W) float RGB 0..1."""
    x = torch.from_numpy(np.ascontiguousarray(images_bgr[..., ::-1]))
    return x.permute(0, 3, 1, 2).float() / 255.0


# ------------------------------------------------------------------ pose from keypoints
def pose_from_keypoints(
    kps: np.ndarray, P3: np.ndarray, K: np.ndarray, min_conf: float, max_err_px: float = 8.0
):
    """PnP on the confident keypoints; drop the worst point while it disagrees with the rest.

    kps: (9, 3) u, v, confidence in the pixels of the image K belongs to. P3: (9, 3) pad points (m).
    Returns (rvec, tvec, used_mask) or None if fewer than 4 usable points.
    """
    use = kps[:, 2] >= min_conf
    if use.sum() < 4:
        return None
    K = np.asarray(K, np.float64)
    while True:
        obj, img = P3[use].astype(np.float64), kps[use, :2].astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, None, rvec, tvec)
        err = np.full(len(P3), np.inf)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        err[use] = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
        worst = int(np.argmax(np.where(use, err, -1)))
        if err[worst] <= max_err_px or use.sum() <= 4:
            return rvec.ravel(), tvec.ravel(), use
        use[worst] = False  # an occluded or confused keypoint: leave it out and solve again


def pose_errors(rvec, tvec, rvec_gt, tvec_gt) -> tuple[float, float]:
    """Rotation error (degrees) and translation error (metres)."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, np.float64))
    Rg, _ = cv2.Rodrigues(np.asarray(rvec_gt, np.float64))
    cos = np.clip((np.trace(R.T @ Rg) - 1) / 2, -1, 1)
    return float(np.degrees(np.arccos(cos))), float(np.linalg.norm(np.asarray(tvec) - np.asarray(tvec_gt)))
