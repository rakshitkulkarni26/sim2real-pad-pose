# From Rendered to Real

**Synthetic-data pipeline for landing-pad detection and 6-DoF pose estimation**

> Which parts of a synthetic dataset actually transfer to real camera images, and do CNNs or transformers cross the gap better?

A drone that lands on its own has to know exactly where the landing pad is: its position (x, y, z) and its orientation (roll, pitch, yaw), the **6-DoF pose**. This project trains detection and pose-estimation models **only on rendered images** (BlenderProc, with exact pose, depth and segmentation labels) and measures how well they work on **real camera photos**.

## Research questions

1. **Randomization vs realism:** many varied, unrealistic renders, or fewer realistic ones: which transfers better?
2. **Augmentation:** which augmentations (blur, glare, noise, colour, cutout, rain) help on real images?
3. **Extra labels:** does also predicting depth and segmentation (multi-task) make the pose more robust?
4. **CNN vs transformer:** which model type crosses the synthetic-to-real gap better, and at what speed?
5. **Real data:** how many real labelled images (0 / 50 / 200 / 500) close most of the remaining gap?

## Status

| Week | Content | Status |
|---|---|---|
| 1 | Printable pad + AprilTags, camera calibration (ChArUco), ground-truth pose from tags (OpenCV PnP), synthetic sanity check | ✅ code, ⏳ your photos |
| 2 | BlenderProc scene generator with pose, depth and segmentation labels | ⏳ |
| 3 | Real test set (300–500 photos, varied light and weather) | ⏳ |
| 4–5 | CNN and transformer detectors + keypoint models | ⏳ |
| 6 | Experiments RQ1–5 | ⏳ |
| 7 | ONNX export, speed, ROS 2 node, live camera pipeline | ⏳ |
| 8 | Report | ⏳ |

## Quick start (Ubuntu / WSL2)

```bash
make setup && . .venv/bin/activate
make test        # all tests
make targets     # printable PDFs in outputs/targets
make demo        # fake photos with known pose -> outputs/demo
make calibrate   # after putting photos of the A4 board into data/raw/calib
make gtpose      # after putting photos of the A3 pad into data/raw/real
```

## How ground truth works

```
known 3D tag corners on the paper (mm)  ─┐
                                          ├─►  solvePnP  ─►  pad pose  ─►  project the 9 pad keypoints
detected tag corners in the photo (px)  ─┘                                 = labels for the real test set
```

Four AprilTags around the pad give an exact pose for every real photo, with no hand-labelling. The learned model must later find the pose from the pad alone (the tags are cropped out).

## Layout

```
configs/pad.yaml        geometry of the printed sheets (single source of truth)
src/padpose/targets.py  pad frame, keypoints, printable PDFs
src/padpose/camera.py   photo loading, ChArUco calibration
src/padpose/tags.py     AprilTag detection, ground-truth pose (PnP), overlays
src/padpose/synthview.py fake photos of a flat sheet with a known pose
docs/lessons/           step-by-step lessons
```

## Licence

MIT
