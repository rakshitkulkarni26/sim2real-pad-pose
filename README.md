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

## Results so far (trained on renders only, tested on 88 real phone photos)

| Model (60 epochs) | Clean photos, inside training range (50) | Objects on the pad (26) |
|---|---|---|
| Baseline | **94 %** · median rotation error 1.4° | 42 % |
| Occlusion-aware training | 92 % | **58 %** |

Pose success = rotation ≤ 5° and position error ≤ 5 % of the camera distance. Keypoint error on clean photos: 1.1–1.5 px.
Occlusion-aware training trades about 1° of precision on clean photos for robustness to objects on the pad
(trend, not yet significant with 26 photos). Details, statistics and failure cases:
[Phase 5 results](docs/results/phase5.md) · [Phase 4 results (augmentation, RQ2)](docs/results/phase4.md).

## Status

| Phase | Content | Status |
|---|---|---|
| 1 | Printable pad + AprilTags, camera calibration (ChArUco), ground-truth pose from tags (OpenCV PnP), synthetic sanity check | ✅ RMS 0.29 px |
| 2 | BlenderProc scene generator with pose, depth and segmentation labels; label export with a self-check | ✅ 3,746 images |
| 3 | Real test set: phone photos with AprilTag ground truth, tags inpainted, coverage check | ✅ 62 clean + 26 occluded |
| 4–5 | Keypoint model (ResNet-18 heatmaps) → PnP pose; later a transformer for comparison | ✅ ResNet-18 + occlusion-aware training, [results](docs/results/phase5.md) |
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

Synthetic data (Phase 2):

```bash
pip install blenderproc && blenderproc quickstart      # once: downloads Blender (~400 MB)
padpose synth prepare                                   # pad texture (no tags) + setup.json
blenderproc run scripts/render_pads.py outputs/synth/setup/setup.json outputs/synth/hdf5 --scenes 5
padpose synth export                                    # .hdf5 -> images/, depth/, masks/, labels.jsonl
padpose synth preview                                   # contact sheet + statistics
```

## How ground truth works

```
known 3D tag corners on the paper (mm)  ─┐
                                          ├─►  solvePnP  ─►  pad pose  ─►  project the 9 pad keypoints
detected tag corners in the photo (px)  ─┘                                 = labels for the real test set
```

Four AprilTags around the pad give an exact pose for every real photo, with no hand-labelling. The learned model must later find the pose from the pad alone (the tags are cropped out).

Training and the real exam (Phases 3–4):

```bash
padpose --config configs/pad_a4.yaml realset --images data/raw/real/set1 --out outputs/realset/set1 --render-config configs/render_a4.yaml
pip install -e ".[train]"                                   # PyTorch (GPU)
padpose --config configs/pad_a4.yaml train --run runs/baseline
padpose --config configs/pad_a4.yaml evaluate --run runs/baseline \
    --set outputs/realset/set1 outputs/realset/set1_occluded --render-config configs/render_a4.yaml
```

## How synthetic data works

```
configs/render.yaml ─► scene_sampling.py (numpy, tested) ─► render_pads.py (Blender) ─► .hdf5: RGB, depth, mask, poses
                                                                                          │
           labels.jsonl: pose, 9 keypoints + visibility, box  ◄── synth.py export ◄───────┘
                         self-check: rendered mask must match the projected sheet (IoU ≥ 0.9)
```

Every scene is random: ground pattern or photo, sun and lamp, 0–8 distractor objects, camera at
0.35–1.6 m and 0–55° tilt. Scene *i* is always the same scene (seeded), so runs can be resumed and repeated.

## Layout

```
configs/pad.yaml        geometry of the printed sheets (single source of truth)
src/padpose/targets.py  pad frame, keypoints, printable PDFs
src/padpose/camera.py   photo loading, ChArUco calibration
src/padpose/tags.py     AprilTag detection, ground-truth pose (PnP), overlays
src/padpose/synthview.py fake photos of a flat sheet with a known pose
configs/render.yaml     ranges for random scenes (camera, light, ground, distractors)
src/padpose/scene_sampling.py  random scenes as numbers (runs in normal Python and in Blender)
scripts/render_pads.py  BlenderProc renderer (run with `blenderproc run`)
src/padpose/synth.py    texture + setup, label export, preview
src/padpose/realset.py  real test set: tag ground truth, undistort, inpaint tags, coverage
src/padpose/kpdata.py   image cache, augmentation, heatmap targets and decoding
src/padpose/kpmodel.py  ResNet-18 keypoint network; keypoints -> pose (PnP with outlier removal)
src/padpose/kptrain.py  training loop, validation by scene, evaluation and overlays
configs/train.yaml      training settings
docs/lessons/           step-by-step lessons
```

## Licence

MIT
