# Phase 4 results: keypoint network, first real exam, augmentation (RQ2)

*11 December 2026. One training run per setting (seed 0), 30 epochs. First snapshot – superseded by the 60-epoch runs in [phase5.md](phase5.md), which change part of the picture.*

## Setup in one line

ResNet-18 (ImageNet weights) with a small feature-pyramid decoder predicts 9 keypoint heatmaps
(320 × 240 input, 80 × 60 maps). It is trained for 30 epochs **only on 3,376 BlenderProc renders**.
Pose comes from the keypoints with PnP (IPPE + Levenberg–Marquardt, worst point dropped if > 8 px).
The real exam is 88 phone photos whose true pose comes from AprilTags that were painted out before testing.
About 47 s per epoch on a GTX 1650 (4 GB), 32-bit.

## Training

| With augmentation (baseline) | Without augmentation |
|---|---|
| ![](img/curves_baseline.png) | ![](img/curves_no_augment.png) |

Best epoch on synthetic validation (366 renders from scenes never trained on):

| Model | Best epoch | Keypoint error | Rotation error | Success |
|---|---|---|---|---|
| Baseline (augmentation) | 27 | 1.18 px | 2.6° | 68 % |
| No augmentation | 28 | 1.11 px | 2.5° | 72 % |

## Real exam

Success = rotation error ≤ 5° **and** position error ≤ 5 % of the camera distance.
Keypoint error is the median in pixels of the 640 × 480 image. PCK@5 = share of keypoints within 5 px.

| Set | n | Baseline: kp / PCK@5 / rot / success | No augmentation: kp / PCK@5 / rot / success |
|---|---|---|---|
| Clean, all | 62 | **1.66 px** / **97 %** / 2.6° / **79 %** | 1.93 px / 93 % / 2.5° / 76 % |
| Clean, inside training range | 50 | **1.56 px** / **98 %** / 2.3° / **88 %** | 1.68 px / 93 % / 2.4° / 84 % |
| Clean, outside training range | 12 | **1.99 px** / 94 % / 5.3° / 42 % | 2.51 px / 92 % / 4.4° / 42 % |
| Objects on pad, all | 26 | **4.24 px** / **74 %** / 6.7° / 35 % | 5.23 px / 68 % / 7.8° / 35 % |
| Objects on pad, inside range | 24 | **4.06 px** / **75 %** / 6.1° / 38 % | 5.11 px / 68 % / 6.9° / 38 % |

The tag "answer key" itself is accurate to roughly 0.5–1.5 px, so a keypoint error of about 1.6 px on clean photos
is close to what can be measured at all.

## What this shows

1. **Sim-to-real on clean photos works.** A network that never saw a real photo finds the keypoints
   on real photos within about 1.6 px, and 88 % of poses inside the training range meet the strict success rule.
   Real photos even score higher than synthetic validation; the reason is that the validation renders are harder
   on purpose (random floors, extreme light, clutter, occluders), not that real photos are "easier for the network" in general.
2. **RQ2, augmentation:** it makes the renders score slightly *worse* (68 % vs 72 %) but the real photos *better*.
   Image by image (paired), the augmented model has the lower keypoint error on **45 of 62** clean photos
   (sign test p ≈ 0.0005) and on **18 of 26** occluded photos (p ≈ 0.08). Pose success differs by only 2 of 62 photos,
   which is within noise. Conclusion: augmentation helps keypoint accuracy on real images; the effect on pose
   success is too small to claim from one run.
3. **Occlusion is the main weakness.** With objects on the pad, success drops from 88 % to 38 % (both models).
4. **Leaving the training range hurts** (88 % → 42 %): views further than 1.1 m or steeper than 55° were never rendered.

## Failure cases (baseline)

![](img/real_examples.jpg)

*Green circles: true keypoints from the tags. Red dots: network prediction.*

| Photo | What happens |
|---|---|
| top left, IMG_5163 | typical clean photo: all 9 points on target |
| top right, IMG_5233 | glasses hide one corner; the network still guesses it (red dot far left), PnP drops it as an outlier → pose still correct (1.4°) |
| bottom left, IMG_5195 | stone covers the arrow and centre; guessed points land on the stone and one in the background → 128° wrong |
| bottom right, IMG_5261 | pad small and far (1.05 m, 47° tilt) with an object near the arrow: the pose is flipped by 178° – the H is symmetric, only the small arrow tells front from back |

The network never says "I can't see this point": a hidden keypoint still gets a confident peak somewhere.
Outlier removal in PnP rescues single wrong points (IMG_5233) but not several (IMG_5195) or a front/back flip (IMG_5261).

## Next

- Teach the network to lower its confidence on hidden keypoints (visibility is already in the labels), and reject flipped poses.
- Repeat both settings with 2 more seeds before claiming an RQ2 result.
- Extend the render range (distance up to 1.5 m, tilt up to 65°).

## Reproduce

```bash
padpose --config configs/pad_a4.yaml train --run runs/baseline
padpose --config configs/pad_a4.yaml train --run runs/no_augment --no-augment
padpose --config configs/pad_a4.yaml evaluate --run runs/baseline \
    --set outputs/realset/set1 outputs/realset/set1_occluded --render-config configs/render_a4.yaml
```
