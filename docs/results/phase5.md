# Phase 5 results: occlusion-aware training, and what longer training does

*12 December 2026. Four models, one run each (seed 0). All model choices were made on synthetic validation;
the real exam was only read, never used to pick settings.*

## What changed for the occlusion model

| | Baseline | Occlusion model (`configs/train_occlusion.yaml`) |
|---|---|---|
| Hidden keypoint in training | ignored (weight 0): the network may put a peak anywhere | must give an **empty heatmap** (weight 1): low peak → low confidence → not used for the pose |
| Fake occluders | none | 60 % of training images get 1–3 random blobs or sticks, mostly on the pad; covered keypoints become hidden |

The exam also now explains every failed pose (uses the true pose, so only for reporting):
**wrong keypoints** (some keypoint used for PnP is > 3 px off) or **mirror-pose ambiguity**
(all used keypoints within 3 px and the pose is still wrong – a flat target seen small or nearly frontal
has a second, mirror-like pose that fits almost the same pixels).

## Four models

| Model | Epochs | Synthetic val. success / kp error | Clean real (62) | Objects on pad (26) | All 88 |
|---|---|---|---|---|---|
| Baseline | 30 | 68 % / 1.18 px | 79 % (49) | 35 % (9) | 66 % (58) |
| Occlusion | 30 | 63 % / 1.36 px | 64 % (40) | 54 % (14) | 61 % (54) |
| **Baseline** | **60** | **80 % / 0.78 px** | **84 % (52)** | 42 % (11) | 72 % (63) |
| **Occlusion** | **60** | 78 % / 1.02 px | 82 % (51) | **58 % (15)** | **75 % (66)** |

Success = rotation error ≤ 5° and position error ≤ 5 % of the camera distance.

| Baseline, 60 epochs | Occlusion model, 60 epochs |
|---|---|
| ![](img/curves_baseline_e60.png) | ![](img/curves_occlusion_e60.png) |

## Fair comparison: both 60 epochs, photo by photo

| | Baseline 60 | Occlusion 60 |
|---|---|---|
| **Clean photos (62)** | | |
| success (≤ 5°) | 52 | 51 |
| rotation ≤ 2° / ≤ 10° | **39** / 58 | 27 / 56 |
| median rotation error | **1.5°** | 2.5° |
| keypoint error (mean of 9) | **1.18 px** | 1.48 px |
| **Objects on the pad (26)** | | |
| success (≤ 5°) | 11 | **15** |
| rotation ≤ 2° / ≤ 10° | 4 / 19 | **9** / **20** |
| keypoints used for the pose (mean) | 8.2 | 7.6 |

Paired tests (same photos, both models):
- clean: the baseline has the lower rotation error on 45 of 62 photos (Wilcoxon p = 0.001) – **a real difference**;
- occluded: the occlusion model succeeds on 5 photos the baseline fails, the reverse happens once
  (McNemar / sign test p = 0.22) – **a consistent trend, not yet significant with 26 photos**.

## What this shows

1. **Training longer was the largest single gain.** The baseline went from 79 % to 84 % (clean) and 35 % to 42 % (occluded)
   just from 30 more epochs. The occlusion model needs the longer schedule even more (its 30-epoch version was still learning).
   The first 30-epoch comparison was therefore misleading in both directions.
2. **Occlusion training is a trade-off, not a free win.** It buys robustness to objects on the pad (+4 of 26 photos,
   twice as many poses within 2°) and costs about 1° of precision on clean photos.
3. **It does what it was designed to do:** it uses fewer keypoints on occluded photos (7.6 vs 8.2) – it leaves hidden
   points out instead of guessing them. Its average keypoint error on occluded photos looks *higher* for the same reason:
   that average counts all 9 points, including the hidden ones it deliberately does not place.
4. **Clean photos inside the training range are nearly solved** (47 and 46 of 50). Most of the remaining failures there are
   mirror-pose ambiguity: the keypoints are right, the geometry is not decisive.
5. **Outside the training range both models fail more than half the time** (42 %): views further than 1.1 m or steeper than 55° were never rendered.

![](img/occlusion_compare.jpg)

*Left: baseline (60 epochs). Right: occlusion model (60 epochs). Green circles: true keypoints. Filled red: confident prediction;
hollow red: low confidence, not used for the pose.*
*Top: a camera covers one corner; the baseline guesses it (filled dot beside the object) → 57° error; the occlusion model marks it unsure → 10°.*
*Middle: a stone covers the centre; the occlusion model drops two hidden points → 1.7° instead of 3.1°.*
*Bottom: a small, far pad with a transparent object over the arrow: both models fail (front and back confused).*

## Limits

- One run per model (seed 0). Differences of 1–2 photos are noise.
- 26 occluded photos are too few to prove the occlusion effect; about 80 would be needed for a gap of this size.
- The exam has now been read for six model evaluations. No setting was chosen from it, but it should not be used
  for further tuning; new photos would be a fresh exam.

## Reproduce

```bash
padpose --config configs/pad_a4.yaml train --run runs/baseline_e60 --epochs 60
padpose --config configs/pad_a4.yaml train --train-config configs/train_occlusion.yaml --run runs/occlusion_e60 --epochs 60
padpose --config configs/pad_a4.yaml evaluate --run runs/occlusion_e60 \
    --set outputs/realset/set1 outputs/realset/set1_occluded --render-config configs/render_a4.yaml
```
