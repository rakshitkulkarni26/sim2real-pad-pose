# Phase 7 results: ONNX, speed, and a real video graded frame by frame

*15 December 2026. Models: baseline and occlusion-aware, both 60 epochs (see [phase5.md](phase5.md)).*

## 1. ONNX export

`padpose export` saves the network as one self-contained `model.onnx` (46.5 MB, opset 18, dynamic batch size)
and checks it against PyTorch: heatmaps differ by at most 2e-7, keypoints by at most 0.0014 px – the same model.

## 2. Speed

Batch 1 (one frame at a time, as on a robot), 320 × 240 network input, median of 100 frames,
laptop with GTX 1650 (4 GB) and a 6-thread CPU. Two runs on different days:

| | Network | Whole pipeline (prepare + network + PnP) | FPS |
|---|---|---|---|
| PyTorch, GPU | 6.6 – 9.2 ms | 8.7 – 14.0 ms | 71 – 115 |
| ONNX Runtime, CPU | 17.6 – 38.7 ms | 22.7 – 48.4 ms | 21 – 44 |
| PyTorch, CPU | 45.5 – 57.2 ms | 48.6 – 60.9 ms | 16 – 21 |

- Laptop timings vary with temperature, power mode and background load; the range is reported, not the best run.
- ONNX Runtime is 1.3–2.6× faster than PyTorch on the CPU: real time without a GPU is possible.
- PnP costs under 1 ms; almost all time is the network.
- On the 1080p phone video the pipeline took **36 ms per frame (28 FPS)**: the extra time is resizing each
  1080 × 1920 frame and removing lens distortion on the CPU.

## 3. The video camera

Video mode uses a different part of the sensor than photo mode, so the photo calibration does not fit.
`padpose calib-video` picks the sharpest board frame from each of 40 time slices of a 54 s clip:

| | Photo mode (Phase 1) | Video mode |
|---|---|---|
| RMS reprojection error | 0.29 px | **0.21 px** |
| focal length, scaled to a 1280 px long side | 905 px | 1072 px |
| distortion k1, k2 | 0.19, −0.43 | 0.17, −0.38 |

The video image is about 18 % "zoomed in" (the phone crops for its standard stabilisation); the lens distortion agrees.
The board was filmed mostly in the middle of the frame – exactly the region the pipeline uses.

## 4. The video test

A 50 s portrait video (1,490 frames, 30 fps) of the pad on a wooden floor: approach, circle around, a cup put on the pad,
the cup moved by hand, cup removed. The pad still had its AprilTags. For every frame the pipeline:

1. undistorts the frame and cuts out the 4:3 middle (as for the exam photos, 640 × 480);
2. finds the tags in the whole frame → **true pose** (kept only if the tag fit is ≤ 1.5 px);
3. **paints the tags out** – the network never sees them;
4. runs the network + PnP and compares with the true pose.

Steps 2–3 are for grading only and are not included in the timing.

![](img/video_strip.jpg)

| 1,466 graded frames | Baseline | Occlusion-aware |
|---|---|---|
| success (≤ 5° and ≤ 5 % of distance) | 95 % | 95 % |
| median rotation / position error | 1.42° / 1.7 mm | **1.19° / 1.5 mm** |
| rotation error ≤ 2° / 5° / 10° | 70 % / 95 % / 96 % | **77 %** / 95 % / 96 % |
| distance jitter between frames (median) | 1 mm | 1 mm |
| **clear frames (1,095):** median rotation error, wrong poses | 1.17°, 1 | 1.01°, 3 |
| **cup or hand on the pad (371):** correct / wrong / "no pose" | 300 / **71** / 0 | 305 / **51** / 15 |

*"Cup or hand" = frames where either model had fewer than 8 confident keypoints.*

## 5. What the video shows

1. **The exam result holds on video:** trained only on renders, the pose is within 1–2° and 2 mm on most frames.
2. **Occlusion-aware training pays off where it matters:** with the pad half hidden it produces 20 fewer wrong poses
   (71 → 51) and in 15 frames says "no pose" instead of guessing – for a landing system a missing answer is much safer than a wrong one.
3. **On clear frames the two models are close** (1.0° vs 1.2°). On the exam photos (5 places) the baseline was more precise on clear views,
   on this video (1 place) the occlusion model is. No general winner for clear views is claimed.
4. **Remaining failures:** a hand covering more than half of the pad leaves only 4 points; with exactly 4 points PnP has no spare point
   to detect a wrong one. Requiring 5 points would turn most of these into "no pose" – a possible next step,
   to be decided on synthetic validation, not on this video.

![](img/video_compare.jpg)

*Left: baseline. Right: occlusion-aware. Green: prediction. White: true outline from the tags.
Top: cup lifted by hand – baseline 42° wrong, occlusion model 3°. Middle: hand over the pad – baseline 70° wrong,
occlusion model says "no pose". Bottom: cup on the H – the baseline guesses the hidden H corners (red dots on the cup) → 5.6°;
the occlusion model leaves them out → 0.3°.*

## Limits

- One video, one place, one lighting. Neighbouring frames are almost identical, so 1,466 frames are far fewer independent tests;
  counts are reported, no p-values.
- A few motion-blurred frames: the tag detector missed the tags, so they were not painted out (these frames are not graded).
- The video was filmed after all model choices were made; nothing was tuned on it.

## Reproduce

```bash
pip install -e ".[deploy]"
padpose --config configs/pad_a4.yaml export --run runs/baseline_e60
padpose --config configs/pad_a4.yaml benchmark --run runs/baseline_e60 --camera outputs/calib_video/camera.yaml
padpose --config configs/pad_a4.yaml calib-video --video data/raw/video/calib.mov
padpose --config configs/pad_a4.yaml video --run runs/occlusion_e60 --video data/raw/video/demo1.mov --tags inpaint --gif-start 4
```
