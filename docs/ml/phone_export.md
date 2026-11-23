# Model J on the phone: export, checks, and what the app must do (v0, 24 Nov 2026)

For Waleed (app) and Ali. Written by Claude on 24 Nov 2026. Everything marked VERIFIED was run on Ali's PC on that
day. **Nothing here has been run on a phone yet.**

## 1. What exists now

A folder `models/phone/rumooz_j_v0/` (not in git, because model files never go into git):

| File | What it is |
|---|---|
| `rumooz_j.onnx` | Model J in ONNX format, 11,577,492 bytes, float32, opset 17 |
| `labels.json` | The 100 words in the model's output order: index, word id, English, Urdu, Roman Urdu |
| `test_vectors.json` | 9 recorded signs with the input, the points the app must make from it, and the model's answer |
| `parity_100.npz` | 100 inputs and expected outputs (used by our own check) |
| `export_info.json`, `onnx_check.json` | Where the file came from, and the results of the checks |

**Why ONNX:** it is made on Windows with what we already have, and ONNX Runtime has Android and Flutter packages
(for Flutter: `flutter_onnxruntime`). If you would rather use TFLite, say so: the ONNX file can be converted, and
the checks below can be repeated.

**Which weights (important):** v0 holds the weights of ONE training run: `ctrl`, seed 0, of the 23 Nov grid
(Model J fine-tuned on 2 examples per word; 44% first guess right on the HFAD test signer). It is for wiring the app
and for speed tests. It is **not** the final product model: that one is trained later and exported with the same
script.

## 2. What the model takes and gives

- **Input** `points`: float32, shape `[1, T, 27, 2]`. T = number of frames at **25 frames per second**. For each
  frame, 27 points, each x then y. A point that was not found = `NaN` for both numbers.
- **Output** `logits`: float32 `[1, 100]`, and `probs`: float32 `[1, 100]` (they add up to 1). Position i is word i
  of `labels.json`. Show the 3 largest `probs`.
- One call per recorded sign (the whole sign at once). T can be any length from 1 frame up.

Centring, scaling and the handling of missing points are **inside** the model file. The app must not do them.

## 3. What the app must do before it calls the model

The exact code to copy is `scripts/phone_reference.py` (plain Python, about 100 lines, no libraries). In words:

1. **Run MediaPipe Holistic on every camera frame.** Keep 75 points: pose 33, then left hand 21, then right hand
   21. Use x and y exactly as MediaPipe gives them (fractions of the frame width and height). Keep the frame's time
   stamp. If the pose or a hand was not found, its points are "missing".
2. **Pick 27 of the 75 points**, in this order (positions in the 75-point list):
   `0, 2, 5, 11, 12, 13, 14, 33, 37, 38, 41, 42, 45, 46, 49, 50, 53, 54, 58, 59, 62, 63, 66, 67, 70, 71, 74`
   (nose, two eyes, two shoulders, two elbows, then 10 points of the left hand and 10 of the right).
3. **Make the frame look 16:9.** For a frame of width W and height H with a = W / H:
   - if a is smaller than 16/9 (a phone held upright, or a 4:3 camera): `x = 0.5 + (x - 0.5) * a / (16/9)`, y stays;
   - if a is larger: `y = 0.5 + (y - 0.5) * (16/9) / a`, x stays;
   - if a equals 16/9: nothing changes.
4. **Put the frames on a 25 fps grid** that starts at the first frame: for each grid time, take the frame before
   and the frame after. A point that exists in both is the straight line between them. A point that is missing in
   either one takes the value of the nearer frame (which may be "missing").
5. **Call the model** with the result as `[1, T, 27, 2]`, `NaN` for missing.

Things that are easy to get wrong:

- **Left and right.** "Left hand" must be the signer's own left hand, as MediaPipe Holistic reports it on a
  normal (not mirrored) picture. A front camera preview is usually mirrored: give MediaPipe the picture that is
  not mirrored, or the two hands will be swapped.
- **Use the real time stamps** of the frames, not "frame number divided by 30". Phone cameras drop frames.
- **Do not smooth, fill or clip the points.** A hand that MediaPipe did not find stays missing.

## 4. How to check the app's copy (do this before trusting any result)

`test_vectors.json` has 9 signs. For each one:

- `frames75`, `times_s`, `width`, `height`: what MediaPipe gave (null = missing);
- `points27`: what steps 2 to 4 must produce from them (same number of frames, same missing points, numbers equal to
  6 decimal places);
- `logits` and `top3`: what the model must answer (logits equal to about 3 decimal places; the same 3 words).

Six vectors are real clips of the HFAD signer (25 fps, 640 × 480). Three are the same clips with made-up phone
timing (about 30 fps with uneven gaps, a 1080 × 1920 frame, a hand lost for a few frames), so that every step is
exercised. For those three the predicted word means nothing: they only check the arithmetic.

Load the file in a small test in the app, run your own steps 2 to 4 and the model, and compare. If all 9 match,
the app's copy of the pipeline is right.

## 5. Calling the model from Flutter (sketch, NOT RUN by us)

From the `flutter_onnxruntime` documentation (read 24 Nov 2026); we have no Flutter on this PC, so this is untested:

```dart
import 'dart:typed_data';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

final ort = OnnxRuntime();
final session = await ort.createSessionFromAsset('assets/models/rumooz_j.onnx');

// flat: T * 27 * 2 numbers, frame by frame, point by point, x then y; double.nan for a missing point
final input = await OrtValue.fromList(Float32List.fromList(flat), [1, T, 27, 2]);
final outputs = await session.run({'points': input});
final probs = await outputs['probs']!.asList();   // 100 numbers, order of labels.json
```

## 6. The speed test we need from a real phone

On Ali's PC, one processor thread, ONNX Runtime 1.32.0 (VERIFIED 24 Nov; a PC is not a phone):

| Sign length | Frames at 25 fps | Model time (median) |
|---|---|---|
| 1 second | 25 | 16 ms |
| 2 seconds | 50 | 32 ms |
| 3 seconds | 75 | 49 ms |
| 4 seconds | 100 | 69 ms |

(The PyTorch model, measured earlier on the same laptop, took 37 ms for 2 seconds and 77 ms for 4 seconds on one
thread: `results/analysis_review_trackA/REVIEW_trackA.md`.)

Please measure on the phone and send back:

1. The phone model and Android version.
2. **MediaPipe Holistic time per frame** (median over about 200 frames), the camera resolution used, and how many
   frames per second it reaches. This is expected to be the slow part.
3. **Model time for one sign** of 25, 50, 75 and 100 frames (median of 50 calls each, after 5 warm-up calls). The
   inputs of `test_vectors.json` can be used.
4. **Time from the end of a sign to the words on screen.**
5. The size the app grows by.

## 7. What is checked, and what is not

**VERIFIED on the PC (24 Nov 2026):**

- The app steps of `phone_reference.py` give the same points as the training code (`rumooz_ml/dataset.py`): no
  difference at all on the 100 HFAD clips, on 20 made-up phone recordings, and on 40 real clips of another frame
  rate and shape (29.97 fps, 1080 × 1920).
- The export gives the same scores as the training model: largest difference 0.00002 on 100 clips.
- The ONNX file run by ONNX Runtime gives the same first guess as PyTorch on 100 of 100 clips (largest difference
  0.00003), and the same top 3 on all 9 test vectors.
- It reproduces the run's recorded score on the HFAD signer: 44 of 100 first guesses right.
- It accepts 1 to 300 frames, and a clip in which every point is missing, without breaking.

**NOT VERIFIED (needs the phone, or a decision):**

- **Speed and memory on a phone.**
- **Whether the phone's MediaPipe gives the same points as ours.** The model was trained on points from the old
  MediaPipe Holistic (`mp.solutions.holistic`, model complexity 2, mediapipe 0.10.21 on a PC;
  `docs/ml/specs/data_format.md`). The newer interface is the Holistic Landmarker "task", which the MediaPipe
  documentation lists for Android (read 24 Nov 2026). Which of the two the app can run is Waleed's call and is
  still open. On the same videos, on a PC, the newer one cost a little accuracy: reciprocal
  rank −0.015 (threshold 0.013), first guess right 45.3% → 43.8% on HFAD (`results/analysis_hfad_rep/REP.md`, Q1).
  What a phone adds on top (a lighter model, the graphics chip, dropped frames) is not known. **Test:** record the
  same 10 signs on the phone, save the points the app got, and send the videos and points; we run our extractor on
  the same videos and compare.
- **Swapped and collapsed shoulders.** In two sets that did not come from our own extractor, the tracker gives the
  left side as the right one for a few frames, hands included, and the two shoulders fall onto one point at the
  moment it switches (0.6% to 0.8% of frames; `docs/ml/HFAD_REP12_PLAN.md` §9a). The phone test set is one of them.
  Whether the app's tracker does this is not known; the points saved in the test above will show it. A quick check
  in the app: the left shoulder (pose point 11) should always be on the picture's right of the right shoulder
  (point 12) for a signer who faces the camera.
- **Where a sign starts and ends in the app** (a button, or automatic). The training clips are cut close to the
  sign; the HFAD test clips are whole short videos with a little rest at both ends.
- **The weights are a float16 copy** of the run's model. Against the scores the Kaggle run itself saved, the first
  guess is the same on 99 of 100 clips (largest score difference 0.17). The final model will be exported from
  full-precision weights.
- **The Flutter code of section 5** was not run.

## 8. How to make the files again

Set-up once (the training environment `.venv` is not changed; `onnx` and `onnxruntime` live in their own
environment):

```
py -3.12 -m venv .venv-export
.venv-export\Scripts\python -m pip install onnx onnxruntime numpy
```

Export and check:

```
.venv\Scripts\python -I scripts\phone_export.py --run results\kaggle_alifsayali_rumooz-arm-ft\results\arm_grid\ctrl__shots-2__seed-0 --out models\phone\rumooz_j_v0
.venv-export\Scripts\python -I scripts\phone_check_onnx.py --dir models\phone\rumooz_j_v0
```

Versions on 24 Nov 2026: torch 2.14.1+cpu, onnx 1.23.2, onnxruntime 1.32.0, numpy 2.5.4 (`.venv`) and 2.5.5
(`.venv-export`). ONNX file SHA-256 starts `fdc1b6d3ae0ecb6d` (the full value is in `export_info.json`).
