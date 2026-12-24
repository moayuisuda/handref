# Finger occlusion experiments

When the thumb overlaps another finger in the image, which segment is closer to the camera? This directory contains diagnostics, labeled comparisons, and training experiments for that question.

The [camera tracker](../../src/tracking/occlusion/tracker.ts) uses [a learned neighbor model](../../src/tracking/occlusion/orderModel.json) and the previous frame’s supported ordering to constrain the pose fit. Preset poses bypass the camera tracker. The image contour experiment is available only in development.

## Recording diagnostic

Run from the repository root after `npm ci`. Use a [local camera export](../README.md#recording-replay) with one visible hand.

```sh
npm run bench-recording -- /path/to/hand-tracking.json
```

You can pass multiple JSON paths. Each recording must contain one continuously visible hand of the same side. For two hands, use [recording replay](../README.md#recording-replay).

[The diagnostic](recordings.ts) groups overlaps by finger. The same frame can contribute to more than one finger. The `limit` column is the projected distance between segment axes divided by the sum of their radii. A limit of 0.5 selects strong overlaps. A limit of 1 includes possible contact.

| Output | Meaning |
| --- | --- |
| `overlap` | Number of observations that pass the overlap filter |
| `rawFront`, `trackedFront`, `singleFront` | Thumb-in-front counts from detector depth, a continuous fit, and an independent fit per frame |
| `both`, `pairFront` | Cases where both candidate orders were achieved, and cases where the lower-cost fit favors the thumb in front |
| `rawMm`, `trackedMm` | Median depth difference in model-scale millimeters. Positive values place the thumb closer to the camera. |
| `costMargin` | Median candidate cost difference. Positive values favor the thumb in front. |

This diagnostic replays landmarks through the fitter. It has no camera pixels or labeled depth, so these counts describe predictions and cannot establish their accuracy.

## Labeled photo comparison

Prepare the [FreiHAND evaluation directory](../README.md#freihand-evaluation), including the detection cache. Install FFmpeg and make sure `ffmpeg` is on the system path. The default directory is `bench/data/freihand/`. Set `FREIHAND_DIR` to override it for this comparison.

```sh
npm run bench-occlusion
```

[The comparison](compare.ts) selects an overlapping finger segment per image and fits two candidates with opposite depth orders. It compares the fit scores and image gradients along the rendered boundary. Shuffling photos provides a negative control. The five folds are grouped by photo index, so the result does not establish performance on unseen people.

The reference order comes from annotated 3D segments. Other fingers or objects can occlude the same area. Report the number of eligible examples and both depth directions separately.

## Historical contour comparison

To evaluate HaGRID, supply your own `bench/occlusion/peace-order.json` for [hagrid.py](hagrid.py). Map image IDs without extensions to `1` for thumb in front, `-1` for thumb behind, or `null` for an unclear case. The original labels are private.

The following [junction experiment](junctionCases.ts) scored visibility on the rendered hand. These are recorded results from an earlier experiment, separate from the FFmpeg comparison above. Each cell shows correct cases over evaluated cases.

| Sample | Joint fit | Joint fit with contour evidence |
| --- | ---: | ---: |
| HaGRID | 63/77 | 67/77 |
| HaGRID, thumb behind | 6/8 | 5/8 |
| FreiHAND | 231/236 | 230/236 |
| FreiHAND, thumb behind | 108/111 | 107/111 |

The overall HaGRID gain came with a loss on its eight thumb-behind cases. These single-image counts do not measure tracking jitter or time to recover from an incorrect ordering.

## Training and further experiments

The application already includes the trained model. To rebuild it, prepare the FreiHAND training annotations and the whole-hand detection cache following the [experiment log](experiments.zh.md). The training root must contain `training_K.json`, `training_xyz.json`, `whole-detections/truth.json`, and `whole-detections/detections.json`. The manifest identifies training photos by their paths under `training/rgb/`.

```sh
D=/absolute/path/to/training-root
node --input-type=module -e 'import { runnerImport } from "vite"; await runnerImport("/bench/occlusion/exportOrder.ts")' -- "$D"
```

This overwrites `src/tracking/occlusion/orderModel.json`. [Sample selection](orderPrior.ts) groups background variants by pose ID and uses the first 85% of IDs for training. Keep raw photos, detection caches, and checkpoints outside the repository.

The [original experiment log in Chinese](experiments.zh.md) preserves the data preparation commands, Python environments, seeds, sample splits, negative controls, and results for the local patch, whole-hand, segmentation, temporal, and contour studies. Python and the training datasets are optional for the application and its regression tests.
