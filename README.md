# Glass or plastic? A YOLO detector tested on my own phone photos

CSCI1409 Deep Learning – Final project, **Option B** (KBTU, Fall 2026). Author: Ayaulym Aitore (GitHub: Ayamourr).

**Question.** Does one change to the training setup, **stronger data augmentation**, make a fine-tuned detector better on my own photos?

**Answer.** No. On my own 132 test photos, stronger augmentation gave **mAP@0.5 = 0.226 ± 0.036** against **0.253 ± 0.003** for the default-settings baseline (3 seeds each). More importantly, *both* models almost never detect plastic on my photos (AP@0.5 for plastic ≈ 0.00): clear plastic bottles are called "glass" and opaque reusable bottles are not detected at all.

## Results

All numbers come from saved prediction files and can be recomputed with `compute_map.py` (see "Reproduce").
Validation = public data (296 images). Test = my own photos (132 images, 59 glass boxes, 122 plastic boxes, 21 photos with no object).

| Model | val mAP@0.5 | **test mAP@0.5** (main metric) | test AP glass | test AP plastic |
|---|---|---|---|---|
| Baseline (default settings) | 0.436 ± 0.003 | **0.253 ± 0.003** | 0.505 | 0.002 |
| Stronger augmentation | 0.424 ± 0.009 | **0.226 ± 0.036** | 0.449 | 0.003 |

Mean ± standard deviation over seeds 0, 1, 2. Per-run numbers: `results/validation_results.csv`, `results/test_results.csv`.

Precision and recall at the confidence threshold chosen on validation (best mean F1, per run, 0.39–0.57) are averaged over the two classes. Baseline: precision 0.170, recall 0.413. Strong augmentation: precision 0.192, recall 0.370. Plastic has precision = recall = 0 in every run, so these means are pulled down; for glass alone (baseline seed 0, threshold 0.49): precision 0.34, recall 0.78.

The decision between the models was made on validation **before** the test set was evaluated (written in the notebook above Step 11).

## Data

### Training and validation (public)
Two Roboflow Universe datasets, both **CC BY 4.0**, merged in my own Roboflow project and exported in YOLOv11 format:

| Source dataset | Author | Full size | Used | Original classes → my class |
|---|---|---|---|---|
| [Glass Computer Vision Dataset](https://universe.roboflow.com/asdasd-boz3q/glass-xrghl) | asdasd | 1,376 images | 1,000 | `Glass` → `glass` |
| [Plastic Management](https://universe.roboflow.com/plastic-waste-management/plastic-management) | Plastic Waste Management | 1,426 images | 1,000 | `Plastic Bag`, `Plastic Bottle`, `Plastic Glass` (= plastic cup) → `plastic` |

- 2000 images (1,000 per source; every image comes from one source, so it holds only glass or only plastic, 3 have no box). Classes merged with Roboflow's *Modify Classes* step.
- Roboflow preprocessing: **Auto-Orient only**, no resizing and no Roboflow augmentation (YOLO augments during training). Exported as YOLOv11 on 17 Dec 2026; the zip is in the [v1 release](https://github.com/Ayamourr/glass-plastic-detector/releases/tag/v1).
- Split by Roboflow 85 / 15 (1700 / 300) → **train 1704, valid 296** after duplicate removal.
- Boxes: train 1182 glass / 1117 plastic; valid 198 glass / 217 plastic.
- Images are small: 224 to 512 px, half of them 256 × 256. Some images carry stock-photo watermarks. Some labels are incomplete (for example, a pile of bags with only one box), see "Limitations".

### Test set (my own)
- **132 photos taken by me with my phone** at home, labeled by hand in a separate Roboflow project (no auto-labeling), folder `test_set/`.
- Committed to this repository on **18 Dec 2026, 03:48–03:53**, before any training (training started on 18 Dec at 13:36 Almaty time; the first line of `results/experiment_log.csv`, 08:50 UTC on Colab's clock, is when that 14-minute run finished). Show with:
  `git log --format="%h %ad %s" --date=iso -- test_set`
- The photos were resized to 1600 px on the long side (`sips -Z 1600`) before the first commit, because the full-size upload kept failing. YOLO labels use relative coordinates, so the boxes did not change.
- No faces, names or GPS data (checked: no GPS tags in any photo).

### Labeling rules (test set)
- One tight box around each object; if partly hidden or cut by the image edge, box the visible part.
- Box **every** glass or plastic object, also small ones in the background.
- `glass`: glass bottles, jars, drinking glasses, glass mugs, broken glass. A glass jar with a plastic lid is `glass`.
- `plastic`: plastic bottles (disposable and reusable), plastic bags, plastic cups, plastic food containers.
- Unclear cases: I label by the real material of the object, which I know because the objects are mine. Hands holding an object are not included in the box.
- Photos with no glass or plastic get an empty label file (21 photos).

### Duplicates and leakage
Every image gets a 64-bit perceptual hash (pHash); two images with ≤ 8 different bits are near-duplicates.
- 4 validation images had a near-twin in train and were **moved to train** (`results/split_fixes.txt`).
- No training or validation image was a near-twin of a test photo.
- Limitation: pHash does not catch rotated copies. The plastic source dataset contains rotated copies of the same photo (file names ending in `_90`, `_180`, `_270`), so the validation score is probably a little optimistic.

## Method

- **Model:** YOLO11n (`yolo11n.pt`, pretrained on COCO), Ultralytics 8.4.216.
- **Baseline:** fine-tuned with the framework's default settings. Only set: 30 epochs, image size 640, batch 16, seed.
- **The one change:** stronger augmentation, everything else identical (same epochs, image size, batch, data, starting weights):

  | setting | default | strong |
  |---|---|---|
  | `hsv_v` (brightness) | 0.4 | 0.7 |
  | `hsv_s` (saturation) | 0.7 | 0.9 |
  | `degrees` (rotation) | 0 | 15 |
  | `translate` (shift) | 0.1 | 0.2 |
  | `scale` (zoom) | 0.5 | 0.8 |

- **Hypothesis (written before training):** the public images are small and clean; my photos are bigger and messier (real rooms, other light, tilted angles). Stronger augmentation should make the model more robust to this gap.
- **Loss:** YOLO's detection loss = box loss (CIoU, how well the box fits) + classification loss (binary cross-entropy per class) + DFL (distribution focal loss, sharpness of box edges). Curves: `results/loss_curves.png`.
- **Threshold:** for each run, the confidence threshold with the best mean F1 on **validation** (0.05–0.95, step 0.01).
- **Metric:** mAP@0.5 = mean over the 2 classes of average precision at IoU ≥ 0.5 (all-point interpolation), computed by my own `compute_map.py` from saved files.

## Error analysis (baseline seed 0, threshold 0.49, all 132 test photos)

| Error type | Count |
|---|---|
| plastic missed (no box with IoU ≥ 0.5) | 63 |
| plastic predicted as glass | 59 |
| glass missed | 13 |
| false box (all predicted as glass) | 31, of which 14 on the 21 photos with no object |

Every one of the 122 plastic objects is either missed or called glass. On my photos the model **never predicts "plastic" with confidence ≥ 0.25**, while on validation it predicts plastic 174 times at its threshold.

Errors grouped by cause (photos inspected by hand, examples by photo number `IMG_xxxx`):

| Cause | Examples | What happens |
|---|---|---|
| Look-alike material: clear plastic bottle | 8466, 8468, 8501, 8556 | clear plastic bottle labeled glass (transparency looks like glass) |
| Plastic type not in training: reusable / frosted / colored bottles | 8489, 8495, 8497, 8500, 8550, 8553 | missed, or labeled glass |
| White plastic bags on the floor | 8502, 8503, 8506, 8511 | missed, or one big glass box |
| Plastic food container | 8543, 8544, 8545 | labeled glass |
| Background: floor / rug edge | 8574, 8576, 8577, 8581, 8585, 8589 | false glass box on a photo with no object |
| Background: slippers, hands | 8580, 8582, 8584, 8593 | false glass box |
| Box on the label only (localization) | 8526, 8527 | glass bottle boxed only around its paper label, IoU < 0.5 |
| Dark light + hand holding the object | 8519, 8521, 8522, 8523, 8524 | glass missed, or the box includes the arm |
| Object cut by image edge / reflections | 8462, 8464, 8488 | glass missed |
| Crowded scene with overlapping objects | 8558, 8559, 8560, 8561, 8562 | several objects missed or merged |

Full list of 166 errors: `results/errors.csv`. Pictures: `results/error_examples.png`.

**Why does plastic fail?** I looked at the training images of the "Plastic Bottle" class in Roboflow: mostly bottles lying on plain grey or white backgrounds and piles of crushed bottles from recycling. My photos show upright, clean bottles, reusable sport/shaker bottles and white bags in real rooms. The model seems to have learned "transparent object → glass" and "crushed / colourful pile → plastic", which does not transfer to my photos. Augmentation (light, rotation, zoom) cannot add object types that are missing from the training data, which explains why the hypothesis failed.

## Negative result
Stronger augmentation did not help: test mAP@0.5 0.226 ± 0.036 vs 0.253 ± 0.003, and it was much less stable across seeds (one seed 0.194, another 0.265). On validation it was also slightly worse (0.424 vs 0.436). The gap between public and own data is about *which objects* appear, not about brightness or angle, so changing brightness and angle does not close it.

## Limitations
- Public training labels are incomplete in places (unboxed objects), which lowers validation scores.
- Validation comes from the same sources as training and contains rotated near-copies, so it overestimates real performance.
- The test set is small (132 photos), taken in one home, with only a few kinds of objects.
- Only one change (augmentation) and 30 epochs were tried; loss curves were still going down at epoch 30.

## System design
A camera above a recycling bin or sorting belt takes a photo of each item; the detector returns boxes with `glass` / `plastic` and a confidence. Items above the threshold are sorted automatically; items below it (or with both classes overlapping) are sent to a person. Because of the plastic failure shown here, this model must **not** be deployed as is: first, photos from the real bin should be collected and labeled for training, then the model re-tested on a separate set of those photos.

## Reproduce

Hardware: Google Colab, Tesla T4 GPU. Libraries: `requirements.txt` (Python 3, ultralytics 8.4.216, torch 2.14.1).

1. Open `glass_plastic_detector.ipynb` in Colab (Runtime → T4 GPU).
2. Put the training zip on Google Drive at `MyDrive/glass_plastic/glass-plastic-detection_Yoooo.zip` (download it from the [v1 release](https://github.com/Ayamourr/glass-plastic-detector/releases/tag/v1)) or change `DRIVE_FOLDER`.
3. Run cells top to bottom. Seeds 0, 1, 2; every run is listed in `results/experiment_log.csv`.

Recompute a test score **without running the model** (from the repository folder):
```bash
python compute_map.py --gt test_set/test/labels --pred results/predictions/baseline_s0_test --conf 0.49
```
Use each run's threshold from `results/validation_results.csv` (for example `strongaug_s2` → `--conf 0.57`). Validation predictions are in `results/runs/<run>/pred_valid`, labels in the training zip (`valid/labels`).

**Trained weights:** `best.pt` of the runs, in the [v1 release](https://github.com/Ayamourr/glass-plastic-detector/releases/tag/v1).

**Demo:** the last section of the notebook (Step 13) runs the chosen model on any uploaded photo.

## Repository contents
```
test_set/                     my own test photos + labels (frozen since 18 Dec 03:53)
glass_plastic_detector.ipynb  the whole pipeline
compute_map.py                metrics from saved files
requirements.txt              exact library versions
results/
  experiment_log.csv          every run
  validation_results.csv      per-run validation numbers and thresholds
  test_results.csv, test_summary.csv
  errors.csv                  every test error
  predictions/<run>_test/     saved test predictions (6 runs)
  runs/<run>/pred_valid/      saved validation predictions
  runs/<run>/results.csv      per-epoch losses and metrics
  loss_curves.png, error_examples.png, data_examples.png, split_fixes.txt
```

## AI-use statement
I used Claude (Anthropic) as an assistant: to explain concepts, to write the first version of the notebook and `compute_map.py`, and to draft this README, the report.
I chose the classes, found and merged the datasets, took and labeled all 132 test photos myself, ran every cell, checked the outputs and inspected the error photos.
