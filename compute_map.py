"""Recompute detection metrics from SAVED FILES, without running any model.

Ground truth  : one YOLO .txt per image, one line per box:
                class x_center y_center width height            (numbers 0..1)
Predictions   : one YOLO .txt per image, one line per box:
                class x_center y_center width height confidence
An image whose file is empty (or missing in the prediction folder) has no boxes.

Example (run from the repository folder):
  python compute_map.py --gt test_set/test/labels --pred predictions/strongaug_s0_test --conf 0.40

It prints AP@0.5 for every class, mAP@0.5 (the mean of the class APs),
and precision / recall at the confidence threshold you give.
"""
import argparse
import glob
import os

import numpy as np

CLASS_NAMES = ["glass", "plastic"]   # class 0 = glass, class 1 = plastic
IOU_THRESHOLD = 0.5                  # a prediction is correct if it overlaps a true box by IoU >= 0.5


def read_boxes(folder, has_confidence):
    """Read every .txt in a folder. Returns {image_name: [(cls, x1, y1, x2, y2, conf), ...]}."""
    boxes = {}
    for path in glob.glob(os.path.join(folder, "*.txt")):
        name = os.path.splitext(os.path.basename(path))[0]
        rows = []
        with open(path) as f:
            for line in f:
                parts = line.split()
                if not parts:                       # skip empty lines
                    continue
                cls = int(parts[0])
                x, y, w, h = (float(v) for v in parts[1:5])
                conf = float(parts[5]) if has_confidence else 1.0
                # convert centre + size into corners (left, top, right, bottom)
                rows.append((cls, x - w / 2, y - h / 2, x + w / 2, y + h / 2, conf))
        boxes[name] = rows
    return boxes


def iou(a, b):
    """Intersection over Union of two boxes given as (x1, y1, x2, y2)."""
    inter_w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    inter_h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = inter_w * inter_h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_class(gt, pred, cls, min_conf=0.0):
    """For one class: mark every prediction as true positive (1) or false positive (0).

    Inside each image, predictions are handled from most to least confident.
    Each one takes the not-yet-used true box it overlaps most. If that overlap
    is >= 0.5 it is a true positive, otherwise a false positive.
    Returns ([(confidence, 1 or 0), ...], number of true boxes of this class).
    """
    results, n_true = [], 0
    for name, gt_rows in gt.items():                       # loop over all images
        true_boxes = [r for r in gt_rows if r[0] == cls]
        n_true += len(true_boxes)
        used = [False] * len(true_boxes)
        preds = [r for r in pred.get(name, []) if r[0] == cls and r[5] >= min_conf]
        preds.sort(key=lambda r: -r[5])                    # most confident first
        for p in preds:
            best, best_i = 0.0, -1
            for i, t in enumerate(true_boxes):
                if not used[i]:
                    overlap = iou(p[1:5], t[1:5])
                    if overlap > best:
                        best, best_i = overlap, i
            if best >= IOU_THRESHOLD:
                used[best_i] = True
                results.append((p[5], 1))
            else:
                results.append((p[5], 0))
    return results, n_true


def average_precision(results, n_true):
    """Area under the precision-recall curve (all-point interpolation, as in Pascal VOC)."""
    if n_true == 0:
        return float("nan")
    results = sorted(results, key=lambda t: -t[0])          # most confident first
    tp = np.cumsum([t for _, t in results])                 # true positives so far
    fp = np.cumsum([1 - t for _, t in results])             # false positives so far
    recall = tp / n_true
    precision = tp / np.maximum(tp + fp, 1e-9)
    r = np.concatenate([[0.0], recall, [1.0]])
    p = np.concatenate([[1.0], precision, [0.0]])
    p = np.maximum.accumulate(p[::-1])[::-1]                # make precision never go up again
    steps = np.where(r[1:] != r[:-1])[0]                    # places where recall changes
    return float(np.sum((r[steps + 1] - r[steps]) * p[steps + 1]))


def precision_recall_at(gt, pred, conf):
    """Per-class precision, recall and counts, keeping only predictions with confidence >= conf."""
    out = {}
    for cls, cname in enumerate(CLASS_NAMES):
        results, n_true = match_class(gt, pred, cls, conf)
        tp = sum(t for _, t in results)
        fp = len(results) - tp
        out[cname] = dict(
            precision=tp / (tp + fp) if tp + fp else 0.0,
            recall=tp / n_true if n_true else 0.0,
            tp=tp, fp=fp, fn=n_true - tp,
        )
    return out


def evaluate(gt_dir, pred_dir, conf):
    """All numbers we report: AP per class, mAP@0.5, and mean precision / recall at `conf`."""
    gt = read_boxes(gt_dir, has_confidence=False)
    pred = read_boxes(pred_dir, has_confidence=True)
    ap = {c: average_precision(*match_class(gt, pred, i)) for i, c in enumerate(CLASS_NAMES)}
    pr = precision_recall_at(gt, pred, conf)
    return dict(
        ap50=ap,
        map50=float(np.nanmean(list(ap.values()))),
        precision=float(np.mean([pr[c]["precision"] for c in CLASS_NAMES])),
        recall=float(np.mean([pr[c]["recall"] for c in CLASS_NAMES])),
        per_class=pr,
        conf=conf,
        n_images=len(gt),
    )


def best_threshold(gt_dir, pred_dir):
    """Confidence threshold (0.05 ... 0.95) with the highest mean F1 over the classes.
    Use this ONLY on the validation set."""
    gt = read_boxes(gt_dir, has_confidence=False)
    pred = read_boxes(pred_dir, has_confidence=True)
    best_conf, best_f1 = 0.25, -1.0
    for conf in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pr = precision_recall_at(gt, pred, conf)
        f1s = []
        for c in CLASS_NAMES:
            p, r = pr[c]["precision"], pr[c]["recall"]
            f1s.append(2 * p * r / (p + r) if p + r else 0.0)
        if np.mean(f1s) > best_f1:
            best_conf, best_f1 = float(conf), float(np.mean(f1s))
    return best_conf, best_f1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recompute mAP@0.5 from saved label and prediction files.")
    parser.add_argument("--gt", required=True, help="folder with ground-truth YOLO .txt files")
    parser.add_argument("--pred", required=True, help="folder with predicted YOLO .txt files (with confidence)")
    parser.add_argument("--conf", type=float, default=0.25, help="threshold for precision / recall")
    args = parser.parse_args()

    res = evaluate(args.gt, args.pred, args.conf)
    print(f"images: {res['n_images']}")
    for c in CLASS_NAMES:
        pc = res["per_class"][c]
        print(f"{c:8s} AP@0.5={res['ap50'][c]:.3f}  P={pc['precision']:.3f}  R={pc['recall']:.3f}  "
              f"TP={pc['tp']} FP={pc['fp']} FN={pc['fn']}")
    print(f"mAP@0.5 = {res['map50']:.3f}")
    print(f"mean precision = {res['precision']:.3f}, mean recall = {res['recall']:.3f}  (conf >= {args.conf})")
