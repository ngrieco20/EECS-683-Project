# Task 3: Robustness and Sensitivity Analysis

We tested how reliably the improved Task 2 detector (frozen ResNet-50 features +
RBF SVM, `C=10`, `gamma="scale"`) performs when image conditions change. The
committed model is used through `task2.inference` without retraining, on the same
24 validation images (12 chips, front and back views kept together). Nothing under
`task2/` is modified, and the original images on disk are never changed: every
perturbation is applied in memory.

## Task 3(a): Selected Image Parameters

- **Brightness:** lighting and exposure vary between capture setups. The model's
  normalization uses fixed ImageNet values, so nothing undoes a lighting change.
- **Resolution:** stands in for camera distance and sensor quality. Fine surface
  texture and marking print are exactly what a counterfeit detector should rely on.
- **Orientation:** chips can be placed rotated or photographed mirrored. The
  marking text and pin-1 dot depend on orientation; ResNet features do not
  automatically ignore rotation or mirroring.

## Task 3(b): Levels and Method

The original image is the reference for every parameter. It is evaluated with
**no transform** and must reproduce Task 2's recorded predictions (22/24) or the
run stops. Each parameter is changed on its own; corruptions are never combined.

| Parameter | Levels tested | How (`perturbations.py`) |
|---|---|---|
| Brightness | 0.4, 0.6, 0.8, **1.0**, 1.2, 1.4, 1.6 | `ImageEnhance.Brightness`: pixels × factor, clipped at 255 |
| Resolution | **original**, 240, 120, 60, 30 px short side | Average k×k blocks (k = 8, 16, 32, 64), then resize back to the exact original size |
| Orientation | **0°**, 5°, 15°, 180°, mirror | Rotate about the center, same size, corners filled with the image's mean color; 180° is exact; mirror = left-right flip |

**Why resolution starts at 240 px:** all validation images are 2560×1920. The
model already shrinks the 1920 px short side to 232 px and center-crops 224×224,
so it never sees more than about 1/8 of the original detail. Reducing the image
to anything above 232 px would barely change what the model sees and would
wrongly look like robustness. 240 px (k = 8) is the check that sits just above
that limit, and the later levels go below it. Resizing back to the original size
keeps the framing identical, so only the amount of detail changes.

**Why no 90°/270°:** on a 4:3 image a quarter turn changes which part of the
image falls inside the 224×224 center crop, mixing framing with orientation.

For every image and condition we record the predicted label and the SVM decision
value. The **oriented margin** is the decision value, sign-flipped for authentic
images, so a positive margin means the image is on the correct side of the
boundary and a larger value means farther from it. It is a relative distance, not
a calibrated probability.

## Task 3(c): Results

![Performance vs. image condition](results/robustness.png)

Top row: accuracy and counterfeit recall at each level (dotted line = original
images). Bottom row: each image's oriented margin; points below 0 are misclassified.

| Condition | Accuracy | Precision | Recall | F1 | FP | FN | Changed vs. original |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Original** | **91.67%** | **100.00%** | **80.00%** | **88.89%** | **0** | **2** | — |
| Brightness 0.4 | 95.83% | 100.00% | 90.00% | 94.74% | 0 | 1 | 1 |
| Brightness 0.6 | 87.50% | 88.89% | 80.00% | 84.21% | 1 | 2 | 1 |
| Brightness 0.8 | 91.67% | 100.00% | 80.00% | 88.89% | 0 | 2 | 0 |
| Brightness 1.2 | 87.50% | 88.89% | 80.00% | 84.21% | 1 | 2 | 1 |
| Brightness 1.4 | 91.67% | 90.00% | 90.00% | 90.00% | 1 | 1 | 2 |
| Brightness 1.6 | 79.17% | 72.73% | 80.00% | 76.19% | 3 | 2 | 3 |
| Resolution 240 px | 95.83% | 100.00% | 90.00% | 94.74% | 0 | 1 | 1 |
| Resolution 120 px | 91.67% | 83.33% | 100.00% | 90.91% | 2 | 0 | 4 |
| Resolution 60 px | 41.67% | 41.67% | 100.00% | 58.82% | 14 | 0 | 16 |
| Resolution 30 px | 41.67% | 41.67% | 100.00% | 58.82% | 14 | 0 | 16 |
| Orientation 5° | 91.67% | 90.00% | 90.00% | 90.00% | 1 | 1 | 2 |
| Orientation 15° | 87.50% | 81.82% | 90.00% | 85.71% | 2 | 1 | 3 |
| Orientation 180° | 95.83% | 100.00% | 90.00% | 94.74% | 0 | 1 | 1 |
| Orientation mirror | 95.83% | 100.00% | 90.00% | 94.74% | 0 | 1 | 1 |

With 24 images, one image changes accuracy by 4.2 points; with 10 counterfeit
images, one image changes recall by 10 points. Small differences between levels
are therefore within one or two images.

Full outputs in `results/`: `robustness_summary.csv` (one row per condition),
`robustness_predictions.csv` (one row per image per condition, with chip, front/back
view, decision value, and whether the prediction changed), and `flipped_crops/`
(the 224×224 region the model sees for every changed prediction, next to its
`reference_` version). Crops are skipped for 60 px and 30 px, where more than half
of the images changed and every authentic image is predicted counterfeit.

## Task 3(d): Analysis

TODO (written by the Task 3 author after reviewing the results).

## How to Run

From the repository root, with Python 3.12 and the Task 2 requirements installed:

```bash
python -m pip install -r task2/requirements.txt matplotlib==3.11.2
# Run all conditions; checks the reference matches Task 2 and writes task3/results/.
python -m task3.robustness --dataset '../Larger counterfeit IC detection dataset'
# Check the perturbation functions (no dataset or model weights needed).
python -m unittest discover -s task3/tests
```

The run takes under a minute on CPU and is deterministic: rerunning gives
identical CSV files. Use `--output-dir` to write somewhere other than `task3/results/`.
