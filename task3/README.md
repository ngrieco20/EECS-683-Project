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

**Ranking (within the tested ranges).** Resolution has by far the largest impact,
followed by strong brightening; small rotations have a minor effect, and 180° rotation
and mirroring have almost none.

| Parameter | Worst tested level | Accuracy (original 91.7%, 22/24) | Changed predictions |
|---|---|---|---|
| Resolution | 60 px and 30 px | 41.7% (10/24) | 16 of 24 |
| Brightness | 1.6 | 79.2% (19/24) | 3 |
| Orientation | 15° | 87.5% (21/24) | 3 |
| Orientation | 180° / mirror | 95.8% (23/24) | 1 |

**Resolution.** The model already resizes every 2560×1920 photo to 232 px on the
short side before ResNet-50 sees it, so reducing resolution to 240 px changed only one
near-boundary image. Below that, real detail is lost: at 120 px accuracy holds (91.7%) but
two authentic back views (A-D-64QFP-24B, A-D-64QFP-32B) become false positives, and at
60 px and below every image is classified counterfeit (all 14 authentic images become
false positives; recall is 100% only because nothing is called authentic). The mean margin
of authentic images falls from +0.89 (original) to +0.15 (120 px), −0.51 (60 px) and
−0.84 (30 px). In some images the chip occupies only a small part of the frame (e.g.
A-D-64QFP-24F-D), so at 60 px its markings, surface texture and pins shrink to a few
blurred pixels. ImageNet-trained CNNs rely heavily on texture (Geirhos et al., 2019), so
removing it plausibly changes the features the SVM depends on.

**Brightness.** Predictions changed little across 0.4–1.4 (at most two per level), but
the effect grows at the bright extreme: 1.6 produced three false positives, and the mean
authentic margin fell to +0.27 (from +0.89), versus +0.66 at the darkest level, 0.4.
ResNet's input normalization uses fixed ImageNet statistics, so it does not compensate for
lighting. Brightening also saturates the image: the share of pixels with a channel at 255
rises from 55% to 75% on average at 1.6 (up to 98% for one image). Because the background
is already white, the newly clipped pixels are likely the metal leads, light package
surfaces and edges, erasing detail there (see `results/verification/examples.png`).
Darkening scales pixel values down without clipping, which may explain its milder effect.

**Orientation.** 180° rotation and mirroring reverse the marking text but are lossless
pixel rearrangements, and each changed only one prediction, which suggests the model does
not depend on text direction. Small rotations (5°, 15°) changed slightly more (2 and 3
predictions); because these rotations interpolate pixels and fill the exposed corners,
part of their effect may come from resampling and fill artifacts rather than the angle
itself.

**Direction of errors and security implications.** In these tests no counterfeit was
flipped to authentic: all 52 changed predictions (condition–image pairs) moved toward
"counterfeit" (39 new false positives, and 13 cases where one of the two baseline misses
was caught: 9 for C-T-64QFP-12B, which sits right at the boundary with a margin of
−0.10, and 4 for C-T-28SOP-05B, all from resolution loss). However, the mean counterfeit
margin fell under brightening (+0.45 → +0.34 at 1.6) and 180° rotation (+0.38), and the
baseline miss C-T-28SOP-05B became more confidently wrong under darkening (−0.24 → −0.41
at 0.6) and every orientation change. Stronger or combined perturbations could therefore
plausibly cause missed counterfeits; these tests do not rule out evasion. Two hypotheses
could explain why degradation pushes predictions toward "counterfeit": resurfaced or
remarked counterfeits often lack fine surface texture, so detail loss may resemble them;
or the two classes may differ in how they were photographed (file-name prefixes and
suffixes such as -SM and -D differ between groups, but their meaning is unconfirmed). The
current data cannot separate these.

**Limitations.** The validation set has 24 images from 12 chips, so one image changes
accuracy by 4.2 points and one counterfeit changes recall by 10 points. Outside the
60/30 px collapse, 17 of the 20 changed predictions were back views, mostly images close
to the decision boundary, and the apparent "improvements" (e.g. 95.8% at brightness 0.4)
are single near-boundary images tipping over, not real gains. The perturbations are
simulated, and the validation set was also used to select the Task 2 model, so these
results describe sensitivity on this development set, not performance on the unseen
test set.

**Reference.** Geirhos et al., "ImageNet-trained CNNs are biased towards texture;
increasing shape bias improves accuracy and robustness," ICLR 2019.
[arXiv:1811.12231](https://arxiv.org/abs/1811.12231)

## How to Run

From the repository root, with Python 3.12 and the Task 2 requirements installed:

```bash
python -m pip install -r task2/requirements.txt matplotlib==3.11.2
# Run all conditions; checks the reference matches Task 2 and writes task3/results/.
python -m task3.robustness --dataset '../Larger counterfeit IC detection dataset'
# Check the perturbation functions (no dataset or model weights needed).
python -m unittest discover -s task3/tests
# Independently recompute every result and compare with the CSVs (expects 308/308).
python -m task3.verify_task3 --dataset '../Larger counterfeit IC detection dataset'
```

`verify_task3` shares no code with `robustness.py`: it re-implements the four
perturbations, gets labels through Task 2's own `ICDetector.predict_paths`, and
recomputes every summary metric and all 408 per-image predictions and decision
values. It confirms the computation, not the choice of perturbation definitions.
`results/verification/examples.png` shows one validation image under every condition.

The run takes under a minute on CPU and is deterministic: rerunning gives
identical CSV files. Use `--output-dir` to write somewhere other than `task3/results/`.
