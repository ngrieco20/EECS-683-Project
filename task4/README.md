# Task 4: Failure Analysis and Security Implications

We studied where and why the improved Task 2 detector (frozen ResNet-50 features + RBF
SVM, `C=10`, `gamma="scale"`) fails. Nothing under `task2/` or `task3/` is modified:
Task 4 only imports their code and reads their recorded results.

**Where the failures come from.** The final model makes only 2 errors on the 24
validation images, both false negatives. To find false positives and more real failures,
we use three clearly separated sources (column `source` in every CSV):

| Source | What it is | Margin available? |
|---|---|---|
| `validation` (final SVM) | The committed model on the 24 validation images, plus its **near misses**: the 3 correct images per class closest to the boundary | Yes |
| Earlier versions (column `earlier_lr_wrong`) | Task 2's four earlier **logistic-regression** versions (baseline, tuning, cropping, combined) on the same 24 images, read from `task2/results/validation_predictions.csv` | No (only labels were saved) |
| `heldout_fold` | The same SVM settings refit on Task 2's five chip-grouped training folds, so each of the 88 training images is predicted by a model that **never saw its chip** | Yes |

**Two checks guard every run.** The script stops unless (1) the committed model
reproduces Task 2's recorded validation predictions, and (2) the five refit folds
reproduce Task 2's recorded mean cross-validation accuracy, **0.8819444**
(`task2/model/metadata.json`). Both pass. That is strong evidence the folds and features
are exactly Task 2's.

Held-out-fold errors are failures of the *method* on unseen chips, not of the final
model (which trained on these images). They come from models trained on about 70 images,
and the settings were chosen on these same folds, so treat them as real but slightly
optimistic. They are never mixed into the 22/24 validation result.

Part names (CY8C27443, Si8902B, ADC0832, AD7606, ...) were **read from the chip
markings in the photos**. File names contain no part numbers. Package (e.g. `08DIP`) and
the prefix letters are read from file names; we do not assume what the prefix letters or
the `-SM`/`-D` suffixes mean.

## Task 4(a): Incorrectly Classified Images

All rows are in `results/failure_cases.csv`; the eight in `results/failures.png` show the
full photo, the 224×224 region each model actually saw, and the nearest training image.
Oriented margin > 0 means the correct side of the boundary.

| Image | True | Predicted | Source | Oriented margin | 3 nearest training images | Same package in that model's training data (authentic / counterfeit chips) |
|---|---|---|---|---:|---|---|
| C-T-28SOP-05B (back) | Counterfeit | Authentic | final SVM **FN** | −0.24 | 3 of 3 authentic (A-J-28SOP-03B, 02B, 01B) | 3 / 1 |
| C-T-64QFP-12B (back) | Counterfeit | Authentic | final SVM **FN** | −0.10 | 2 of 3 authentic (nearest is its counterfeit sibling C-T-64QFP-13B) | 14 / 5 |
| A-D-16SOIC-06F / 06B | Authentic | Counterfeit | earlier LR **FP** (tuning, cropping, combined); final SVM correct | +0.38 / +0.39 | 1 of 3 authentic | 1 / 2 |
| C-O-08DIP-38B | Counterfeit | Authentic | earlier LR **FN** (baseline, cropping); final SVM correct | +0.19 | 2 of 3 authentic | 10 / 5 |
| A-D-16SOIC-07B / 07F | Authentic | Counterfeit | held-out **FP** | −0.83 / −0.48 | 0 and 1 of 3 authentic | **0 / 2** |
| C-T-08DIP-11B / 11F | Counterfeit | Authentic | held-out **FN** | −0.94 / −0.82 | 3 of 3 authentic (ADC0832s) | 10 / 4 |
| C-T-64QFP-13B / 13F | Counterfeit | Authentic | held-out **FN** | −0.78 / −0.55 | 3 of 3 authentic | 9 / 3 |
| C-T-28SOP-04B / 04F | Counterfeit | Authentic | held-out **FN** | −0.50 / −0.30 | 3 and 2 of 3 authentic | **2 / 0** |
| C-T-64QFP-42B | Counterfeit | Authentic | held-out **FN** | −0.10 | 2 of 3 authentic | 9 / 3 |
| C-T-64QFP-43F | Counterfeit | Authentic | held-out **FN** | −0.06 | 3 of 3 authentic | 13 / 3 |

Held out, the method makes 10 errors on 88 training images (8 FN, 2 FP) from 6 chips;
fold accuracies are 0.833, 1.000, 1.000, 0.889 and 0.688 (`results/fold_accuracy.csv`).
Front and back of one chip are not independent: 4 of the 6 chips fail on both views.

**Likely reasons (hypotheses supported by the nearest-image and count columns):**

1. **The part was seen mostly or only with the other label.** This explains 8 of the 10
   held-out errors and the worst validation miss:
   - *CY8C27443 (28SOP).* Training had 3 authentic chips and 1 counterfeit for the final
     model; when C-T-28SOP-04 is held out, its fold has **no** counterfeit 28SOP at all.
     Both counterfeits are called authentic, and their nearest images are the authentic
     A-J-28SOP chips.
   - *Si8902B (16SOIC).* When authentic A-D-16SOIC-07 is held out, its fold contains **no**
     authentic 16SOIC, only two counterfeit C-E-16SOIC chips, which are its nearest
     images. Both views become false positives. Its sibling A-D-16SOIC-06 is the final
     model's closest-to-boundary authentic chip and was a false positive for three earlier
     versions.
   - *ADC0832 (08DIP) and AD7606 (64QFP).* By the markings, C-T-08DIP-11 is the only
     counterfeit ADC0832 among 10 authentic ones, and C-T-64QFP-13's sibling (12) is in
     validation, so its fold has no other AD7606. All three nearest images are authentic.
2. **Unmarked back views.** C-T-64QFP-12B's front is classified correctly; only the back
   fails, narrowly (−0.10). QFP backs carry no marking, and 2 of its 3 nearest images are
   authentic 64QFP backs. This only partly supports the "generic authentic back"
   hypothesis: its single nearest image is its own counterfeit sibling.
3. **Hard for the whole approach.** All five Task 2 versions (four logistic-regression,
   one SVM) miss C-T-28SOP-05B and C-T-64QFP-12B, so these are not one model's quirk.
4. **Near the boundary.** C-T-64QFP-42B (−0.10) and 43F (−0.06) are small-chip (`-D`)
   STM32 photos with unusual capture (gray background, rotated chip); they could flip
   either way.

## Task 4(b): Visual Characteristics Behind the Decisions

We cannot see inside the model, so each claim below names its evidence.

- **The model mostly recognizes *which part* it is looking at, not counterfeit defects**
  (hypothesis, strongly supported). Nearest training images are almost always the same
  part (same package shape, pin style, marking layout). In 8 of 10 held-out errors, that
  part had no training example of the true class. A small dataset where several parts
  appear in only one class lets "this looks like part X" stand in for "this is genuine."
- **Markings are visible to the model on close-up photos, but legible markings are not
  enough.** `results/same_part.png` shows that on `-SM` images the chip spans about
  170–270 px of the 224 px view (median 209 px on training images), and the codes are
  readable: authentic ADC0832 reads `98ZDF3G3`, the counterfeit `92AET6G3`. Yet the
  held-out model still calls that counterfeit authentic with margin −0.82. On `-D` images
  the chip spans only about 36–85 px (median 51 px), so text is tiny or unreadable.
- **Surface, pins and package.** In `same_part.png` the counterfeit ADC0832 has a round
  pin-1 dimple that the authentic one lacks; the authentic and counterfeit CY8C27443
  differ in lot code (`2001 603161` vs `TWN1927 613508`) and pin color (gold-toned vs
  silver); the Si8902B pair differs in date/lot code (`1942AFL05X` vs `1335AFL0A4`). These are
  differences a person can see; we have no test showing the model uses them.
- **Class imbalance by package (from file names).** 48QFP appears only as counterfeit
  (3 chips); 64QFP is 17 authentic vs 6 counterfeit; 16SOIC is 2 vs 3. Image size is
  **not** a shortcut: 111 of 112 images are 2560×1920 (one authentic is 2465×1920).
- **Masking test: chip vs. background** (`results/masking.csv`, `masking_summary.csv`).
  We located the chip with Task 2's label-free `crop_chip` (110 of 112 images; it found
  no chip in C-O-08DIP-48B and C-T-64QFP-41B, which are left out), then filled either the
  chip box or everything outside it with the background color.

  | Condition | Validation correct (final SVM) | Held-out correct (fold models) |
  |---|---:|---:|
  | Original | 22 / 24 | 76 / 86 |
  | Background hidden | 20 / 24 | 71 / 86 |
  | Chip hidden | 10 / 24 | 30 / 86 |

  Hiding the background changes little; the 7 images it flips are all authentic `-D`
  photos (A-D-16SOIC-06F/B, five A-O-08DIP views), and it fixes none. Hiding the chip makes
  **every** image counterfeit, so chip-hidden accuracy equals the counterfeit share. The
  decision depends mainly on the chip region, and an image *without* a recognizable chip
  defaults to "counterfeit." That also explains C-O-08DIP-47F: only about 20% of its chip
  falls inside the model's view (`chip_fraction_in_view` = 0.20), yet it is called
  counterfeit with margin +0.98. That is a missing-chip default, not a background cue. Caveat:
  the uniform fill is itself unusual input, and Task 3 showed unusual inputs drift toward
  "counterfeit."

## Task 4(c): Attacker's Perspective

**Threat model.** What an attacker can exploit depends on who takes the photo:
(1) **inspector-controlled capture**, where the attacker controls only the physical part;
(2) **seller-supplied photos**, where the attacker also controls lighting, framing and
which view is shown. We describe weaknesses at a high level only; we did not build or
test attacks.

| Limitation (evidence) | How it could be exploited | Defense |
|---|---|---|
| Decisions follow part identity; parts seen mostly as authentic pull counterfeits toward "authentic" (4(a), 8 of 10 held-out errors) | A clean clone of a part type that the training data shows mostly as genuine is the most likely to pass, in either threat model | Collect authentic **and** counterfeit examples of every part; flag parts with few counterfeit examples |
| Legible but wrong markings were not enough (ADC0832, −0.82) | Remarked parts with plausible-looking codes are not reliably caught | Add a separate marking check (OCR against manufacturer date/lot formats) |
| Unmarked back views are weaker (both final-model misses are backs) | Submitting only back views | Require a front view; decide per chip, not per image |
| Small-chip photos (`-D`) leave 36–85 px of chip; near-boundary failures 42B/43F are `-D` | With seller-supplied photos: shooting from farther away | Inspector-controlled, fixed-distance capture; reject images where the chip is too small |
| Margins drift under capture changes (Task 3: brightening to 1.6 cut the mean authentic margin from 0.89 to 0.27; 180° rotation lowered the mean counterfeit margin from 0.45 to 0.38) | With seller-supplied photos: choosing lighting/orientation that moves a near-boundary part across | Standardized lighting; send low-margin cases to manual review |
| Missing chip defaults to "counterfeit" (masking test) | Not an evasion route: it causes false alarms, not missed counterfeits | Keep it as a safe default, but reject images with no detected chip |

The counterfeit types usually discussed for ICs (recycled, remarked, cloned) are
background context here; this dataset does not label which type each counterfeit is.

## Limitations

- Validation is 24 images from 12 chips; the final model makes 2 errors. Held-out-fold
  results add 10 errors from 6 chips but come from refit models, not the final one.
- Because most parts appear in only one class, this dataset cannot show how much of the
  91.7% validation accuracy comes from part recognition rather than counterfeit-specific
  cues.
- Nearest images use Euclidean distance on the 2048-dimensional features, the geometry
  of the RBF kernel; the SVM weights only its support vectors, so this is evidence of
  similarity, not a full explanation of the decision.
- `chip_fraction_in_view` and chip size assume a square box around the chip, so they are
  approximate for rectangular packages.
- The four earlier logistic-regression versions saved labels only, so they have no margins.

## Report Paragraph (paste-ready)

> The final detector misclassified 2 of 24 validation images, both counterfeit back views
> (C-T-28SOP-05B, margin −0.24; C-T-64QFP-12B, −0.10), which all four earlier versions
> also missed. To find false positives we refit the same SVM on Task 2's five chip-grouped
> training folds (reproducing the recorded 0.8819 CV accuracy), giving 10 held-out errors
> on 88 images (8 FN, 2 FP). Nearest-neighbour analysis shows a consistent cause: in 8 of
> the 10 errors the chip's part was represented in training only or mostly by the opposite
> class, and its nearest training images were that part. The model therefore appears to
> recognize part identity (package, pins, marking layout) more than counterfeit-specific
> defects; a counterfeit ADC0832 with a visibly different date code was still called
> authentic (−0.82). A masking test shows decisions depend on the chip region, not the
> background: hiding the background kept 20 of 24 validation images correct, while hiding
> the chip turned every image into "counterfeit." For an attacker, the weakest points are
> clean clones of part types with few counterfeit examples, back-only or distant photos,
> and seller-controlled lighting that moves near-boundary parts. Defenses include
> collecting counterfeits for every part, a separate marking check, front-view and
> fixed-distance capture, and manual review of low-margin cases. Because most parts
> appear in only one class, this dataset cannot show how much of the 91.7% validation
> accuracy comes from part recognition rather than counterfeit-specific cues.

## How to Run

From the repository root, with the Task 2 environment (matplotlib as for Task 3):

```bash
python -m task4.failures --dataset "../Larger counterfeit IC detection dataset"
```

Runs in about a minute on CPU. Options: `--output-dir` (default `task4/results`),
`--weights-cache`, `--device`, and `--skip-masking` to skip the masking test. Outputs:

| File | Contents |
|---|---|
| `failure_cases.csv` | Every failure and near miss: source, labels, margin, earlier-version errors, 3 nearest training images, same-package training counts, chip geometry |
| `oof_predictions.csv`, `fold_accuracy.csv` | Held-out predictions for all 88 training images; per-fold accuracy |
| `masking.csv`, `masking_summary.csv` | Margins with the chip or the background hidden |
| `failures.png` | Gallery: full photo, model inputs, nearest training image |
| `same_part.png` | Same part, authentic vs counterfeit: full-resolution close-up and the 224 px model view |
