# Task 2: Detection Performance Improvement

We kept Task 1's frozen ResNet-50 feature extractor and tested classifier tuning,
image cropping, their combination, and an RBF support vector machine (SVM).
The SVM was the best method: it correctly classified 22 of 24 validation images,
compared with 21 for the baseline. Task 1 files are unchanged.

## Methods

- **Baseline:** original images, 2,048 ResNet features, and logistic regression.
- **Tuning:** logistic regression searches `C` in {0.01, 0.1, 1, 10, 100} and
  class weighting in {none, balanced}. The selected settings were `C=0.1`, balanced.
- **Cropping:** locate the largest dark component, crop a square around it with
  an 18% margin, then apply the usual ResNet preprocessing. Unreliable detections
  use the original image. The classifier remains baseline logistic regression.
- **Combined:** cropping plus the same logistic regression search; selected
  settings were `C=1`, balanced.
- **RBF SVM:** searches `C` in {0.1, 1, 10, 100}, `gamma` in {scale, 0.0001,
  0.001, 0.01, 0.1, 1}, class weighting in {none, balanced}, and feature scaling
  in {none, standardization, L2 normalization}. The winner uses **`C=10`,
  `gamma="scale"`, no class weighting, and no feature scaling or chip cropping**.

All methods use the same 88 training and 24 validation images. Front/back views
of a chip stay together. Hyperparameters are selected using five grouped folds
within training data: counterfeit F1 for logistic regression and accuracy for SVM.
The split reproduces Task 1's procedure and baseline scores.

## Performance

| Metric | Baseline | Tuning | Cropping | Combined | RBF SVM |
|---|---:|---:|---:|---:|---:|
| Accuracy | 87.50% | 83.33% | 79.17% | 83.33% | **91.67%** |
| Precision | 100.00% | 80.00% | 77.78% | 80.00% | **100.00%** |
| Recall | 70.00% | 80.00% | 70.00% | 80.00% | **80.00%** |
| F1 | 82.35% | 80.00% | 73.68% | 80.00% | **88.89%** |

SVM detects one additional counterfeit without adding false alarms.
Tuning and cropping did not improve accuracy.
The two remaining misses are `C-T-28SOP-05B-SM.png` and `C-T-64QFP-12B-SM.png`.

Additional exploratory results are retained below for transparency, though their
separate pipelines and search outputs were removed to keep the submission small.

| Additional experiment | Validation accuracy |
|---|---:|
| Feature scaling/PCA search with logistic regression | 87.50% |
| LBP texture alone | 83.33% |
| ResNet + LBP | 83.33% |
| SVM + cropping | 79.17% |
| SVM + PCA | 83.33% |
| SVM + LBP | 91.67% (same predictions as plain SVM) |
| SVM + cropping + LBP | 83.33% |
| Finer plain SVM tuning (288 settings) | 83.33% |

## How to Run

From the repository root, use Python 3.12 and install
`python -m pip install -r task2/requirements.txt` in your virtual environment.
ResNet weights download on first use; subsequent runs reuse the local cache.

```bash
# Reproduce all five methods and verify their recorded predictions.
python -m task2.compare --dataset '../Larger counterfeit IC detection dataset'
# Refit only the winning SVM; saves task2/local/reproduced_svm.joblib.
python -m task2.reproduce --dataset '../Larger counterfeit IC detection dataset'
# Verify the included winning model on the 24 validation images.
python -m task2.evaluate --dataset '../Larger counterfeit IC detection dataset'
# Save validation errors with paired-side predictions.
python -m task2.evaluate --dataset '../Larger counterfeit IC detection dataset' --show-errors
# Classify new images: 0 = authentic, 1 = counterfeit.
python -m task2.predict IMAGE_FOLDER
# Run lightweight crop, split, and model-interface checks.
python -m unittest discover -s task2/tests
```

## Where to Find the CSVs and Misclassified Images

All paths below are relative to the **repository root**, not the dataset folder.

| Output | Location | When it is written |
|---|---|---|
| Full validation classification CSV (all 24 images) | `task2/local/verification.csv` | Every `task2.evaluate` run; use `--output PATH` to change this CSV's location. |
| Misclassified-image CSV (errors only, with paired-side predictions) | `task2/results/misclassified.csv` | Every run of `evaluate`, `compare`, or `reproduce` with `--show-errors`. |
| Misclassified-image gallery | `task2/results/misclassified/index.html` | Every run of `evaluate`, `compare`, or `reproduce` with `--show-errors`. |
| Full five-method classification CSV | `task2/local/comparison/validation_predictions.csv` | Every `task2.compare` run. |
| Five-method metrics CSV | `task2/local/comparison/comparison.csv` | Every `task2.compare` run. |

**To see the misclassified images, open `task2/results/misclassified/index.html`
in a web browser.** The images are embedded in that HTML file; there are no
separate PNG/JPG copies in the folder. The original dataset images stay unchanged.
The gallery and error CSV always use the fixed locations above, even when
`evaluate --output` changes the full classification CSV's destination.

`--show-errors` is available on `evaluate`, `compare`, and `reproduce`. Open
`task2/results/misclassified/index.html` to view each error's image, filename,
actual label, predicted label, and the paired front/back image's predicted label.
Paired predictions come from the same validation run and method, even when that
side was classified correctly. Comparison reports include errors for all five
methods and identify the method. A missing or ambiguous pair is marked unavailable.

Each flagged run replaces `task2/results/misclassified.csv` and the single gallery
in `task2/results/misclassified/`. Images are embedded in the HTML, so stale image
copies cannot accumulate. With zero errors, the CSV contains headers only and the
gallery says there are no misclassified images. Runs without the flag leave the
last error report untouched. Existing classification CSVs are still produced.

Other outputs go to ignored `task2/local/`; commands preserve the included model and
recorded results. `results/comparison.csv` and `results/validation_predictions.csv`
contain the five-method metrics and predictions. Run settings are in
`results/run_metadata.json` and `model/metadata.json`.

## Using the Model for Task 3

The ready-to-use model is `model/improved_svm.joblib`. No training or search is
needed. Load it once through `ICDetector`, use the fixed validation images, and
apply perturbations in memory before ResNet preprocessing:

```python
from PIL import ImageEnhance
from task2.inference import ICDetector, validation_data, classification_metrics

records = validation_data('../Larger counterfeit IC detection dataset')
detector = ICDetector()
original = detector.predict_paths(records.path)
darker = detector.predict_paths(
    records.path, image_transform=lambda image: ImageEnhance.Brightness(image).enhance(0.5)
)
print(classification_metrics(records.true_label, original))
print(classification_metrics(records.true_label, darker))
```

The transform must return a PIL image. Source files stay unchanged. The default
CPU execution matches the recorded environment; verify the original predictions
with `task2.evaluate` before interpreting robustness results.
