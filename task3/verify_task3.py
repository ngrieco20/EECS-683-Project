"""Independent verification of every Task 3 result.

Recomputes all conditions WITHOUT importing any task3 code:
  - the perturbations are re-implemented here from their definitions;
  - labels come from Task 2's own documented route, ICDetector.predict_paths;
  - SVM decision values come from a separate extract_features + decision_function call;
  - metrics, changed/new-error/fixed counts and mean margins are recomputed from scratch.
Every value in task3/results/robustness_summary.csv and every per-image prediction and
decision value in task3/results/robustness_predictions.csv is compared.

Run from the repository root:
    python -m task3.verify_task3 --dataset "../Larger counterfeit IC detection dataset"

Writes results/verification/verification_report.csv and examples.png inside task3/.
Exit code 0 = every check passed.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps, ImageStat

from task2.inference import PACKAGE as TASK2, ICDetector, classification_metrics, validation_data

RESULTS = Path(__file__).resolve().parent / "results"
OUT = RESULTS / "verification"
METRIC_TOL = 1e-6
MARGIN_TOL = 1e-4

# --------------------------------------------------------------------------
# Perturbations, re-implemented from their definitions (not imported).
# --------------------------------------------------------------------------


def brightness(factor):
    return lambda im: ImageEnhance.Brightness(im).enhance(factor)


def resolution(short_side):
    """Block-average so the short side becomes `short_side` px, then scale back up."""
    def apply(im):
        w, h = im.size
        k = min(w, h) // short_side
        small = im.resize((w // k, h // k), Image.Resampling.BOX)
        return small.resize((w, h), Image.Resampling.BICUBIC)
    return apply


def rotate(degrees):
    def apply(im):
        fill = tuple(int(round(v)) for v in ImageStat.Stat(im).mean)
        return im.rotate(degrees, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=fill)
    return apply


def rotate_180(im):
    return im.transpose(Image.Transpose.ROTATE_180)  # lossless


def transform_for(parameter, label):
    """Map a summary row (parameter, level_label) to a transform; None = original image."""
    label = str(label).strip()
    if parameter == "Brightness":
        factor = float(label)
        return None if factor == 1.0 else brightness(factor)
    if parameter == "Resolution":
        if label == "original":
            return None
        return resolution(int(label.split()[0]))
    if parameter == "Orientation":
        if label in ("0°", "0"):
            return None
        if label == "flip":
            return ImageOps.mirror
        if label == "180°":
            return rotate_180
        return rotate(float(label.rstrip("°")))
    raise ValueError(f"Unknown condition: {parameter} / {label}")


# --------------------------------------------------------------------------


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, condition, check, passed, expected="", actual=""):
        self.rows.append({"condition": condition, "check": check, "passed": bool(passed),
                          "expected": expected, "actual": actual})
        if not passed:
            print(f"  FAIL  {condition}: {check} (expected {expected}, got {actual})")

    def close(self, a, b, tol):
        if pd.isna(a) and pd.isna(b):
            return True
        return not (pd.isna(a) or pd.isna(b)) and abs(float(a) - float(b)) <= tol


def load(paths, transform):
    images = []
    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGB")
        images.append(image if transform is None else transform(image))
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()

    summary = pd.read_csv(RESULTS / "robustness_summary.csv")
    predictions = pd.read_csv(RESULTS / "robustness_predictions.csv")

    records = validation_data(args.dataset)
    y = records.true_label.to_numpy()
    sign = np.where(y == 1, 1.0, -1.0)
    detector = ICDetector(device="cpu")
    checks = Checks()

    # Reference, through Task 2's documented route.
    reference = detector.predict_paths(records.path)
    recorded = (pd.read_csv(TASK2 / "results/validation_predictions.csv")
                .set_index("image_identifier").loc[records.image_identifier].svm_prediction.to_numpy())
    checks.add("reference", "predict_paths matches Task 2 recorded predictions",
               np.array_equal(reference, recorded))

    for row in summary.itertuples(index=False):
        row = row._asdict()
        parameter, label = row["parameter"], row["level_label"]
        condition = f"{parameter} {label}"
        print(f"Checking {condition} ...", flush=True)
        transform = transform_for(parameter, label)

        labels = detector.predict_paths(records.path, image_transform=transform)
        decision = detector.classifier.decision_function(detector.extract_features(load(records.path, transform)))
        checks.add(condition, "label == (decision_value > 0)", np.array_equal(labels, (decision > 0).astype(int)))

        # Summary metrics.
        m = classification_metrics(y, labels)
        for csv_key, value in [("accuracy", m["Accuracy"]), ("recall", m["Recall"]), ("f1", m["F1"]),
                               ("true_negatives", m["True negatives"]), ("false_positives", m["False positives"]),
                               ("false_negatives", m["False negatives"]), ("true_positives", m["True positives"])]:
            checks.add(condition, csv_key, checks.close(row[csv_key], value, METRIC_TOL),
                       f"{value:.6f}", row[csv_key])
        tp_fp = m["True positives"] + m["False positives"]
        expected_precision = np.nan if tp_fp == 0 else m["Precision"]
        actual_precision = pd.to_numeric(row["precision"], errors="coerce")
        checks.add(condition, "precision (n/a when nothing predicted counterfeit)",
                   checks.close(actual_precision, expected_precision, METRIC_TOL), expected_precision, row["precision"])
        checks.add(condition, "TN+FP+FN+TP == 24",
                   row["true_negatives"] + row["false_positives"] + row["false_negatives"] + row["true_positives"] == len(y))

        # Changes versus reference.
        changed = labels != reference
        for csv_key, value in [("n_changed", changed.sum()), ("new_errors", (changed & (labels != y)).sum()),
                               ("fixed_errors", (changed & (labels == y)).sum())]:
            checks.add(condition, csv_key, int(row[csv_key]) == int(value), int(value), row[csv_key])

        # Mean oriented margins.
        oriented = decision * sign
        for csv_key, value in [("mean_margin_authentic", oriented[y == 0].mean()),
                               ("mean_margin_counterfeit", oriented[y == 1].mean())]:
            checks.add(condition, csv_key, checks.close(row[csv_key], value, MARGIN_TOL), f"{value:.6f}", row[csv_key])

        # Per-image rows.
        rows = predictions[(predictions.parameter == parameter) & (predictions["level_label"].astype(str) == str(label))]
        checks.add(condition, "24 per-image rows", len(rows) == len(y), len(y), len(rows))
        if len(rows) == len(y):
            rows = rows.set_index("image_identifier").loc[records.image_identifier]
            checks.add(condition, "per-image predicted labels", np.array_equal(rows["predicted_label"].to_numpy(), labels))
            gap = np.abs(rows["decision_value"].to_numpy() - decision).max()
            checks.add(condition, "per-image decision values", gap <= MARGIN_TOL, f"<= {MARGIN_TOL}", f"{gap:.2e}")

    # Reference rows must agree with each other.
    reference_rows = summary[summary.is_reference.astype(str).str.lower() == "true"]
    numeric = reference_rows.select_dtypes("number").drop(columns=["level"], errors="ignore")
    checks.add("reference rows", "all reference rows identical", len(numeric.drop_duplicates()) == 1)

    OUT.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame(checks.rows)
    report.to_csv(OUT / "verification_report.csv", index=False)
    save_examples(records, summary)

    failed = (~report.passed).sum()
    print(f"\n{len(report)} checks, {len(report) - failed} passed, {failed} failed.")
    print(f"Saved {OUT / 'verification_report.csv'} and {OUT / 'examples.png'}")
    sys.exit(1 if failed else 0)


def save_examples(records, summary):
    """One validation image under every condition, for a visual check and the report."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = records.path[records.true_label == 1].iloc[1]
    with Image.open(path) as source:
        original = source.convert("RGB")
    parameters = list(dict.fromkeys(summary.parameter))
    columns = summary.groupby("parameter").size().max()
    fig, axes = plt.subplots(len(parameters), columns, figsize=(2.6 * columns, 2.4 * len(parameters)))
    for r, parameter in enumerate(parameters):
        levels = summary[summary.parameter == parameter].sort_values("level", ascending=(parameter != "Resolution"))
        for c in range(columns):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(levels):
                continue
            label = levels.iloc[c]["level_label"]
            transform = transform_for(parameter, label)
            ax.imshow(original if transform is None else transform(original.copy()))
            ax.set_title(f"{parameter}: {label}", fontsize=8)
    fig.suptitle(f"Perturbation examples: {Path(path).name}", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "examples.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
