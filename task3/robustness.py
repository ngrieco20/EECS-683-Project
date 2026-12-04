"""Evaluate the committed Task 2 detector under brightness, resolution, and orientation changes."""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
from PIL import Image
import torchvision.transforms.functional as TF

from task2.inference import PACKAGE as TASK2, ICDetector, classification_metrics, validation_data
from task3.perturbations import CONDITIONS, REFERENCE

TASK3 = Path(__file__).resolve().parent


def view(identifier):
    """F (front) or B (back), using the same filename pattern as Task 1's chip grouping."""
    match = re.search(r"\d+([FB])(?=-|$)", Path(identifier).stem, flags=re.IGNORECASE)
    return match.group(1).upper() if match else "?"


def evaluate(detector, images, transform=None, batch_size=8):
    """Return SVM labels and decision values; positive decision = counterfeit (classes_ = [0, 1])."""
    features = []
    for start in range(0, len(images), batch_size):
        batch = images[start:start + batch_size]
        features.append(detector.extract_features([transform(im) if transform else im for im in batch]))
    X = np.concatenate(features)
    labels = detector.classifier.predict(X)
    margins = detector.classifier.decision_function(X)
    np.testing.assert_array_equal(labels, (margins > 0).astype(int),
                                  err_msg="SVM labels disagree with the sign of the decision values.")
    return labels, margins


def model_view(detector, image):
    """The 224x224 region the model sees: the preset's resize and center crop, before normalization."""
    preset = detector.preprocess
    resized = TF.resize(image, preset.resize_size, interpolation=preset.interpolation, antialias=True)
    return TF.center_crop(resized, preset.crop_size)


def summarize(parameter, label, x, frame):
    metrics = classification_metrics(frame.true_label, frame.predicted_label)
    if metrics["True positives"] + metrics["False positives"] == 0:
        metrics["Precision"] = np.nan  # undefined: nothing predicted counterfeit
    reference_correct = frame.reference_prediction == frame.true_label
    correct = frame.predicted_label == frame.true_label
    return {"parameter": parameter, "level_label": label, "level": x,
            "is_reference": label == REFERENCE[parameter][1], "n_images": len(frame),
            **{name.lower().replace(" ", "_"): value for name, value in metrics.items()},
            "n_changed": int(frame.changed.sum()),
            "new_errors": int((reference_correct & ~correct).sum()),
            "fixed_errors": int((~reference_correct & correct).sum()),
            "mean_margin_authentic": frame.loc[frame.true_label == 0, "oriented_margin"].mean(),
            "mean_margin_counterfeit": frame.loc[frame.true_label == 1, "oriented_margin"].mean()}


def plot(summary, predictions, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parameters = list(REFERENCE)
    figure, axes = plt.subplots(2, len(parameters), figsize=(13, 7.5), sharey="row")
    for column, parameter in enumerate(parameters):
        rows = summary[summary.parameter == parameter].sort_values("level")
        top, bottom = axes[0, column], axes[1, column]
        top.plot(rows.level, rows.accuracy, "o-", label="Accuracy")
        top.plot(rows.level, rows.recall, "s--", label="Counterfeit recall")
        top.set(title=parameter, ylim=(-0.03, 1.03))
        points = predictions[predictions.parameter == parameter]
        for true_label, color, name in ((0, "tab:blue", "Authentic"), (1, "tab:red", "Counterfeit")):
            subset = points[points.true_label == true_label]
            spread = (np.arange(len(subset)) % 7 - 3) / 3  # fixed horizontal spread in [-1, 1], no randomness
            step = np.diff(np.sort(rows.level.unique())).min()
            x = (subset.level * (1 + 0.08 * spread) if parameter == "Resolution"
                 else subset.level + 0.2 * step * spread)
            bottom.scatter(x, subset.oriented_margin, s=14, color=color, alpha=0.7, label=name)
        bottom.axhline(0, color="black", linewidth=0.8)
        reference_x = REFERENCE[parameter][0]
        for axis in (top, bottom):
            axis.axvline(reference_x, color="gray", linestyle=":", linewidth=1)
            axis.set_xticks(rows.level, rows.level_label)
            if parameter == "Resolution":
                axis.set_xscale("log")
                axis.set_xticks(rows.level, rows.level_label)
                axis.minorticks_off()
                axis.invert_xaxis()  # original on the left, most degraded on the right
        bottom.set_xlabel({"Brightness": "Brightness factor", "Resolution": "Effective short side",
                           "Orientation": "Orientation"}[parameter])
    axes[0, 0].set_ylabel("Score (24 validation images)")
    axes[1, 0].set_ylabel("Oriented SVM margin\n(> 0 = correct side)")
    axes[0, 0].legend(loc="lower left")
    axes[1, 0].legend(loc="lower left")
    figure.suptitle("Task 3: detection performance vs. image condition (dotted line = original images)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=TASK3 / "results")
    parser.add_argument("--weights-cache", type=Path)
    parser.add_argument("--device", choices=["cpu", "auto", "mps", "cuda"], default="cpu")
    args = parser.parse_args()

    records = validation_data(args.dataset)
    detector = ICDetector(device=args.device, weights_cache=args.weights_cache)
    images = []
    for path in records.path:  # decode once; every condition starts from these RGB originals
        with Image.open(path) as source:
            images.append(source.convert("RGB"))

    reference, reference_margins = evaluate(detector, images)
    expected = pd.read_csv(TASK2 / "results/validation_predictions.csv").set_index("image_identifier")
    np.testing.assert_array_equal(reference, expected.loc[records.image_identifier, "svm_prediction"],
                                  err_msg="Reference predictions differ from Task 2; results would not be comparable.")
    print("Reference matches the recorded Task 2 predictions.")

    base = records[["image_identifier", "chip_id", "true_label"]].copy()
    base.insert(2, "view", base.image_identifier.map(view))
    base["reference_prediction"] = reference
    sign = np.where(base.true_label == 1, 1.0, -1.0)
    crop_dir = args.output_dir / "flipped_crops"
    crop_dir.mkdir(parents=True, exist_ok=True)
    for old in crop_dir.glob("*.png"):
        old.unlink()

    frames, summary = [], []
    conditions = [(p, REFERENCE[p][1], REFERENCE[p][0], None) for p in REFERENCE] + list(CONDITIONS)
    for parameter, label, x, transform in conditions:
        labels, margins = (reference, reference_margins) if transform is None else evaluate(detector, images, transform)
        frame = base.assign(parameter=parameter, level_label=label, level=x, predicted_label=labels,
                            decision_value=margins, oriented_margin=margins * sign,
                            changed=labels != reference)
        frames.append(frame)
        summary.append(summarize(parameter, label, x, frame))
        safe = re.sub(r"[^A-Za-z0-9]+", "", label)
        # Crops show individual failures; skip levels where most images changed (60/30 px collapse).
        flipped = np.flatnonzero(frame.changed) if frame.changed.sum() <= len(frame) // 2 else []
        for index in flipped:
            stem = Path(frame.image_identifier.iloc[index]).stem
            model_view(detector, transform(images[index])).save(crop_dir / f"{parameter}_{safe}_{stem}.png")
            model_view(detector, images[index]).save(crop_dir / f"reference_{stem}.png")
        print(f"{parameter:<12} {label:>9}: accuracy {summary[-1]['accuracy']:.3f}, "
              f"changed {summary[-1]['n_changed']}", flush=True)

    columns = ["parameter", "level_label", "level", "image_identifier", "chip_id", "view", "true_label",
               "reference_prediction", "predicted_label", "decision_value", "oriented_margin", "changed"]
    predictions = pd.concat(frames, ignore_index=True)[columns]
    summary = pd.DataFrame(summary)
    predictions.to_csv(args.output_dir / "robustness_predictions.csv", index=False, float_format="%.6f")
    summary.to_csv(args.output_dir / "robustness_summary.csv", index=False, float_format="%.6f")
    plot(summary, predictions, args.output_dir / "robustness.png")
    print(summary[["parameter", "level_label", "accuracy", "precision", "recall", "f1",
                   "false_positives", "false_negatives", "n_changed"]].to_string(index=False))
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
