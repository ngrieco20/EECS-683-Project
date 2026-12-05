"""Collect and explain the Task 2 detector's failures without changing the committed model.

Failure sources, kept apart in every output:
  validation    the committed SVM on the 24 validation images (plus near misses), and the
                earlier logistic-regression versions recorded by Task 2 on the same images;
  heldout_fold  the same SVM settings refit on Task 2's five chip-grouped training folds,
                so each of the 88 training images is predicted by a model that never saw its chip.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVC

from task2.common import SEED, features, load_dataset, prepare_split
from task2.crop import crop_chip
from task2.inference import MODEL_INFO, PACKAGE as TASK2, SPLIT, ICDetector
from task3.robustness import model_view, view

TASK4 = Path(__file__).resolve().parent
EARLIER = ["baseline", "tuning", "cropping", "combined"]  # logistic-regression versions in task2/compare.py
CROP_MARGIN = 0.18  # the margin task2.common.features uses for the cropping versions
# Same part in both classes (front views). Part names were read from the chip markings,
# not from file names, which contain no part numbers.
SAME_PART = [("CY8C27443", "A-J-28SOP-01F", "C-T-28SOP-05F"),
             ("Si8902B", "A-D-16SOIC-06F", "C-E-16SOIC-08F"),
             ("ADC0832", "A-D-08DIP-01F", "C-T-08DIP-11F")]
NAMES = {0: "authentic", 1: "counterfeit"}


def open_rgb(path):
    with Image.open(path) as source:
        return source.convert("RGB")


def describe(identifier):
    """File-name fields only; what the letters and suffixes mean is not assumed."""
    parts = Path(identifier).stem.split("-")
    return {"prefix": "-".join(parts[:2]), "package": parts[2], "suffix": parts[-1]}


def chip_geometry(image, preset):
    """Where the chip is relative to the 224 x 224 region the model sees.

    The chip body is approximated by crop_chip's square box with its margin removed,
    so for rectangular packages the fraction is approximate.
    """
    _, box = crop_chip(image, CROP_MARGIN)
    if box["fallback"]:
        return box, {"chip_fraction_in_view": np.nan, "chip_side_model_px": np.nan}
    width, height = image.size
    scale = preset.resize_size[0] / min(width, height)
    half = preset.crop_size[0] / scale / 2
    seen = (width / 2 - half, height / 2 - half, width / 2 + half, height / 2 + half)
    side = (box["right"] - box["left"]) / (1 + 2 * CROP_MARGIN)
    cx, cy = (box["left"] + box["right"]) / 2, (box["top"] + box["bottom"]) / 2
    body = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
    overlap_w = max(0.0, min(body[2], seen[2]) - max(body[0], seen[0]))
    overlap_h = max(0.0, min(body[3], seen[3]) - max(body[1], seen[1]))
    return box, {"chip_fraction_in_view": overlap_w * overlap_h / side ** 2,
                 "chip_side_model_px": side * scale}


def hide(image, box, part):
    """Fill the chip box ("chip") or everything outside it ("background") with the
    median border color, the same background estimate crop_chip uses."""
    thumb = image.copy()
    thumb.thumbnail((320, 320), Image.Resampling.LANCZOS)
    pixels = np.asarray(thumb)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    fill = tuple(int(c) for c in np.median(border, axis=0))
    width, height = image.size
    area = (max(0, box["left"]), max(0, box["top"]), min(width, box["right"]), min(height, box["bottom"]))
    if part == "chip":
        result = image.copy()
        result.paste(fill, area)
    else:
        result = Image.new("RGB", image.size, fill)
        result.paste(image.crop(area), area[:2])
    return result


def heldout_predictions(X, y, groups, train):
    """Refit the selected SVM on Task 2's training folds; stop unless Task 2's CV score is reproduced."""
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
        np.zeros(len(train)), y[train], groups[train]))  # identical to task2/compare.py
    fold, decision, models, accuracies = np.empty(len(train), int), np.empty(len(train)), [], []
    for k, (fit, held) in enumerate(folds):
        model = SVC(kernel="rbf", C=10.0, gamma="scale").fit(X[train[fit]], y[train[fit]])
        decision[held] = model.decision_function(X[train[held]])
        np.testing.assert_array_equal(model.predict(X[train[held]]), (decision[held] > 0).astype(int))
        fold[held] = k
        accuracies.append(np.mean((decision[held] > 0) == y[train[held]]))
        models.append((model, train[fit]))
    recorded = json.loads(MODEL_INFO.read_text())["mean_cv_accuracy"]
    if not np.isclose(np.mean(accuracies), recorded, rtol=0, atol=1e-9):
        raise RuntimeError(f"Mean fold accuracy {np.mean(accuracies):.7f} does not reproduce Task 2's "
                           f"recorded {recorded:.7f}; the folds or features differ, so results are not comparable.")
    print(f"Fold gate passed: mean fold accuracy {np.mean(accuracies):.7f} = Task 2's recorded value.")
    return fold, decision, models, accuracies


def nearest(X, y, identifiers, query, pool, k=3):
    """The k closest training images by Euclidean feature distance (the RBF kernel's geometry)."""
    distances = np.linalg.norm(X[pool] - X[query], axis=1)
    order = np.argsort(distances, kind="stable")[:k]
    result = {"neighbors_authentic": int((y[pool[order]] == 0).sum())}
    for rank, j in enumerate(order, 1):
        result |= {f"neighbor_{rank}": identifiers[pool[j]], f"neighbor_{rank}_label": int(y[pool[j]]),
                   f"neighbor_{rank}_distance": distances[j]}
    return result


def scan(paths, detector, masking, batch_size=8):
    """One pass over the images: chip geometry, and (optionally) features with the chip
    or the background hidden. Only one batch of full-size images is held in memory."""
    geometry, boxes, masked = [], [], {"chip": [], "background": []}
    for start in range(0, len(paths), batch_size):
        images = [open_rgb(path) for path in paths[start:start + batch_size]]
        for image in images:
            box, info = chip_geometry(image, detector.preprocess)
            boxes.append(box)
            geometry.append({**info, "crop_fallback": bool(box["fallback"])})
        if masking:
            for part in masked:
                masked[part].append(detector.extract_features(
                    [hide(im, box, part) for im, box in zip(images, boxes[start:])]))
        print(f"  scanned {min(start + batch_size, len(paths))}/{len(paths)}", flush=True)
    masked = {part: np.concatenate(blocks) for part, blocks in masked.items()} if masking else None
    return pd.DataFrame(geometry), boxes, masked


def masking_test(frame, validation, train, fold_models, classifier, masked, original_decision):
    """Score every image with the chip hidden and with the background hidden.

    Validation images use the committed SVM; training images use the fold model that
    never saw their chip. Images where crop_chip found no chip are left out.
    """
    y = frame.true_label.to_numpy()
    sign = np.where(y == 1, 1.0, -1.0)
    rows = frame[["image_identifier", "split", "true_label", "crop_fallback"]].copy()
    rows["original_margin"] = original_decision * sign
    for part, X in masked.items():
        decision = np.full(len(frame), np.nan)
        decision[validation] = classifier.decision_function(X[validation])
        for model, fitted in fold_models:
            held = np.setdiff1d(train, fitted)
            decision[held] = model.decision_function(X[held])
        rows[f"{part}_hidden_margin"] = decision * sign
    rows = rows[~rows.crop_fallback].drop(columns="crop_fallback")
    summary = []
    for split in ("validation", "train"):
        for label in (0, 1, None):
            subset = rows[(rows.split == split) & ((rows.true_label == label) if label is not None else True)]
            for condition in ("original", "chip_hidden", "background_hidden"):
                margin = subset[f"{condition}_margin"]
                summary.append({"split": split, "true_class": NAMES.get(label, "all"), "condition": condition,
                                "n_images": len(subset), "accuracy": (margin > 0).mean(),
                                "mean_oriented_margin": margin.mean(),
                                "majority_rate": max((subset.true_label == 0).mean(),
                                                     (subset.true_label == 1).mean())})
    return rows, pd.DataFrame(summary)


def label_text(row):
    margin = f"{row.oriented_margin:+.2f}" if pd.notna(row.oriented_margin) else "n/a"
    lines = [Path(row.image_identifier).name,
             f"true {NAMES[row.true_label]}, SVM says {NAMES[row.svm_prediction]}",
             f"oriented margin {margin}, source: {row.source}"]
    if row.earlier_lr_wrong:
        lines.append(f"LR wrong: {row.earlier_lr_wrong}")
    return "\n".join(lines)


def thumbnail(image, size=900):
    image = image.copy()
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    return image


def gallery(rows, dataset, detector, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = ["Full photo", "Model input: center crop\n(final SVM, baseline, tuning)",
              "Model input: chip crop\n(cropping, combined LR)", "Nearest training image\n(model input)"]
    figure, axes = plt.subplots(len(rows), 4, figsize=(13, 3.6 * len(rows)), squeeze=False)
    for r, row in enumerate(rows.itertuples()):
        image = open_rgb(dataset / row.image_identifier)
        neighbor = open_rgb(dataset / row.neighbor_1)
        panels = [thumbnail(image), model_view(detector, image),
                  model_view(detector, crop_chip(image, CROP_MARGIN)[0]), model_view(detector, neighbor)]
        for c, panel in enumerate(panels):
            axis = axes[r, c]
            axis.imshow(panel, interpolation="nearest" if c else "antialiased")
            axis.set_xticks([])
            axis.set_yticks([])
            if r == 0:
                axis.set_title(titles[c], fontsize=9)
        axes[r, 0].set_xlabel(label_text(row), fontsize=7.5)
        axes[r, 3].set_xlabel(f"{Path(row.neighbor_1).name} ({NAMES[row.neighbor_1_label]}), "
                              f"distance {row.neighbor_1_distance:.1f}\n"
                              f"{row.neighbors_authentic} of 3 nearest are authentic", fontsize=7.5)
    figure.suptitle("Task 4: failures and near misses (oriented margin > 0 = correct side)", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.985))
    figure.savefig(path, dpi=130)
    plt.close(figure)


def same_part(frame, geometry, dataset, detector, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(SAME_PART), 4, figsize=(13, 3.6 * len(SAME_PART)), squeeze=False)
    for r, (part, *stems) in enumerate(SAME_PART):
        for k, stem in enumerate(stems):
            index = frame.index[frame.image_identifier.map(lambda name: Path(name).stem.startswith(stem))][0]
            image = open_rgb(dataset / frame.image_identifier[index])
            closeup = crop_chip(image, CROP_MARGIN)[0]
            chip_px = geometry.chip_side_model_px[index]
            name = Path(frame.image_identifier[index]).name
            axes[r, 2 * k].imshow(thumbnail(closeup, 1400))
            axes[r, 2 * k].set_title(f"{part} ({NAMES[k]}): full-resolution close-up\n{name}", fontsize=8.5)
            axes[r, 2 * k + 1].imshow(model_view(detector, image), interpolation="nearest")
            axes[r, 2 * k + 1].set_title(f"what the model sees (224 px)\nchip ≈ {chip_px:.0f} px across",
                                         fontsize=8.5)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle("Same part, authentic vs. counterfeit (part names read from the markings)", fontsize=11)
    figure.tight_layout()
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=TASK4 / "results")
    parser.add_argument("--weights-cache", type=Path)
    parser.add_argument("--device", choices=["cpu", "auto", "mps", "cuda"], default="cpu")
    parser.add_argument("--skip-masking", action="store_true", help="skip the chip/background masking test")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frame, train, validation = prepare_split(load_dataset(dataset), SPLIT)
    identifiers = frame.image_identifier.to_numpy()
    y, groups = frame.true_label.to_numpy(), frame.chip_id.to_numpy()
    sign = np.where(y == 1, 1.0, -1.0)
    detector = ICDetector(device=args.device, weights_cache=args.weights_cache)
    X = features([dataset / name for name in identifiers], detector.extractor, detector.preprocess, detector.device)

    # Gate 1: the committed model must reproduce Task 2's recorded validation predictions.
    recorded = pd.read_csv(TASK2 / "results/validation_predictions.csv").set_index("image_identifier")
    recorded = recorded.loc[identifiers[validation]]
    decision = np.full(len(frame), np.nan)
    decision[validation] = detector.classifier.decision_function(X[validation])
    np.testing.assert_array_equal(detector.classifier.predict(X[validation]), recorded.svm_prediction,
                                  err_msg="Final model differs from Task 2's recorded predictions.")
    print("Final-model gate passed: predictions match Task 2's recorded validation predictions.")

    # Gate 2 and held-out predictions for the 88 training images.
    fold = np.full(len(frame), -1)
    fold[train], decision[train], fold_models, accuracies = heldout_predictions(X, y, groups, train)
    pool = {i: train for i in validation} | {i: fitted for _, fitted in fold_models
                                             for i in np.setdiff1d(train, fitted)}

    print("Locating chips" + ("" if args.skip_masking else " and running the masking test") + "...")
    geometry, boxes, masked = scan([dataset / name for name in identifiers], detector, not args.skip_masking)
    frame = pd.concat([frame, geometry], axis=1)

    table = frame[["image_identifier", "chip_id", "split", "true_label"]].copy()
    table.insert(2, "view", table.image_identifier.map(view))
    table["source"] = np.where(table.split == "validation", "validation", "heldout_fold")
    table["fold"] = np.where(fold >= 0, fold, np.nan)
    table["svm_prediction"] = (decision > 0).astype(int)
    table["decision_value"] = decision
    table["oriented_margin"] = decision * sign
    table["svm_wrong"] = table.svm_prediction != table.true_label
    table["error_type"] = np.where(~table.svm_wrong, "", np.where(table.true_label == 1, "FN", "FP"))
    table["earlier_lr_wrong"] = ""
    table.loc[validation, "earlier_lr_wrong"] = [
        ", ".join(v for v in EARLIER if recorded.loc[name, f"{v}_prediction"] != recorded.loc[name, "true_label"])
        for name in identifiers[validation]]
    correct_validation = table.loc[validation][~table.loc[validation].svm_wrong]
    near = correct_validation.groupby("true_label").oriented_margin.nsmallest(3).index.get_level_values(-1)
    table["near_miss"] = table.index.isin(near)
    for column in ("chip_fraction_in_view", "chip_side_model_px", "crop_fallback"):
        table[column] = frame[column]
    table = table.join(pd.DataFrame([describe(name) for name in identifiers]))

    failures = table[table.svm_wrong | (table.earlier_lr_wrong != "") | table.near_miss].copy()
    def training_context(i):
        """Nearest training images, and how many chips of the same package (from the file name)
        each class had in the training data of the model that made this prediction."""
        trained = table.loc[pool[i]]
        chips = trained.loc[trained.package == table.package[i], ["chip_id", "true_label"]].drop_duplicates().true_label
        return {**nearest(X, y, identifiers, i, pool[i]),
                "train_same_package_authentic_chips": int((chips == 0).sum()),
                "train_same_package_counterfeit_chips": int((chips == 1).sum())}

    failures = failures.join(pd.DataFrame([training_context(i) for i in failures.index], index=failures.index))
    order = {"validation": 0, "heldout_fold": 1}
    failures = failures.sort_values(["source", "svm_wrong", "oriented_margin"],
                                    key=lambda s: s.map(order) if s.name == "source" else
                                    (~s if s.dtype == bool else s))
    failures.to_csv(args.output_dir / "failure_cases.csv", index=False, float_format="%.6f")
    oof = table.loc[train, ["image_identifier", "chip_id", "view", "true_label", "fold", "svm_prediction",
                            "decision_value", "oriented_margin", "error_type", "chip_fraction_in_view",
                            "chip_side_model_px", "crop_fallback", "prefix", "package", "suffix"]]
    oof.to_csv(args.output_dir / "oof_predictions.csv", index=False, float_format="%.6f")
    pd.DataFrame({"fold": range(5), "accuracy": accuracies}).to_csv(
        args.output_dir / "fold_accuracy.csv", index=False, float_format="%.6f")

    # Gallery: the final SVM's errors, near misses that earlier versions got wrong, then
    # held-out errors (most confidently wrong first), alternating FP and FN, at most 8 rows.
    shown = failures[(failures.source == "validation") & failures.svm_wrong]
    shown = pd.concat([shown, failures[failures.near_miss & (failures.earlier_lr_wrong != "")]
                       .sort_values("oriented_margin").head(2)])
    held = failures[(failures.source == "heldout_fold") & failures.svm_wrong].sort_values("oriented_margin")
    picks = [rows.index.tolist() for _, rows in held.groupby("error_type")]
    picks = [i for pair in zip(*[p + [None] * 8 for p in picks]) for i in pair if i is not None]
    shown = pd.concat([shown, held.loc[picks[:8 - len(shown)]]])
    gallery(shown, dataset, detector, args.output_dir / "failures.png")
    same_part(frame, geometry, dataset, detector, args.output_dir / "same_part.png")

    if masked is not None:
        rows, summary = masking_test(frame, validation, train, fold_models, detector.classifier, masked, decision)
        rows.to_csv(args.output_dir / "masking.csv", index=False, float_format="%.6f")
        summary.to_csv(args.output_dir / "masking_summary.csv", index=False, float_format="%.6f")
        print(summary.to_string(index=False))

    print(f"\nFold accuracies: {np.round(accuracies, 4).tolist()} (mean {np.mean(accuracies):.7f})")
    print(failures[["image_identifier", "source", "true_label", "svm_prediction", "oriented_margin",
                    "earlier_lr_wrong", "near_miss", "neighbors_authentic"]].to_string(index=False))
    print(f"Saved results to {args.output_dir}")


if __name__ == "__main__":
    main()
