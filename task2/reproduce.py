"""Refit the selected configuration from images, without exploratory caches."""

import argparse
from pathlib import Path

import joblib
import json
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from task2.inference import MODEL_INFO, PACKAGE, SPLIT, resolve_weights_cache
from task2.common import load_dataset, prepare_split, load_extractor, features
from task2.errors import add_show_errors_argument, save_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights-cache", type=Path)
    parser.add_argument("--output", type=Path, default=PACKAGE / "local/reproduced_svm.joblib")
    add_show_errors_argument(parser)
    args = parser.parse_args()
    frame, train, validation = prepare_split(load_dataset(args.dataset.resolve()), SPLIT)
    device = torch.device("cpu")
    extractor, transform = load_extractor(device, resolve_weights_cache(args.weights_cache))
    X = features([args.dataset / identifier for identifier in frame.image_identifier],
                 extractor, transform, device)
    classifier = Pipeline([("scale", "passthrough"),
                           ("classifier", SVC(kernel="rbf", C=10.0, gamma="scale", class_weight=None))])
    classifier.fit(X[train], frame.true_label.to_numpy()[train])
    expected = pd.read_csv(PACKAGE / "results/validation_predictions.csv").set_index("image_identifier")
    predictions = classifier.predict(X[validation])
    np.testing.assert_array_equal(predictions,
                                  expected.loc[frame.iloc[validation].image_identifier].svm_prediction)
    if args.show_errors:
        records = frame.iloc[validation].copy()
        records['path'] = [args.dataset / name for name in records.image_identifier]
        save_errors(records, {"RBF SVM": predictions}, PACKAGE / "results")
    # Keep the canonical handoff artifact unchanged.
    info = json.loads(MODEL_INFO.read_text())
    bundle = {"classifier": classifier, "feature_mode": "resnet", "crop": False,
              "crop_margin": 0.18, "crop_version": "otsu-largest-component-square-v1",
              "weights": "IMAGENET1K_V2", "versions": info["versions"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.output)
    print(f"Refitted on {len(train)} training images; all {len(validation)} validation predictions match.")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
