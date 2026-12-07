"""Verify the committed improved model on the shared original validation set."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from task2.inference import ICDetector, PACKAGE, validation_data
from task2.common import score
from task2.errors import add_show_errors_argument, save_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights-cache", type=Path)
    parser.add_argument("--device", choices=["cpu", "auto", "mps", "cuda"], default="cpu")
    parser.add_argument("--output", type=Path, default=PACKAGE / "local/verification.csv")
    add_show_errors_argument(parser)
    args = parser.parse_args()
    records = validation_data(args.dataset)
    detector = ICDetector(device=args.device, weights_cache=args.weights_cache)
    predictions = detector.predict_paths(records.path)
    expected = pd.read_csv(PACKAGE / "results/validation_predictions.csv").set_index("image_identifier")
    expected = expected.loc[records.image_identifier]
    np.testing.assert_array_equal(records.true_label, expected.true_label)
    np.testing.assert_array_equal(predictions, expected.svm_prediction,
                                  err_msg="Predictions differ from the recorded original-condition reference.")
    result = records.drop(columns="path")
    result["predicted_label"] = predictions
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    if args.show_errors:
        save_errors(records, {"RBF SVM": predictions}, PACKAGE / "results")
    print(pd.Series(score(records.true_label, predictions)).to_string())
    print("Verified: all 24 predictions match the Task 2 reference.")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
