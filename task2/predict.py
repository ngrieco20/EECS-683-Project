"""Classify a folder of images with the selected Task 2 SVM."""

import argparse
from pathlib import Path
import pandas as pd
from task2.common import EXTENSIONS
from task2.inference import ICDetector, PACKAGE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('--output', type=Path, default=PACKAGE / 'local/unseen_predictions.csv')
    parser.add_argument('--weights-cache', type=Path)
    args = parser.parse_args()
    paths = sorted(p for p in args.input_dir.rglob('*')
                   if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        parser.error('Input directory contains no supported images.')
    detector = ICDetector(weights_cache=args.weights_cache)
    results = pd.DataFrame({'image_identifier': [p.relative_to(args.input_dir).as_posix() for p in paths],
                            'predicted_label': detector.predict_paths(paths)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results.to_string(index=False))
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
