"""Reproduce the five retained methods on the committed train/validation split."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVC
import torch

from task2.common import SEED, load_dataset, prepare_split, load_extractor, features, score
from task2.inference import PACKAGE, SPLIT, resolve_weights_cache
from task2.errors import add_show_errors_argument, save_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--weights-cache', type=Path)
    add_show_errors_argument(parser)
    args = parser.parse_args()
    out = PACKAGE / 'local/comparison'
    out.mkdir(parents=True, exist_ok=True)
    frame, train, validation = prepare_split(load_dataset(args.dataset.resolve()), SPLIT)
    y, groups = frame.true_label.to_numpy(), frame.chip_id.to_numpy()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
        np.zeros(len(train)), y[train], groups[train]))
    device = torch.device('cpu')
    extractor, transform = load_extractor(device, resolve_weights_cache(args.weights_cache))
    paths = [args.dataset / name for name in frame.image_identifier]
    original = features(paths, extractor, transform, device)
    cropped = features(paths, extractor, transform, device, crop=True)
    lr_grid = {'C': [0.01, 0.1, 1.0, 10.0, 100.0], 'class_weight': [None, 'balanced']}
    svm_grid = {'scale': ['passthrough', StandardScaler(), Normalizer()],
                'classifier__C': [0.1, 1.0, 10.0, 100.0],
                'classifier__gamma': ['scale', 0.0001, 0.001, 0.01, 0.1, 1.0],
                'classifier__class_weight': [None, 'balanced']}
    variants = [('Baseline', 'baseline', original, False),
                ('Tuning only', 'tuning', original, True),
                ('Cropping only', 'cropping', cropped, False),
                ('Combined', 'combined', cropped, True),
                ('RBF SVM', 'svm', original, True)]
    predictions = frame.iloc[validation].copy()
    metrics, selected = {}, {}
    for name, slug, X, tuned in variants:
        print(f'Fitting {name}...', flush=True)
        svm = slug == 'svm'
        model = (Pipeline([('scale', 'passthrough'), ('classifier', SVC(kernel='rbf'))])
                 if svm else LogisticRegression(max_iter=2000, random_state=SEED))
        if tuned:
            search = GridSearchCV(model, svm_grid if svm else lr_grid, cv=folds,
                                  scoring='accuracy' if svm else 'f1', n_jobs=1,
                                  refit=True, error_score='raise').fit(X[train], y[train])
            model = search.best_estimator_
            selected[slug] = {'parameters': {k: str(v) if hasattr(v, 'fit') else v
                                             for k, v in search.best_params_.items()},
                              'mean_cv_score': float(search.best_score_)}
        else:
            model.fit(X[train], y[train])
        pred = model.predict(X[validation])
        predictions[f'{slug}_prediction'] = pred
        metrics[name] = score(y[validation], pred)
    table = pd.DataFrame(metrics).rename_axis('Metric')
    table.to_csv(out / 'comparison.csv')
    predictions.to_csv(out / 'validation_predictions.csv', index=False)
    (out / 'selected_settings.json').write_text(json.dumps(selected, indent=2) + '\n')
    if args.show_errors:
        records = frame.iloc[validation].copy()
        records['path'] = [args.dataset / name for name in records.image_identifier]
        save_errors(records, {name: predictions[f'{slug}_prediction']
                             for name, slug, _, _ in variants}, PACKAGE / 'results')
    reference = pd.read_csv(PACKAGE / 'results/validation_predictions.csv')
    columns = [f'{slug}_prediction' for _, slug, _, _ in variants]
    np.testing.assert_array_equal(predictions.image_identifier, reference.image_identifier)
    np.testing.assert_array_equal(predictions[columns], reference[columns],
                                  err_msg='Results differ from the recorded comparison.')
    print(table.to_string())
    print(f'All five methods match the recorded predictions. Results: {out}')


if __name__ == '__main__':
    main()
