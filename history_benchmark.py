"""Benchmark causal account-history features on the original chronological PaySim split."""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from config import CACHE, FEATURES, HISTORY_SCHEMA
from experiments import INPUT_COLUMNS, SEED, TRAIN_END, VALIDATION_END, metrics, model_inputs
from history_features import HISTORY_FEATURES, build_history
from naive_bayes_benchmark import explain_benchmark, fit_benchmark
from transaction_context import CONTEXT_FEATURES, build_context

BASE_HISTORY_FEATURES = [*FEATURES, *HISTORY_FEATURES]
SAVED_FEATURES = [*HISTORY_FEATURES, *CONTEXT_FEATURES]
ALL_FEATURES = [*FEATURES, *SAVED_FEATURES]


def dataset(csv_path, cache=CACHE):
    fields = [*INPUT_COLUMNS, 'nameOrig', 'nameDest']
    rows = pd.read_csv(csv_path, usecols=fields, dtype={'step': 'int16', 'isFraud': 'int8', 'type': 'category'})
    rows.index.name = 'txn_id'
    targets = np.flatnonzero(rows.type.isin(['TRANSFER', 'CASH_OUT']).to_numpy())
    context = rows.iloc[targets][INPUT_COLUMNS].copy()
    supplied_test = context.loc[context.step.gt(VALIDATION_END)].sort_index()
    saved_test = pd.read_parquet(cache / 'test.parquet', columns=['txn_id', *INPUT_COLUMNS]).set_index('txn_id').sort_index()
    pd.testing.assert_frame_equal(supplied_test[INPUT_COLUMNS], saved_test[INPUT_COLUMNS],
                                  check_dtype=False, check_index_type=False, check_categorical=False,
                                  check_exact=True)
    history = build_history(rows, targets)
    additional = build_context(rows, targets)
    return context, model_inputs(context).join([history, additional], how='left')[ALL_FEATURES]


def best_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def summary(y, scores, threshold):
    return dict(average_precision=float(average_precision_score(y, scores)),
                roc_auc=float(roc_auc_score(y, scores)), operating_point=metrics(y, scores, threshold))


def probability_explainer(model, background):
    import shap

    return shap.TreeExplainer(model, data=background, model_output='probability',
                              feature_perturbation='interventional')


def package_winner(cache, model, training_inputs, test_inputs, scores, report):
    background = training_inputs.sample(n=min(64, len(training_inputs)), random_state=SEED)
    sample = test_inputs.sample(n=min(512, len(test_inputs)), random_state=SEED)
    explanation = probability_explainer(model, background)(sample)
    predicted = model.predict_proba(sample)[:, 1]
    if not np.allclose(explanation.base_values + explanation.values.sum(axis=1), predicted, atol=1e-6):
        raise ValueError('History SHAP contributions do not reproduce the model scores.')
    report.update(
        model_schema=HISTORY_SCHEMA, features=list(test_inputs.columns), shap_sample_rows=len(sample),
        global_shap=[{'feature': name, 'mean_abs_shap': float(importance)}
                     for name, importance in zip(sample.columns, np.abs(explanation.values).mean(axis=0))],
    )
    joblib.dump({'model': model, 'background': background}, cache / f'{HISTORY_SCHEMA}.joblib', compress=3)
    history = test_inputs[SAVED_FEATURES].copy()
    history['probability'] = scores
    history.rename_axis('txn_id').reset_index().to_parquet(cache / f'{HISTORY_SCHEMA}.parquet', index=False)


def candidates():
    from xgboost import XGBClassifier

    xgb = dict(objective='binary:logistic', tree_method='hist', n_jobs=4, random_state=SEED, subsample=.9)
    baseline = dict(n_estimators=220, learning_rate=.07, max_depth=5, min_child_weight=4)
    return [
        ('boosted_basic', 'XGBoost, three original inputs', FEATURES,
         XGBClassifier(**xgb, **baseline)),
        ('boosted_history', 'XGBoost, account activity counts and recency', BASE_HISTORY_FEATURES,
         XGBClassifier(**xgb, **baseline)),
        ('context_matched', 'XGBoost with recipient amount history', ALL_FEATURES,
         XGBClassifier(**xgb, **baseline)),
        ('context_fine', 'XGBoost with recipient amount history and finer splits', ALL_FEATURES,
         XGBClassifier(**xgb, n_estimators=250, learning_rate=.06, max_depth=5, min_child_weight=4, max_bin=768)),
        ('context_shallow', 'Shallower XGBoost with recipient amount history', ALL_FEATURES,
         XGBClassifier(**xgb, n_estimators=270, learning_rate=.055, max_depth=4, min_child_weight=2, max_bin=512)),
    ]


def run(csv_path, output, package=False):
    rows, x = dataset(csv_path)
    train = rows.step.le(TRAIN_END)
    validation = rows.step.gt(TRAIN_END) & rows.step.le(VALIDATION_END)
    test = rows.step.gt(VALIDATION_END)
    y_train, y_validation, y_test = rows.isFraud[train], rows.isFraud[validation], rows.isFraud[test]
    print(f'Train {train.sum():,} / validation {validation.sum():,} / test {test.sum():,}', flush=True)

    result = dict(train_rows=int(train.sum()), train_fraud=int(y_train.sum()), validation_rows=int(validation.sum()),
                  validation_fraud=int(y_validation.sum()), test_rows=int(test.sum()), test_fraud=int(y_test.sum()),
                  train_max_step=TRAIN_END, validation_max_step=VALIDATION_END,
                  note='Each historical input uses events from hours strictly earlier than its scoring hour.',
                  candidates=[])
    for key, label, features, model in candidates():
        start = time.monotonic()
        model.fit(x.loc[train, features], y_train)
        p = model.predict_proba(x.loc[validation, features])[:, 1]
        threshold = best_f1_threshold(y_validation, p)
        candidate = dict(key=key, label=label, validation=summary(y_validation, p, threshold))
        earlier_half = rows.step[validation].le((TRAIN_END + VALIDATION_END) // 2)
        candidate['validation_ap_by_half'] = [
            float(average_precision_score(y_validation[period], p[period])) for period in (earlier_half, ~earlier_half)
        ]
        result['candidates'].append(candidate)
        print(f"{label}: validation AP {candidate['validation']['average_precision']:.5f} "
              f"in {time.monotonic() - start:.1f}s", flush=True)
        if features != ALL_FEATURES:
            candidate['test'] = summary(y_test, model.predict_proba(x.loc[test, features])[:, 1], threshold)
        else:
            if 'best' not in result or min(candidate['validation_ap_by_half']) > min(best['validation_ap_by_half']):
                result['best'] = key
                best, winner, winner_features, winner_threshold = candidate, model, features, threshold

    predictions = winner.predict_proba(x.loc[test, winner_features])[:, 1]
    best['test'] = summary(y_test, predictions, winner_threshold)
    best['test_at_half'] = metrics(y_test, predictions)
    scaler, naive_bayes, filtering = fit_benchmark(x.loc[train], y_train)
    nb_validation = naive_bayes.predict_proba(scaler.transform(x.loc[validation, FEATURES]))[:, 1]
    nb_threshold = best_f1_threshold(y_validation, nb_validation)
    nb_test_inputs = x.loc[test, FEATURES]
    nb_scores = naive_bayes.predict_proba(scaler.transform(nb_test_inputs))[:, 1]
    nb_case = np.argmin(np.where(y_test, np.abs(nb_scores - nb_threshold), np.inf))
    result['naive_bayes'] = {
        'label': 'Gaussian Naive Bayes',
        **filtering, 'validation': summary(y_validation, nb_validation, nb_threshold),
        'test': summary(y_test, nb_scores, nb_threshold),
        'test_at_half': metrics(y_test, nb_scores),
        'example': explain_benchmark(scaler, naive_bayes, x.loc[train], nb_test_inputs.iloc[[nb_case]]),
    }
    history_test = x.loc[test]
    recipient_seen = (history_test.recipient_received_count + history_test.recipient_sent_count).gt(0)
    novelty = (~recipient_seen).to_numpy()
    result['recipient_novelty_only_test_ap'] = float(average_precision_score(y_test, novelty))
    result['test_by_recipient_history'] = {}
    for key, group in [('seen', ~novelty), ('unseen', novelty)]:
        subset = y_test.iloc[group]
        result['test_by_recipient_history'][key] = dict(rows=int(group.sum()), fraud=int(subset.sum()),
                                                        **(summary(subset, predictions[group], winner_threshold)
                                                           if subset.nunique() > 1 else {}))
    if package:
        package_winner(CACHE, winner, x.loc[train, winner_features], x.loc[test, winner_features],
                       predictions, result)
    output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)
    return winner, x, rows, result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paysim-csv', required=True, type=Path)
    parser.add_argument('--output', default=Path('history_results.json'), type=Path)
    parser.add_argument('--package', action='store_true', help='Write the verified winner for dashboard serving.')
    args = parser.parse_args()
    run(args.paysim_csv, args.output, package=args.package)
