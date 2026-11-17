"""Train balance-free forests offline and score the original chronological test period."""
import argparse
import json
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import CACHE, FEATURES, MODEL_KEYS, MODEL_SCHEMA, SOURCE

SEED = 42
TRAIN_END = 260
VALIDATION_END = 323
TRAIN_CAP = 160_000
INPUT_COLUMNS = ['step', 'type', 'amount', 'isFraud']


def model_inputs(rows):
    """Build the same three model inputs from the raw fields for training and serving."""
    return pd.DataFrame({
        'is_transfer': rows.type.eq('TRANSFER').astype('int8'),
        'amount': rows.amount,
        'hour': (rows.step % 24).astype('int8'),
    }, index=rows.index)[FEATURES]


def metrics(y, p, threshold=.5):
    y, flag = np.asarray(y).astype(bool), np.asarray(p) >= threshold
    tp, fp, fn, tn = [int(v.sum()) for v in (y & flag, ~y & flag, y & ~flag, ~y & ~flag)]
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/(tp+fp) if tp+fp else 0.,
                recall=tp/(tp+fn) if tp+fn else 0.,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0., threshold=threshold)


def load_rows(csv_path, cache):
    if csv_path is None:
        path = SOURCE / 'data/processed/model_base.parquet'
        rows = pd.read_parquet(path, columns=['txn_id', *INPUT_COLUMNS])
    else:
        rows = pd.read_csv(csv_path, usecols=INPUT_COLUMNS,
                           dtype={'step': 'int16', 'type': 'category', 'isFraud': 'int8'})
        rows.index.name = 'txn_id'
        rows = rows.reset_index()

    rows = rows.loc[rows.type.isin(['TRANSFER', 'CASH_OUT'])]
    past = rows.loc[rows.step.le(VALIDATION_END)]
    test = pd.read_parquet(cache / 'test.parquet', columns=['txn_id', *INPUT_COLUMNS])
    # Transaction IDs are the original zero-based CSV row positions. Verify the
    # split against the packaged data before publishing replacement predictions.
    supplied_test = rows.loc[rows.step.gt(VALIDATION_END)].set_index('txn_id').sort_index()
    saved_test = test.set_index('txn_id').sort_index()
    pd.testing.assert_frame_equal(supplied_test[INPUT_COLUMNS], saved_test[INPUT_COLUMNS],
                                  check_dtype=False, check_index_type=False,
                                  check_categorical=False, check_exact=True)
    if (past.txn_id.duplicated().any() or test.txn_id.duplicated().any()
            or past.txn_id.isin(test.txn_id).any()):
        raise ValueError('Expected unique transaction IDs across chronological partitions.')
    return past, test


def train_inputs(train, sampler):
    x = model_inputs(train)
    y = train.isFraud.to_numpy()
    if sampler is None:
        return x, y
    if isinstance(sampler, RandomOverSampler):
        return sampler.fit_resample(x, y)

    # SMOTE-NC operates on distances. Scale its one numeric feature with
    # training statistics and keep type and hour discrete.
    scaler = StandardScaler()
    x['amount'] = scaler.fit_transform(x[['amount']]).ravel()
    sampled, labels = sampler.fit_resample(x, y)
    sampled['amount'] = scaler.inverse_transform(sampled[['amount']]).ravel().clip(min=0)
    if not sampled.is_transfer.isin([0, 1]).all() or not sampled.hour.isin(range(24)).all():
        raise ValueError('Resampling produced an invalid transaction type or hour.')
    return sampled, labels


def global_shap(model, sample):
    import shap

    explanation = shap.TreeExplainer(model)(sample)[:, :, 1]
    predicted = model.predict_proba(sample)[:, 1]
    if not np.allclose(explanation.base_values + explanation.values.sum(axis=1), predicted):
        raise ValueError('Global SHAP contributions do not reproduce the model scores.')
    return [
        {'feature': feature, 'mean_abs_shap': float(importance)}
        for feature, importance in zip(FEATURES, np.abs(explanation.values).mean(axis=0))
    ]


def run(csv_path=None, cache=CACHE):
    past, test = load_rows(csv_path, cache)
    train = past.loc[past.step.le(TRAIN_END)]
    validation = past.loc[past.step.gt(TRAIN_END)]
    if len(train) > TRAIN_CAP:
        train, _ = train_test_split(train, train_size=TRAIN_CAP, stratify=train.isFraud, random_state=SEED)
    if not train.step.max() < validation.step.min() <= VALIDATION_END < test.step.min():
        raise ValueError('Training, validation and test periods must be chronological and disjoint.')

    validation_inputs, test_inputs = model_inputs(validation), model_inputs(test)
    sample = test_inputs.sample(n=min(2_000, len(test)), random_state=SEED)
    report = dict(
        model_schema=MODEL_SCHEMA, features=FEATURES, seed=SEED,
        train_rows=len(train), train_fraud=int(train.isFraud.sum()), train_max_step=int(train.step.max()),
        validation_rows=len(validation), validation_min_step=int(validation.step.min()),
        validation_max_step=int(validation.step.max()), test_rows=len(test), test_fraud=int(test.isFraud.sum()),
        test_min_step=int(test.step.min()), target_minority_majority_ratio=.1, test_resampled=False,
        shap_sample_rows=len(sample),
        note='The three forests use the same training rows, validation period and complete future test set. '
             'Inputs are transaction type, amount and simulated hour of day.',
        models=[],
    )
    methods = [
        ('Class-weighted RF', None),
        ('Random oversampling', RandomOverSampler(sampling_strategy=.1, random_state=SEED)),
        ('SMOTE-NC', SMOTENC(categorical_features=['is_transfer', 'hour'], sampling_strategy=.1,
                             k_neighbors=min(5, report['train_fraud']-1), random_state=SEED)),
    ]
    # Complete every model and scoring file before replacing an existing bundle.
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        staged = Path(directory)
        for key, (label, sampler) in zip(MODEL_KEYS, methods):
            print(f'Training {label}…', flush=True)
            started = time.perf_counter()
            x, y = train_inputs(train, sampler)
            model = RandomForestClassifier(
                n_estimators=60, max_depth=16, min_samples_leaf=2, n_jobs=2, random_state=SEED,
                class_weight='balanced_subsample' if sampler is None else None,
            )
            model.fit(x, y)
            vp = model.predict_proba(validation_inputs)[:, 1]
            precision, recall, thresholds = precision_recall_curve(validation.isFraud, vp)
            f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1], 1e-12)
            chosen = float(thresholds[np.argmax(f1)])
            p = model.predict_proba(test_inputs)[:, 1]
            row = dict(key=key, label=label, train_rows_after=len(y), fraud_after=int(np.sum(y)),
                       seconds=round(time.perf_counter()-started, 2),
                       average_precision=float(average_precision_score(test.isFraud, p)),
                       roc_auc=float(roc_auc_score(test.isFraud, p)), validation_threshold=chosen,
                       at_half=metrics(test.isFraud, p),
                       at_validation_threshold=metrics(test.isFraud, p, chosen),
                       global_shap=global_shap(model, sample))
            joblib.dump(model, staged / f'{MODEL_SCHEMA}-{key}.joblib', compress=3)
            pd.DataFrame({'txn_id': test.txn_id.to_numpy(), 'probability': p}).to_parquet(
                staged / f'{MODEL_SCHEMA}-{key}_scores.parquet', index=False,
            )
            report['models'].append(row)

        for artifact in staged.iterdir():
            artifact.replace(cache / artifact.name)
        pending = staged / 'experiments.json'
        pending.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        pending.replace(cache / pending.name)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--paysim-csv', type=Path, help='Original PaySim CSV or its single-file ZIP.')
    args = parser.parse_args()
    run(args.paysim_csv)
