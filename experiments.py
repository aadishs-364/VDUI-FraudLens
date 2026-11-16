"""Fair training-only resampling. Validation selects threshold; test stays untouched."""
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from imblearn.over_sampling import RandomOverSampler, SMOTENC
from config import SOURCE, CACHE, FEATURES, PRIMITIVES

def derived(x):
    x = x.copy()
    x['errorBalanceOrig'] = x.newbalanceOrig + x.amount - x.oldbalanceOrg
    x['errorBalanceDest'] = x.oldbalanceDest + x.amount - x.newbalanceDest
    return x[FEATURES]

def metrics(y, p, threshold=.5):
    y, flag = np.asarray(y).astype(bool), np.asarray(p) >= threshold
    tp, fp, fn, tn = [int(v.sum()) for v in (y & flag, ~y & flag, y & ~flag, ~y & ~flag)]
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=tp/(tp+fp) if tp+fp else 0., recall=tp/(tp+fn) if tp+fn else 0., f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0., threshold=threshold)

def run(progress=lambda s: print(s, flush=True)):
    m = pd.read_parquet(SOURCE / 'data/processed/model_base.parquet')
    past = m[m.is_test.eq(0)]
    cutoff = int(past.step.quantile(.8))
    train = past[past.step.le(cutoff)]
    val = past[past.step.gt(cutoff)]
    test = m[m.is_test.eq(1)]
    if len(train) > 160000:
        train, _ = train_test_split(train, train_size=160000, stratify=train.isFraud, random_state=42)
    assert train.step.max() < val.step.min() and val.step.max() < test.step.min()
    assert set(train.txn_id).isdisjoint(val.txn_id) and set(train.txn_id).isdisjoint(test.txn_id)
    scaler = StandardScaler().fit(train[PRIMITIVES])
    x = pd.DataFrame(scaler.transform(train[PRIMITIVES]), columns=PRIMITIVES)
    # Type and hour are categorical: never synthesize fractional categories.
    x[['is_transfer','hour']] = train[['is_transfer','hour']].to_numpy()
    y = train.isFraud.to_numpy()
    report = {'seed':42, 'train_rows':len(train), 'train_fraud':int(y.sum()), 'train_max_step':int(train.step.max()), 'validation_rows':len(val), 'validation_min_step':int(val.step.min()), 'validation_max_step':int(val.step.max()), 'test_rows':len(test), 'test_fraud':int(test.isFraud.sum()), 'test_min_step':int(test.step.min()), 'target_minority_majority_ratio':.1, 'test_resampled':False, 'note':'All three experiments share the same stratified 160,000-row training cap, validation period, forest parameters, and untouched future test period. Original project RF used more training data; compare new methods to the new weighted baseline.', 'models':[]}
    samplers = [('weighted','Class-weighted RF',None),('upsampling','Random oversampling',RandomOverSampler(sampling_strategy=.1,random_state=42)),('smote','SMOTE-NC',SMOTENC(categorical_features=[0,6],sampling_strategy=.1,k_neighbors=min(5,int(y.sum())-1),random_state=42))]
    for key,label,sampler in samplers:
        progress(f'Training {label}…')
        started = time.perf_counter()
        xr, yr = sampler.fit_resample(x,y) if sampler else (x.copy(),y.copy())
        raw = pd.DataFrame(scaler.inverse_transform(xr), columns=PRIMITIVES)
        raw[['is_transfer','hour']] = xr[['is_transfer','hour']].to_numpy()
        assert raw.is_transfer.isin([0,1]).all() and raw.hour.isin(range(24)).all()
        model = RandomForestClassifier(n_estimators=60, max_depth=16, min_samples_leaf=2, n_jobs=2, random_state=42, class_weight='balanced_subsample' if sampler is None else None)
        model.fit(derived(raw), yr)
        vp = model.predict_proba(val[FEATURES])[:,1]
        precision, recall, thresholds = precision_recall_curve(val.isFraud,vp)
        f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
        chosen = float(thresholds[np.argmax(f1)])
        p = model.predict_proba(test[FEATURES])[:,1]
        row = dict(key=key,label=label,train_rows_after=len(yr),fraud_after=int(np.sum(yr)),seconds=round(time.perf_counter()-started,2),average_precision=float(average_precision_score(test.isFraud,p)),roc_auc=float(roc_auc_score(test.isFraud,p)),validation_threshold=chosen,at_half=metrics(test.isFraud,p),at_validation_threshold=metrics(test.isFraud,p,chosen))
        joblib.dump(model, CACHE / f'{key}.joblib')
        pd.DataFrame({'txn_id':test.txn_id.to_numpy(),'probability':p}).to_parquet(CACHE / f'{key}_scores.parquet',index=False)
        report['models'].append(row)
    temp = CACHE / 'experiments.tmp.json'
    temp.write_text(json.dumps(report,indent=2))
    temp.replace(CACHE / 'experiments.json')
    progress('Completed')
    return report

if __name__ == '__main__':
    run()
