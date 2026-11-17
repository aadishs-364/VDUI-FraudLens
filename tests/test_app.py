import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from server import app, get_model, scored
from config import CACHE, DEFAULT_MODEL, FEATURES, HISTORY_MODEL, HISTORY_SCHEMA, MODEL_KEYS, MODEL_SCHEMA
from experiments import metrics, model_inputs
from history_benchmark import ALL_FEATURES
from history_features import HISTORY_FEATURES

c=TestClient(app)

def test_health_and_hosted_authorization(monkeypatch):
    assert c.get('/health').json()['status']=='ok'
    assert c.head('/health').status_code==200
    assert c.get('/ready').status_code==200
    monkeypatch.setenv('VDUI_HOSTED','1')
    monkeypatch.setenv('ADMIN_TOKEN','test-only-token')
    assert c.post('/api/reviews',json={'key':'domain','note':'Must not be saved'}).status_code==401
    assert c.post('/api/experiments',json={},headers={'Authorization':'Bearer test-only-token'}).status_code==405
    assert c.get('/api/experiments').json()['can_train'] is False

def test_exact_full_population():
    d=c.get('/api/overview').json()
    assert d['totals']['transactions']==6362620
    assert d['totals']['fraud']==8213
    assert sum(x['fraud'] for x in d['types'])==8213
    assert sum(x['transactions'] for x in d['timeline'])==6362620

def test_filter_consistency_and_zero_cases():
    d=c.get('/api/overview?kind=PAYMENT&start=100&end=200').json()
    assert d['totals']['fraud']==0
    assert sum(x['transactions'] for x in d['timeline'])==d['totals']['transactions']
    e=c.get('/api/evaluation?kind=PAYMENT').json()
    assert e['rows']==0 and e['precision']==0 and e['calibration']==[]
    assert c.get('/api/overview?start=200&end=100').status_code==422
    assert c.get('/api/evaluation?threshold=2').status_code==422
    assert c.get('/api/evaluation?model=unknown').status_code==422

def test_exact_test_population_not_enriched_sample():
    e=c.get('/api/evaluation').json()
    assert e['rows']==818514 and e['fraud']==4570
    assert e['tp']+e['fn']==4570
    assert sum(e[k] for k in ['tp','fp','fn','tn'])==818514
    report = json.loads((CACHE/'experiments.json').read_text())
    expected = next(model['at_half'] for model in report['models'] if model['key'] == DEFAULT_MODEL)
    assert {key: e[key] for key in ('tp', 'fp', 'fn', 'tn')} == {key: expected[key] for key in ('tp', 'fp', 'fn', 'tn')}

def test_threshold_monotonic_and_queue():
    a=c.get('/api/evaluation?threshold=0').json()
    b=c.get('/api/evaluation?threshold=1').json()
    assert a['tp']>=b['tp'] and a['fp']>=b['fp']
    rows=c.get('/api/transactions?status=missed').json()
    assert rows['total']==c.get('/api/evaluation').json()['fn']
    assert all(r['isFraud']==1 and r['fraud_probability']<.5 for r in rows['rows'])
    assert c.get('/api/transactions?query=nonexistent').json()['rows']==[]

def test_sampling_splits_and_results():
    report=json.loads((CACHE/'experiments.json').read_text())
    assert report['train_max_step']<report['validation_min_step']<=report['validation_max_step']<report['test_min_step']
    assert report['test_resampled'] is False
    assert report['model_schema'] == MODEL_SCHEMA
    assert report['features'] == FEATURES
    assert c.get('/api/meta').json()['models'] == [HISTORY_MODEL, *MODEL_KEYS]
    assert c.get('/api/evaluation?model=original').status_code == 422
    for m in report['models']:
        df=scored(m['key'])
        assert len(df)==818514 and df.isFraud.sum()==4570
        model = get_model(m['key'])
        assert list(model.feature_names_in_) == ['is_transfer', 'amount', 'hour']
        np.testing.assert_allclose(model.predict_proba(model_inputs(df))[:, 1],
                                   df.fraud_probability, atol=1e-12, rtol=0)
        general = c.get('/api/global', params={'model': m['key']}).json()
        assert general['model'] == m['key']
        assert {row['feature'] for row in general['rows']} == set(FEATURES)
        actual=metrics(df.isFraud,df.fraud_probability)
        for k in ['tp','fp','fn','tn']: assert actual[k]==m['at_half'][k]
        if m['key']!='weighted':
            assert m['train_rows_after']>report['train_rows']
            assert abs(m['fraud_after']/(m['train_rows_after']-m['fraud_after'])-.1)<.001

def test_model_inputs_ignore_every_balance_field():
    rows = pd.DataFrame({'type': ['TRANSFER', 'CASH_OUT'], 'amount': [100, 240], 'step': [50, 743]})
    with_balances = rows.assign(oldbalanceOrg=100, newbalanceOrig=0, oldbalanceDest=0,
                                newbalanceDest=100, errorBalanceOrig=0, errorBalanceDest=0)
    pd.testing.assert_frame_equal(model_inputs(rows), model_inputs(with_balances))
    assert model_inputs(rows).to_dict(orient='list') == {
        'is_transfer': [1, 0], 'amount': [100, 240], 'hour': [2, 23],
    }

@pytest.mark.parametrize('model', MODEL_KEYS)
def test_local_explanation_additivity(model):
    row=c.get('/api/transactions?model='+model).json()['rows'][0]
    r=c.get(f"/api/explain/{row['txn_id']}?model={model}")
    assert r.status_code==200,r.text
    e=r.json()
    assert abs(e['base']+sum(v['impact'] for v in e['contributions'])-e['probability'])<1e-5
    assert abs(e['probability']-row['fraud_probability'])<.00011
    assert {row['feature'] for row in e['contributions']} == set(FEATURES)

def test_history_model_preserves_the_holdout_and_uses_validation_cutoff():
    report = c.get('/api/history-benchmark').json()
    meta = c.get('/api/meta').json()
    assert meta['default_model'] == HISTORY_MODEL
    assert report['features'] == ALL_FEATURES
    winner = next(row for row in report['candidates'] if row['key'] == report['best'])
    threshold = winner['validation']['operating_point']['threshold']
    assert meta['model_thresholds'][HISTORY_MODEL] == threshold
    evaluation = c.get('/api/evaluation?model=history').json()
    assert evaluation['rows'] == 818514 and evaluation['fraud'] == 4570
    assert evaluation['threshold'] == threshold
    for key in ('tp', 'fp', 'fn', 'tn'):
        assert evaluation[key] == winner['test']['operating_point'][key]
    scored_rows = scored(HISTORY_MODEL)
    stored = pd.read_parquet(CACHE/f'{HISTORY_SCHEMA}.parquet').set_index('txn_id')
    assert set(stored.columns) == {*HISTORY_FEATURES, 'probability'}
    sample = scored_rows.sample(512, random_state=42).set_index('txn_id')
    x = model_inputs(sample).join(stored[list(HISTORY_FEATURES)], validate='one_to_one')[ALL_FEATURES]
    model = get_model(HISTORY_MODEL)
    assert list(model.feature_names_in_) == ALL_FEATURES
    np.testing.assert_allclose(model.predict_proba(x)[:, 1], sample.fraud_probability, atol=1e-9, rtol=0)
    global_shap = c.get('/api/global?model=history').json()
    assert {row['feature'] for row in global_shap['rows']} == set(ALL_FEATURES)


def test_history_explanation_reproduces_the_stored_score_and_decision():
    row = c.get('/api/transactions?model=history').json()['rows'][0]
    response = c.get(f"/api/explain/{row['txn_id']}?model=history")
    assert response.status_code == 200, response.text
    explanation = response.json()
    assert explanation['assessment']['flagged'] is True
    assert {row['feature'] for row in explanation['contributions']} == set(ALL_FEATURES)
    assert abs(explanation['base'] + sum(row['impact'] for row in explanation['contributions'])
               - explanation['probability']) < 1e-5
    assert abs(explanation['recorded_score'] - row['fraud_probability']) < 1e-9


def test_invalid_embed_and_cross_origin():
    assert c.post('/api/powerbi',json={'embed_url':'https://evil.test/reportEmbed'}).status_code==422
    assert c.post('/api/powerbi',json={'embed_url':'javascript:alert(1)'}).status_code==422
    assert c.post('/api/powerbi',json={'embed_url':''},headers={'Origin':'https://evil.test'}).status_code==403
    assert c.get('/api/artifact/no-such-file').status_code==422

def test_calibration_and_artifacts():
    e=c.get('/api/evaluation').json()
    assert sum(r['n'] for r in e['calibration'])==e['rows']
    assert all(0<=r['low']<=r['high']<=1 for r in e['calibration'])
    for route in ['/','/style.css','/app.js','/api/artifact/pdf','/api/artifact/pbix']:
        assert c.get(route).status_code==200
