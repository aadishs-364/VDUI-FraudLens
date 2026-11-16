import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from server import app, data, scored
from config import CACHE, FEATURES
from experiments import derived, metrics

c=TestClient(app)

def test_health_and_hosted_authorization(monkeypatch):
    assert c.get('/health').json()['status']=='ok'
    assert c.head('/health').status_code==200
    assert c.get('/ready').status_code==200
    monkeypatch.setenv('VDUI_HOSTED','1')
    monkeypatch.setenv('ADMIN_TOKEN','test-only-token')
    assert c.post('/api/reviews',json={'key':'domain','note':'Must not be saved'}).status_code==401
    assert c.post('/api/experiments',json={},headers={'Authorization':'Bearer test-only-token'}).status_code==403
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
    assert e['fn']==8 and e['fp']==1

def test_threshold_monotonic_and_queue():
    a=c.get('/api/evaluation?threshold=0').json()
    b=c.get('/api/evaluation?threshold=1').json()
    assert a['tp']>=b['tp'] and a['fp']>=b['fp']
    rows=c.get('/api/transactions?status=missed').json()
    assert rows['total']==8
    assert all(r['isFraud']==1 and r['fraud_probability']<.5 for r in rows['rows'])
    assert c.get('/api/transactions?query=nonexistent').json()['rows']==[]

def test_sampling_splits_and_results():
    report=json.loads((CACHE/'experiments.json').read_text())
    assert report['train_max_step']<report['validation_min_step']<=report['validation_max_step']<report['test_min_step']
    assert report['test_resampled'] is False
    for m in report['models']:
        df=scored(m['key'])
        assert len(df)==818514 and df.isFraud.sum()==4570
        actual=metrics(df.isFraud,df.fraud_probability)
        for k in ['tp','fp','fn','tn']: assert actual[k]==m['at_half'][k]
        if m['key']!='weighted':
            assert m['train_rows_after']>report['train_rows']
            assert abs(m['fraud_after']/(m['train_rows_after']-m['fraud_after'])-.1)<.001

def test_derived_balance_identity():
    x=pd.DataFrame([dict(is_transfer=1,amount=100,oldbalanceOrg=200,newbalanceOrig=100,oldbalanceDest=20,newbalanceDest=120,hour=5)])
    d=derived(x)
    assert list(d.columns)==FEATURES
    assert d.errorBalanceOrig.iloc[0]==0 and d.errorBalanceDest.iloc[0]==0

@pytest.mark.parametrize('model',['original','weighted','upsampling','smote'])
def test_local_explanation_additivity(model):
    row=c.get('/api/transactions?model='+model).json()['rows'][0]
    r=c.get(f"/api/explain/{row['txn_id']}?model={model}")
    assert r.status_code==200,r.text
    e=r.json()
    assert abs(e['base']+sum(v['impact'] for v in e['contributions'])-e['probability'])<1e-5
    assert abs(e['probability']-row['fraud_probability'])<.00011
    assert len(e['contributions'])==9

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
