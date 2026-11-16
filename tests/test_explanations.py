"""Regression checks for faithful examples, decision context and removed training."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from server import app, scored
from explanations import decision_context, feature_context, select_cases

client = TestClient(app)


def test_training_is_not_an_application_action():
    assert client.post('/api/experiments', json={}).status_code == 405
    assert client.get('/api/experiments').json()['can_train'] is False
    assert 'post' not in client.get('/openapi.json').json()['paths']['/api/experiments']
    script = client.get('/app.js').text
    assert 'id="train"' not in script
    assert 'Run locally to retrain' not in script


@pytest.mark.parametrize('model', ['original', 'weighted', 'upsampling', 'smote'])
def test_examples_are_real_and_obey_their_labels_and_thresholds(model):
    response = client.get('/api/explanation-cases', params={'model': model, 'threshold': .5})
    assert response.status_code == 200
    data = response.json()
    assert data['rows'] == 818514
    assert len(data['cases']) == 5
    rows = scored(model).set_index('txn_id')
    seen = set()
    for example in data['cases']:
        transaction = example['transaction']
        if transaction is None:
            continue
        txn_id = transaction['txn_id']
        assert txn_id not in seen
        seen.add(txn_id)
        row = rows.loc[txn_id]
        assert transaction['probability'] == float(row.fraud_probability)
        assert transaction['actual'] == int(row.isFraud)
        assert transaction['flagged'] == (row.fraud_probability >= .5)
        assert 324 <= transaction['step'] <= 743
        if example['key'] == 'strong_fraud':
            assert row.isFraud == 1 and row.fraud_probability >= .9
        elif example['key'] == 'borderline':
            assert row.isFraud == 1 and .5 <= row.fraud_probability <= .6
        elif example['key'] == 'missed_fraud':
            assert row.isFraud == 1 and row.fraud_probability < .5
        elif example['key'] == 'false_alarm':
            assert row.isFraud == 0 and row.fraud_probability >= .5
        elif example['key'] == 'legitimate':
            assert row.isFraud == 0 and row.fraud_probability <= .1


def test_examples_respect_empty_and_filtered_test_scopes():
    for params in [{'kind': 'PAYMENT'}, {'start': 1, 'end': 323}]:
        data = client.get('/api/explanation-cases', params=params).json()
        assert data['rows'] == 0
        assert all(example['transaction'] is None for example in data['cases'])
    data = client.get('/api/explanation-cases?kind=TRANSFER&start=350&end=400').json()
    assert all(example['transaction']['type'] == 'TRANSFER' and 350 <= example['transaction']['step'] <= 400
               for example in data['cases'] if example['transaction'])
    assert client.get('/api/explanation-cases?start=400&end=350').status_code == 422


def test_a_borderline_example_is_never_fabricated():
    rows = pd.DataFrame([
        dict(txn_id=1, fraud_probability=1., isFraud=1, amount=100, type='TRANSFER', step=400),
        dict(txn_id=2, fraud_probability=0., isFraud=0, amount=100, type='CASH_OUT', step=400),
    ])
    cases = {case['key']: case for case in select_cases(rows, .5)}
    assert cases['borderline']['transaction'] is None
    assert cases['false_alarm']['transaction'] is None
    assert cases['strong_fraud']['transaction']['txn_id'] == 1
    assert cases['legitimate']['transaction']['txn_id'] == 2


def test_threshold_changes_flag_but_not_shap_for_the_same_transaction():
    cases = client.get('/api/explanation-cases').json()['cases']
    transaction = next(case['transaction'] for case in cases if case['key'] == 'borderline')
    txn_id = transaction['txn_id']
    low = client.get(f'/api/explain/{txn_id}?threshold=0').json()
    high = client.get(f'/api/explain/{txn_id}?threshold=1').json()
    assert low['assessment']['flagged'] is True
    assert high['assessment']['flagged'] is False
    assert low['contributions'] == high['contributions']
    assert low['base'] == high['base'] and low['probability'] == high['probability']
    assert low['additivity_verified'] is True
    assert np.isclose(low['base'] + low['positive_total'] + low['negative_total'], low['probability'], atol=1e-5)
    for feature in low['contributions']:
        assert feature['label'] and feature['display_value'] and feature['observation']
    assert client.get(f'/api/explain/{txn_id}?threshold=2').status_code == 422


def test_wrong_predictions_are_named_without_changing_the_known_label():
    cases = client.get('/api/explanation-cases').json()['cases']
    for key, expected, actual in [('missed_fraud', 'Missed fraud', 1), ('false_alarm', 'False alarm', 0)]:
        transaction = next(case['transaction'] for case in cases if case['key'] == key)
        explanation = client.get(f"/api/explain/{transaction['txn_id']}").json()
        assert explanation['actual'] == actual
        assert explanation['assessment']['outcome'] == expected


def test_score_endpoints_and_discrepancy_signs_are_explained_correctly():
    assert decision_context(.5, .5, 1)['flagged'] is True
    assert decision_context(1., 1., 0)['outcome'] == 'False alarm'
    assert decision_context(0., 0., 1)['flagged'] is True
    rounded_below = decision_context(np.nextafter(.5, 0.), .5, 1)
    assert rounded_below['flagged'] is False
    assert 'unrounded score is slightly below' in rounded_below['reason']
    assert 'above' in feature_context('errorBalanceOrig', 100)['observation']
    assert 'below' in feature_context('errorBalanceOrig', -100)['observation']
    assert 'below' in feature_context('errorBalanceDest', 100)['observation']
    assert 'above' in feature_context('errorBalanceDest', -100)['observation']
    assert 'matches' in feature_context('errorBalanceOrig', .001)['observation']


def test_export_applies_the_same_type_and_time_filters():
    response = client.get('/api/export?kind=TRANSFER&start=350&end=350&threshold=.3')
    assert response.status_code == 200
    from io import StringIO
    rows = pd.read_csv(StringIO(response.text))
    assert not rows.empty
    assert rows.type.eq('TRANSFER').all() and rows.step.eq(350).all()
    assert (rows.predicted_fraud == (rows.fraud_probability >= .3)).all()
    assert client.get('/api/export?start=400&end=350').status_code == 422


def test_explanation_frontend_is_served_as_a_module():
    assert 'type="module"' in client.get('/').text
    response = client.get('/explanation-view.js')
    assert response.status_code == 200
    assert 'export function explanationCard' in response.text
