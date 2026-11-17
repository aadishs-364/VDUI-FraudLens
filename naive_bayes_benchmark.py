"""Evaluate a balance-free Gaussian Naive Bayes adaptation of the IEEE benchmark."""
import numpy as np
from scipy.special import expit
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler

from config import FEATURES


def gaussian_evidence(model, scaled_inputs):
    """Return the exact contribution of each feature to log odds of fraud."""
    mean, variance = model.theta_, model.var_
    log_likelihoods = -.5 * (np.log(variance) + (scaled_inputs[:, None, :] - mean) ** 2 / variance)
    return log_likelihoods[:, 1] - log_likelihoods[:, 0]


def fit_benchmark(train, labels):
    # The paper does not specify its NB likelihood family. Gaussian is an
    # explicit choice for the numeric inputs in this balance-free adaptation.
    amount = train['amount']
    q1, q3 = amount.quantile([.25, .75])
    iqr = q3 - q1
    keep = amount.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    train, labels = train.loc[keep, FEATURES], labels.loc[keep]
    scaler = StandardScaler().fit(train)
    fraud_count = int(labels.sum())
    legit_count = len(labels) - fraud_count
    # Constant positive weights are algebraically equivalent to equal-class
    # duplication for the estimated Gaussian means, variances, and class priors.
    weights = np.where(labels.eq(1), legit_count / fraud_count, 1.)
    model = GaussianNB().fit(scaler.transform(train), labels, sample_weight=weights)
    return scaler, model, {'train_rows_after_filter': len(train), 'train_fraud_after_filter': fraud_count}


def explain_benchmark(scaler, model, training, row):
    import shap

    scaled = scaler.transform(row)
    contributions = gaussian_evidence(model, scaled)[0]
    prior_odds = float(np.log(model.class_prior_[1] / model.class_prior_[0]))
    probability = float(model.predict_proba(scaled)[0, 1])
    np.testing.assert_allclose(expit(prior_odds + contributions.sum()), probability, atol=1e-12)

    background = scaler.transform(training[FEATURES].sample(n=min(64, len(training)), random_state=42))
    explanation = shap.ExactExplainer(lambda v: model.predict_proba(v)[:, 1], background)(scaled)
    reference = float(explanation.base_values[0])
    shap_values = explanation.values[0]
    np.testing.assert_allclose(reference + shap_values.sum(), probability, atol=1e-10)
    return {
        'txn_id': int(row.index[0]), 'model_score': probability, 'reference_score': reference,
        'prior_log_odds': prior_odds,
        'features': [
            {'feature': name, 'value': float(row[name].iloc[0]), 'log_odds_contribution': float(odds),
             'score_contribution': float(impact)}
            for name, odds, impact in zip(FEATURES, contributions, shap_values)
        ],
    }
