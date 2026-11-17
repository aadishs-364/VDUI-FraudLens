"""Human-readable context for real, checked model explanations.

Scores and SHAP values stay in their original 0..1 units in the API. The UI
displays scores out of 100 and contributions in score points, not probabilities.
"""

from history_features import ACTIVITY_COLUMNS, NO_HISTORY, ROLES
from transaction_context import NO_AMOUNT_REFERENCE

MODEL_LABELS = {
    'history': 'Account and network history model',
    'weighted': 'Class-weighted Random Forest',
    'upsampling': 'Random oversampling Random Forest',
    'smote': 'SMOTE-NC Random Forest',
}

FEATURE_LABELS = {
    'is_transfer': 'Transaction type',
    'amount': 'Transaction amount',
    'hour': 'Hour of day in the simulation',
}


ACTIVITY_SUBJECTS = {
    'sender_sent': 'Sender outgoing',
    'sender_received': 'Sender incoming',
    'recipient_sent': 'Recipient outgoing',
    'recipient_received': 'Recipient incoming',
}
ACTIVITY_LABELS = {
    'count': 'transactions',
    'count_24h': 'transactions in prior 24 hours',
    'hours_since': 'hours since last transaction',
    'transfers': 'transfers',
    'cash_outs': 'cash-outs',
}
HISTORY_CONTEXT = {f'{role}_{metric}': (ACTIVITY_SUBJECTS[role], metric)
                   for role, _, _ in ROLES for metric in ACTIVITY_COLUMNS}
FEATURE_LABELS.update({feature: f'{subject} {ACTIVITY_LABELS[metric]}'
                       for feature, (subject, metric) in HISTORY_CONTEXT.items()})

NETWORK_COUNTS = {
    'prior_hour_transactions': 'All transactions in the previous hour',
    'prior_three_hours_transactions': 'All transactions in the previous three hours',
    'prior_day_same_hour_transactions': 'All transactions in the same hour yesterday',
    'prior_day_same_hour_type_count': 'Same-type transactions in the same hour yesterday',
}
AMOUNT_COMPARISONS = {
    'prior_day_same_hour_amount_ratio': ('Amount vs. same hour yesterday',
                                         'same-type transactions in the same hour yesterday'),
    'recipient_prior_type_amount_ratio': ('Amount vs. recipient history',
                                          'earlier same-type transactions sent to this recipient'),
}
FEATURE_LABELS.update(NETWORK_COUNTS)
FEATURE_LABELS.update({feature: label for feature, (label, _) in AMOUNT_COMPARISONS.items()})


def feature_context(feature, value):
    if feature in HISTORY_CONTEXT:
        subject, metric = HISTORY_CONTEXT[feature]
        if metric == 'hours_since':
            display = 'No earlier record' if value == NO_HISTORY else f'{int(value):,} h'
            observation = (f'{subject} activity has no earlier record.' if value == NO_HISTORY
                           else f'The last {subject.lower()} transaction was {display} earlier.')
        else:
            display = f'{int(value):,}'
            observation = f'{subject} activity includes {display} {ACTIVITY_LABELS[metric]}.'
        description = 'Computed from transaction records before the scored simulation hour.'
    elif feature in NETWORK_COUNTS:
        display = f'{int(value):,}'
        observation = f'{NETWORK_COUNTS[feature]} numbered {display}.'
        description = 'Transaction volume measured across the network during completed hours.'
    elif feature in AMOUNT_COMPARISONS:
        _, reference = AMOUNT_COMPARISONS[feature]
        display = f'{value + 1:,.2f}×' if value != NO_AMOUNT_REFERENCE else 'No earlier amount'
        observation = (f'The amount was {display} the historical reference for {reference}.'
                       if value != NO_AMOUNT_REFERENCE else f'There were no {reference}.')
        description = 'Compares the amount with the geometric mean for ' + reference + ', using amounts plus one.'
    elif feature == 'is_transfer':
        display = 'Account transfer' if value else 'Cash withdrawal'
        observation = f'The recorded type is {display.lower()}.'
        description = 'The two supported PaySim transaction types.'
    elif feature == 'hour':
        display = f'Hour {int(value):02d} of 24'
        observation = f'This transaction occurred in hour {int(value):02d} of the simulated daily cycle.'
        description = 'Hour of day derived from the simulation step.'
    else:
        display = f'{value:,.2f}'.rstrip('0').rstrip('.') + ' simulated units'
        observation = f'The recorded transaction amount is {display}.'
        description = 'The amount recorded by the simulator.'
    return dict(label=FEATURE_LABELS[feature], display_value=display,
                observation=observation, description=description)


def decision_context(probability, threshold, actual):
    flagged = probability >= threshold
    margin = probability - threshold
    near = abs(margin) <= .1 + 1e-12
    if near:
        signal = 'Near the review threshold'
        uncertainty = ('The score is within 10 points of the review threshold. A small threshold change '
                       'could change the flag. This describes decision sensitivity, not a statistical confidence interval.')
    elif probability >= .9:
        signal = 'Strong fraud signal'
        uncertainty = 'A high model score is strong support for fraud in this model, not proof or a guaranteed chance of fraud.'
    elif probability <= .1:
        signal = 'Strong legitimate signal'
        uncertainty = 'A low model score favours legitimate activity. The model can still miss fraud.'
    else:
        signal = 'Intermediate model score'
        uncertainty = 'Interpret the supporting and opposing features together. The score is not a calibrated probability.'
    outcome = ('Correct fraud flag' if actual else 'False alarm') if flagged else ('Missed fraud' if actual else 'Correctly left unflagged')
    displayed_score, displayed_threshold = f'{probability * 100:.2f}', f'{threshold * 100:.2f}'
    if displayed_score == displayed_threshold and probability != threshold:
        reason = (f'The unrounded score is slightly {"above" if flagged else "below"} the review threshold. '
                  'The displayed values look equal because they are rounded.')
    else:
        reason = (f'The recorded model score is {displayed_score}/100, '
                  f'{"at or above" if flagged else "below"} the review threshold of {displayed_threshold}/100.')
    return dict(flagged=bool(flagged), threshold=threshold, margin=margin,
                near_threshold=near, signal=signal, uncertainty=uncertainty,
                decision='Flagged for review' if flagged else 'Not flagged', outcome=outcome,
                reason=reason)


def select_cases(df, threshold):
    """Choose genuine labelled test rows; never synthesize a missing example."""
    p, y = df.fraud_probability, df.isFraud
    flagged = p >= threshold
    specs = [
        ('strong_fraud', 'Strong fraud signal', 'Known fraud with a score of at least 90/100 and a review flag.',
         y.eq(1) & flagged & p.ge(.9), .99),
        ('borderline', 'Borderline fraud flag', 'Known fraud flagged within 10 score points above the threshold.',
         y.eq(1) & flagged & p.le(threshold + .1 + 1e-12), threshold),
        ('missed_fraud', 'Fraud the model missed', 'Known fraud with a score below the review threshold.',
         y.eq(1) & ~flagged, threshold),
        ('false_alarm', 'A false alarm', 'A known legitimate transaction that the model flagged.',
         y.eq(0) & flagged, threshold),
        ('legitimate', 'Clear legitimate example', 'Known legitimate activity with a score no higher than 10/100 and no review flag.',
         y.eq(0) & ~flagged & p.le(.1), .01),
    ]
    cases, used = [], set()
    for key, title, description, mask, target in specs:
        # Select by index rather than copying a large legitimate-transaction
        # frame twice. The hosted application has a limited memory budget.
        eligible = mask & ~df.txn_id.isin(used)
        transaction = None
        if eligible.any():
            index = (p - target).abs().where(eligible).idxmin()
            row = df.loc[index]
            txn_id = int(row.txn_id)
            used.add(txn_id)
            transaction = dict(txn_id=txn_id, probability=float(row.fraud_probability),
                               actual=int(row.isFraud), amount=float(row.amount), type=str(row.type),
                               step=int(row.step),
                               **decision_context(float(row.fraud_probability), threshold, int(row.isFraud)))
        cases.append(dict(key=key, title=title, description=description,
                          matching_count=int(mask.sum()), transaction=transaction))
    return cases
