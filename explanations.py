"""Human-readable context for real, checked model explanations.

Scores and SHAP values stay in their original 0..1 units in the API. The UI
displays scores out of 100 and contributions in score points, not probabilities.
"""

MODEL_LABELS = {
    'original': 'Original Random Forest',
    'weighted': 'Class-weighted Random Forest',
    'upsampling': 'Random oversampling Random Forest',
    'smote': 'SMOTE-NC Random Forest',
}

FEATURE_LABELS = {
    'is_transfer': 'Transaction type',
    'amount': 'Transaction amount',
    'oldbalanceOrg': 'Sender balance before',
    'newbalanceOrig': 'Sender balance after',
    'oldbalanceDest': 'Recipient balance before',
    'newbalanceDest': 'Recipient balance after',
    'errorBalanceOrig': 'Sender balance discrepancy',
    'errorBalanceDest': 'Recipient balance discrepancy',
    'hour': 'Hour in the simulation',
}


def number(value):
    return f'{value:,.2f}'.rstrip('0').rstrip('.')


def feature_context(feature, value):
    """Describe the observation without inventing a normal/fraud relationship."""
    value = float(value)
    units = f'{number(value)} simulated units'
    if feature == 'is_transfer':
        display = 'Account transfer' if value else 'Cash withdrawal'
        observation = ('This record is an account transfer.' if value
                       else 'This record is a cash withdrawal.')
        description = 'The model distinguishes account transfers from cash withdrawals.'
    elif feature == 'hour':
        display = f'Hour {int(value):02d} of 24'
        observation = f'This transaction occurred in hour {int(value):02d} of the simulated daily cycle.'
        description = 'Simulation time, not a verified real-world date or banking timestamp.'
    elif feature in ('errorBalanceOrig', 'errorBalanceDest'):
        sender = feature == 'errorBalanceOrig'
        owner = 'sender' if sender else 'recipient'
        display = units
        if abs(value) <= .01:
            observation = f'The {owner} balance change matches the recorded transaction amount, within 0.01 simulated units.'
        else:
            above = value > 0 if sender else value < 0
            observation = (f'The recorded {owner} ending balance is {number(abs(value))} units '
                           f'{"above" if above else "below"} the simple balance expected from this transaction.')
        description = ('Checks whether the transaction amount agrees with the recorded balance change. '
                       'A discrepancy alone does not establish fraud; unavailable balances and rounding can matter.')
    else:
        display = units
        facts = {
            'amount': f'The recorded transaction amount is {units}.',
            'oldbalanceOrg': f'The sender had {units} recorded before the transaction.',
            'newbalanceOrig': f'The sender had {units} recorded after the transaction.',
            'oldbalanceDest': f'The recipient had {units} recorded before the transaction.',
            'newbalanceDest': f'The recipient had {units} recorded after the transaction.',
        }
        observation = facts[feature]
        description = ('Amounts are synthetic PaySim units, not an identified currency.' if feature == 'amount'
                       else 'Recorded account balance. A zero can represent unavailable balance information.')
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
