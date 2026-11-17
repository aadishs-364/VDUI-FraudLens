"""Build transaction context using completed hours only."""
import numpy as np
import pandas as pd

from history_features import KEY_STRIDE

CONTEXT_FEATURES = [
    'prior_hour_transactions', 'prior_three_hours_transactions',
    'prior_day_same_hour_transactions', 'prior_day_same_hour_type_count',
    'prior_day_same_hour_amount_ratio', 'recipient_prior_type_amount_ratio',
]
NO_AMOUNT_REFERENCE = -2.0


def amount_ratio(current, total_log_amount, count):
    """Compare with the prior geometric mean of (1 + amount)."""
    valid = count > 0
    mean_log_amount = np.divide(total_log_amount, count, out=np.zeros_like(total_log_amount), where=valid)
    return np.where(valid, np.expm1(np.log1p(current) - mean_log_amount), NO_AMOUNT_REFERENCE)


def build_context(rows, targets):
    steps = rows.step.to_numpy(dtype='int32')
    scoring_steps = steps[targets]
    prior_day = np.maximum(scoring_steps - 24, 0)
    all_amounts = rows.amount.to_numpy()
    scoring_amount = all_amounts[targets]
    hourly = np.bincount(steps, minlength=KEY_STRIDE)
    prefix = np.r_[0, hourly.cumsum()]
    result = pd.DataFrame(index=targets)
    result['prior_hour_transactions'] = hourly[scoring_steps - 1].astype('int32')
    result['prior_three_hours_transactions'] = (
        prefix[scoring_steps] - prefix[np.maximum(scoring_steps - 3, 0)]
    ).astype('int32')
    result['prior_day_same_hour_transactions'] = hourly[prior_day].astype('int32')

    type_count = np.zeros(len(targets), dtype='int32')
    previous_hour_amount = np.zeros(len(targets), dtype='float32')
    previous_recipient_amount = np.zeros(len(targets), dtype='float32')
    codes, _ = pd.factorize(rows.nameDest, sort=False)
    selected = rows.type.iloc[targets].to_numpy()
    for kind in ('TRANSFER', 'CASH_OUT'):
        positions = np.flatnonzero(selected == kind)
        if not len(positions):
            continue
        event_rows = np.flatnonzero(rows.type.eq(kind).to_numpy())
        event_steps = steps[event_rows]
        amounts = scoring_amount[positions]
        day_ago = prior_day[positions]
        log_amounts = np.log1p(all_amounts[event_rows])
        counts = np.bincount(event_steps, minlength=KEY_STRIDE)
        hour_amounts = np.bincount(event_steps, weights=log_amounts, minlength=KEY_STRIDE)
        type_count[positions] = counts[day_ago]
        previous_hour_amount[positions] = amount_ratio(amounts, hour_amounts[day_ago], counts[day_ago])

        event_keys = codes[event_rows] * KEY_STRIDE + event_steps
        buckets = pd.DataFrame({'key': event_keys, 'log_amount': log_amounts}).groupby('key').log_amount.agg(['size', 'sum'])
        keys = buckets.index.to_numpy()
        cumulative = buckets.groupby(keys // KEY_STRIDE, sort=False).cumsum()
        offsets = codes[targets[positions]] * KEY_STRIDE
        prior = np.searchsorted(keys, offsets + scoring_steps[positions], side='left') - 1
        latest = np.maximum(prior, 0)
        found = (prior >= 0) & (keys[latest] >= offsets)
        prior_count = np.where(found, cumulative['size'].to_numpy()[latest], 0)
        previous_recipient_amount[positions] = amount_ratio(amounts, cumulative['sum'].to_numpy()[latest], prior_count)

    result['prior_day_same_hour_type_count'] = type_count
    result['prior_day_same_hour_amount_ratio'] = previous_hour_amount
    result['recipient_prior_type_amount_ratio'] = previous_recipient_amount
    return result[CONTEXT_FEATURES]
