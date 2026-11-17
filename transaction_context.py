"""Compare a transaction with the recipient's earlier activity."""
import numpy as np
import pandas as pd

from history_features import KEY_STRIDE

CONTEXT_FEATURES = [
    'recipient_prior_type_amount_ratio',
    'recipient_max_type_amount_ratio',
    'recipient_latest_type_amount_ratio',
]
NO_AMOUNT_REFERENCE = -2.0


def build_context(rows, targets):
    """Use only records from completed hours, matching recipient and transaction type."""
    steps = rows.step.to_numpy(dtype='int32')
    log_amounts = np.log1p(rows.amount.to_numpy())
    codes, _ = pd.factorize(rows.nameDest, sort=False)
    result = np.full((len(targets), len(CONTEXT_FEATURES)), NO_AMOUNT_REFERENCE, dtype='float32')
    selected = rows.type.iloc[targets].to_numpy()
    for kind in ('TRANSFER', 'CASH_OUT'):
        positions = np.flatnonzero(selected == kind)
        if not len(positions):
            continue
        event_rows = np.flatnonzero(rows.type.eq(kind).to_numpy())
        event_keys = codes[event_rows] * KEY_STRIDE + steps[event_rows]
        buckets = (pd.DataFrame({'key': event_keys, 'log_amount': log_amounts[event_rows]})
                   .groupby('key').log_amount.agg(['size', 'sum', 'max', 'median']))
        keys = buckets.index.to_numpy()
        by_account = buckets.groupby(keys // KEY_STRIDE, sort=False)
        cumulative = by_account[['size', 'sum']].cumsum()
        offsets = codes[targets[positions]] * KEY_STRIDE
        prior = np.searchsorted(keys, offsets + steps[targets[positions]], side='left') - 1
        latest = np.maximum(prior, 0)
        found = (prior >= 0) & (keys[latest] >= offsets)
        target_positions = positions[found]
        earlier = latest[found]
        references = np.column_stack([
            cumulative['sum'].to_numpy()[earlier] / cumulative['size'].to_numpy()[earlier],
            by_account['max'].cummax().to_numpy()[earlier],
            buckets['median'].to_numpy()[earlier],
        ])
        result[target_positions] = np.expm1(log_amounts[targets[target_positions], None] - references)
    return pd.DataFrame(result, index=targets, columns=CONTEXT_FEATURES)
