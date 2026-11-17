"""Compute account activity from events strictly earlier than each scoring hour."""
import numpy as np
import pandas as pd

ACTIVITY_COLUMNS = ('count', 'count_24h', 'hours_since', 'transfers', 'cash_outs')
ROLES = (
    ('sender_sent', 'sender', 'sender'),
    ('sender_received', 'recipient', 'sender'),
    ('recipient_sent', 'sender', 'recipient'),
    ('recipient_received', 'recipient', 'recipient'),
)
HISTORY_FEATURES = tuple(f'{role}_{metric}' for role, _, _ in ROLES for metric in ACTIVITY_COLUMNS)
KEY_STRIDE = 1024
NO_HISTORY = KEY_STRIDE


def account_codes(rows):
    """Use IDs only as join keys, with the same code for an account in either role."""
    names = pd.concat((rows.nameOrig, rows.nameDest), ignore_index=True)
    codes, _ = pd.factorize(names, sort=False)
    if (codes < 0).any():
        raise ValueError('Account history requires both account IDs.')
    return {'sender': codes[:len(rows)].astype('int32'), 'recipient': codes[len(rows):].astype('int32')}


def activity_buckets(accounts, steps, transaction_types):
    entries = pd.DataFrame({
        'account': accounts, 'step': steps,
        'transfers': transaction_types == 'TRANSFER', 'cash_outs': transaction_types == 'CASH_OUT',
    })
    grouped = entries.groupby(['account', 'step'], sort=True, observed=True)
    buckets = grouped.agg(count=('transfers', 'size'), transfers=('transfers', 'sum'),
                          cash_outs=('cash_outs', 'sum')).reset_index()
    metrics = ['count', 'transfers', 'cash_outs']
    cumulative = buckets.groupby('account', sort=False)[metrics].cumsum().to_numpy(dtype='int32')
    keys = buckets.account.to_numpy(dtype='int64') * KEY_STRIDE + buckets.step.to_numpy()
    return keys, cumulative


def account_activity(keys, cumulative, accounts, steps):
    offsets = accounts.astype('int64') * KEY_STRIDE
    before = np.searchsorted(keys, offsets + steps, side='left') - 1
    # Repeated hourly records have one shared previous bucket, regardless of CSV order.
    latest = np.maximum(before, 0)
    found = (before >= 0) & (keys[latest] >= offsets)
    totals = np.where(found[:, None], cumulative[latest], 0)
    since = np.where(found, steps - (keys[latest] % KEY_STRIDE), NO_HISTORY)

    before_window = np.searchsorted(keys, offsets + np.maximum(steps - 24, 0), side='left') - 1
    window_pos = np.maximum(before_window, 0)
    found_window = (before_window >= 0) & (keys[window_pos] >= offsets)
    count_before_window = np.where(found_window, cumulative[window_pos, 0], 0)
    return dict(count=totals[:, 0], count_24h=totals[:, 0] - count_before_window,
                hours_since=since.astype('int16'), transfers=totals[:, 1], cash_outs=totals[:, 2])


def build_history(rows, targets):
    """Return model features for target row positions, with all types available as history."""
    steps = rows.step.to_numpy()
    if steps.min() < 1 or steps.max() >= KEY_STRIDE:
        raise ValueError(f'Expected simulation hours in 1–{KEY_STRIDE-1}.')
    codes = account_codes(rows)
    history = {}
    for event_side in ('sender', 'recipient'):
        keys, cumulative = activity_buckets(codes[event_side], steps, rows.type.to_numpy())
        for role, side, subject in ROLES:
            if event_side == side:
                summary = account_activity(keys, cumulative, codes[subject][targets], steps[targets])
                history.update({f'{role}_{metric}': values for metric, values in summary.items()})
    return pd.DataFrame(history, index=targets)[list(HISTORY_FEATURES)]
