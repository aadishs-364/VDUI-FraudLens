import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from history_features import NO_HISTORY, build_history
from transaction_context import build_context


def sample_transactions():
    return pd.DataFrame([
        (1, 'CASH_OUT', 'B', 'D'),
        (2, 'PAYMENT', 'A', 'B'),
        (2, 'TRANSFER', 'C', 'B'),
        (25, 'TRANSFER', 'A', 'B'),
        (25, 'CASH_OUT', 'B', 'D'),
        (26, 'PAYMENT', 'B', 'A'),
    ], columns=['step', 'type', 'nameOrig', 'nameDest'])


def test_prior_account_activity_excludes_the_entire_current_hour():
    rows = sample_transactions()
    result = build_history(rows, np.array([3, 4]))
    transfer, cashout = result.loc[3], result.loc[4]
    assert transfer.sender_sent_count == 1
    assert transfer.sender_sent_hours_since == 23
    assert transfer.sender_received_count == 0
    assert transfer.sender_received_hours_since == NO_HISTORY
    assert transfer.recipient_received_count == transfer.recipient_received_count_24h == 2
    assert transfer.recipient_received_transfers == 1
    assert transfer.recipient_sent_count == transfer.recipient_sent_count_24h == 1
    assert cashout.sender_received_count == 2
    assert cashout.sender_sent_count == 1


def test_following_rows_and_withheld_columns_do_not_change_features():
    rows = sample_transactions()
    expected = build_history(rows, np.array([3]))
    changed = rows.iloc[:4].assign(isFraud=1, oldbalanceOrg=3_000_000, newbalanceOrig=0,
                                  oldbalanceDest=0, newbalanceDest=0, amount=10_000)
    pd.testing.assert_frame_equal(expected, build_history(changed, np.array([3])))
    shuffled = rows.iloc[[5, 4, 2, 3, 1, 0]].reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, build_history(shuffled, np.array([3])))


def test_twenty_four_hour_window_includes_exact_boundary():
    rows = sample_transactions()
    result = build_history(rows, np.array([5])).iloc[0]
    assert result.sender_sent_count == 2
    assert result.sender_sent_count_24h == 1
    assert result.sender_received_count == result.sender_received_count_24h == 3


def test_network_and_amount_context_exclude_current_and_future_hours():
    rows = sample_transactions().assign(amount=[100, 25, 49, 99, 800, 9_000])
    rows.loc[2, 'step'] = 1
    result = build_context(rows, np.array([3, 4]))
    transfer = result.loc[3]
    assert transfer.prior_day_same_hour_transactions == 2
    assert transfer.prior_day_same_hour_type_count == 1
    assert np.isclose(transfer.prior_day_same_hour_amount_ratio, 1)
    assert np.isclose(transfer.recipient_prior_type_amount_ratio, 1)
    modified = rows.iloc[:4].assign(isFraud=1, oldbalanceOrg=500_000, newbalanceOrig=0)
    pd.testing.assert_frame_equal(result.loc[[3]], build_context(modified, np.array([3])))
    assert result.loc[4, 'prior_hour_transactions'] == 0
