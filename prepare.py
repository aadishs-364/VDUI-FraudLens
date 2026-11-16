"""Build exact aggregate and held-out caches from existing project outputs."""
import json
from datetime import datetime, timezone
import pandas as pd
from config import SOURCE, CACHE

def prepare():
    all_path = SOURCE / 'data/processed/paysim_all.parquet'
    df = pd.read_parquet(all_path, columns=['step','type','amount','isFraud'])
    df['fraud_amount'] = df.amount.where(df.isFraud.eq(1), 0)
    agg = df.groupby(['step','type']).agg(transactions=('isFraud','size'), fraud=('isFraud','sum'), amount=('amount','sum'), fraud_amount=('fraud_amount','sum')).reset_index()
    agg.to_parquet(CACHE / 'aggregate.parquet', index=False)
    meta = {'source':str(SOURCE), 'transactions':len(df), 'fraud':int(df.isFraud.sum()), 'min_step':int(df.step.min()), 'max_step':int(df.step.max()), 'generated_at':datetime.now(timezone.utc).isoformat(), 'dataset':'PaySim (synthetic mobile-money transactions)', 'amount_unit':'PaySim units (currency unspecified)', 'source_mtime':all_path.stat().st_mtime}
    del df
    m = pd.read_parquet(SOURCE / 'data/processed/model_base.parquet')
    tr, te = m[m.is_test.eq(0)], m[m.is_test.eq(1)].copy()
    scores = pd.read_parquet(SOURCE / 'outputs/c_scores.parquet')
    te = te.merge(scores[['txn_id','fraud_probability']], on='txn_id', validate='one_to_one')
    assert len(te) == int(m.is_test.sum()), 'Score coverage mismatch'
    flags = pd.read_parquet(SOURCE / 'outputs/d_anomaly.parquet')
    te = te.merge(flags, on='txn_id', validate='one_to_one')
    assert len(te) == int(m.is_test.sum()), 'Anomaly coverage mismatch'
    te.to_parquet(CACHE / 'test.parquet', index=False)
    meta.update(train_rows=len(tr), test_rows=len(te), test_fraud=int(te.isFraud.sum()), train_max_step=int(tr.step.max()), test_min_step=int(te.step.min()))
    (CACHE / 'metadata.json').write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

if __name__ == '__main__':
    prepare()
