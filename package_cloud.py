"""Package only the synthetic dataset artifacts needed by the hosted showcase."""
import json
import shutil
import pandas as pd
from config import ROOT, SOURCE, CACHE

dest=ROOT/'cloud'
for p in CACHE.iterdir():
    if p.suffix in {'.parquet','.joblib'} or p.name in {'metadata.json','experiments.json'}:
        target=dest/'cache'/p.name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,target)
meta=dest/'cache/metadata.json'
dtest=pd.read_parquet(dest/'cache/test.parquet')
dtest=dtest.drop(columns=['isFlaggedFraud','dest_is_merchant','is_test','anomaly_score'])
dtest['type']=dtest['type'].astype('category')
for col in dtest.select_dtypes(include='integer').columns:
    dtest[col]=pd.to_numeric(dtest[col],downcast='integer')
dtest.to_parquet(dest/'cache/test.parquet',index=False)
d=json.loads(meta.read_text()); d.pop('source',None); meta.write_text(json.dumps(d,indent=2))
for rel in ['outputs/c_model.joblib','outputs/d_feature_importance.csv','powerbi/FINAL_Dashboard.pbix','FINAL_Dashboard_Completed.pdf','VDUI_Fraud_Final_Deck.pptx','paper/main.tex','outputs/fraud_scored_for_powerbi.csv']:
    target=dest/'source'/rel
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(SOURCE/rel,target)
shutil.copytree(SOURCE/'outputs/figures',dest/'source/outputs/figures',dirs_exist_ok=True)
print('Cloud artifacts ready. No training inputs or credentials included.')
