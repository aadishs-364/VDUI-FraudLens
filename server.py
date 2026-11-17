"""FastAPI backend for the local, read-only PaySim investigation dashboard."""
import io
import os
import secrets
import storage
from contextlib import asynccontextmanager
import json
import threading
import time
from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from config import (ROOT, SOURCE, CACHE, FEATURES, MODEL_KEYS, DEFAULT_MODEL, MODEL_SCHEMA,
                    HISTORY_MODEL, HISTORY_SCHEMA, TEST_COLUMNS)
from experiments import metrics, model_inputs
from explanations import MODEL_LABELS, FEATURE_LABELS, feature_context, decision_context, select_cases
from history_benchmark import ALL_FEATURES, probability_explainer
from history_features import HISTORY_FEATURES

@asynccontextmanager
async def lifespan(app):
    if os.getenv('VDUI_HOSTED') == '1':
        import anyio.to_thread
        anyio.to_thread.current_default_thread_limiter().total_tokens = 1
    storage.initialize()
    yield

app = FastAPI(title='FraudLens · VDUI', version='1.0', lifespan=lifespan)

@app.api_route('/health', methods=['GET', 'HEAD'])
async def health():
    """Cheap liveness check: no dataset loading, model inference, or DB wake-up."""
    return {'status': 'ok', 'service': 'fraudlens'}

@app.get('/ready')
def ready():
    """Artifact readiness, separate from process liveness."""
    required = [CACHE/'metadata.json', CACHE/'aggregate.parquet', CACHE/'test.parquet', CACHE/'experiments.json']
    for model in MODEL_KEYS:
        required.extend([CACHE/f'{MODEL_SCHEMA}-{model}.joblib', CACHE/f'{MODEL_SCHEMA}-{model}_scores.parquet'])
    required.extend([CACHE/'history_benchmark.json', CACHE/f'{HISTORY_SCHEMA}.joblib',
                     CACHE/f'{HISTORY_SCHEMA}.parquet'])
    if not all(p.is_file() for p in required):
        raise HTTPException(503, 'Required deployment artifacts are missing.')
    model_report()
    history_report()
    if os.getenv('DATABASE_URL'):
        try:
            with storage.connection() as conn:
                conn.execute('SELECT 1')
        except Exception:
            raise HTTPException(503, 'Database unavailable.')
    return {'status': 'ready', 'database': 'connected' if os.getenv('DATABASE_URL') else 'local'}

Model = Literal['weighted', 'upsampling', 'smote', 'history']
Kind = Literal['ALL','TRANSFER','CASH_OUT','PAYMENT','DEBIT','CASH_IN']
job_lock = threading.Lock()

@app.middleware('http')
async def local_writes(request: Request, call_next):
    if request.method in ('POST','PUT','DELETE'):
        if os.getenv('VDUI_HOSTED') == '1':
            token = os.getenv('ADMIN_TOKEN', '')
            if not token or not secrets.compare_digest(request.headers.get('authorization',''), 'Bearer '+token):
                return Response('Administrator token required',status_code=401)
        origin = request.headers.get('origin')
        if origin and urlparse(origin).netloc != request.headers.get('host'):
            return Response('Cross-origin writes are disabled',status_code=403)
    return await call_next(request)

@lru_cache(maxsize=1)
def data():
    if not (CACHE/'metadata.json').exists():
        raise HTTPException(503,'Run python prepare.py first.')
    te = pd.read_parquet(CACHE/'test.parquet', columns=TEST_COLUMNS)
    te['type'] = te['type'].astype('category')
    meta = json.loads((CACHE/'metadata.json').read_text())
    meta.pop('source', None)
    return pd.read_parquet(CACHE/'aggregate.parquet'), te, meta

@lru_cache(maxsize=1)
def model_report():
    path = CACHE/'experiments.json'
    if path.is_file():
        report = json.loads(path.read_text())
        if (report.get('model_schema') == MODEL_SCHEMA and report.get('features') == FEATURES
                and [row['key'] for row in report.get('models', [])] == list(MODEL_KEYS)):
            return report
    raise HTTPException(503, 'The balance-free model bundle is missing. Run python experiments.py.')


@lru_cache(maxsize=1)
def history_report():
    path = CACHE/'history_benchmark.json'
    if path.is_file():
        report = json.loads(path.read_text())
        if report.get('model_schema') == HISTORY_SCHEMA and report.get('features') == ALL_FEATURES:
            return report
    raise HTTPException(503, 'The account-history model bundle is missing.')


def review_threshold(model, threshold):
    if threshold is not None:
        return threshold
    if model != HISTORY_MODEL:
        return .5
    report = history_report()
    winner = next(row for row in report['candidates'] if row['key'] == report['best'])
    return winner['validation']['operating_point']['threshold']


@lru_cache(maxsize=1)
def scored(model):
    if model == HISTORY_MODEL:
        history_report()
        path = CACHE/f'{HISTORY_SCHEMA}.parquet'
    else:
        model_report()
        path = CACHE/f'{MODEL_SCHEMA}-{model}_scores.parquet'
    te = data()[1]
    if not path.exists():
        raise HTTPException(503, 'The selected model scores are missing. Rebuild the model bundle.')
    p = pd.read_parquet(path, columns=['txn_id', 'probability']).set_index('txn_id').probability
    if len(p) != len(te) or not p.index.is_unique:
        raise HTTPException(503, 'Score IDs do not match the held-out dataset.')
    out = te.copy(deep=False)
    out['fraud_probability'] = out.txn_id.map(p)
    if out.fraud_probability.isna().any():
        raise HTTPException(503,'Score IDs do not match data. Rerun experiments.')
    return out

def subset(df, kind, start, end):
    if start > end:
        raise HTTPException(422,'Start step must not exceed end step.')
    return df[df.step.between(start,end) & (df.type.eq(kind) if kind != 'ALL' else True)]

def records(df):
    return json.loads(df.to_json(orient='records'))

@app.get('/api/meta')
def meta():
    report = model_report()
    split = {key: report[key] for key in ('train_rows', 'train_max_step', 'validation_rows',
                                         'validation_min_step', 'validation_max_step')}
    models = [HISTORY_MODEL, *MODEL_KEYS]
    return {**data()[2], **split, 'models': models, 'features': report['features'],
            'default_model': HISTORY_MODEL, 'model_thresholds': {key: review_threshold(key, None) for key in models}}

@app.get('/api/overview')
def overview(kind:Kind='ALL', start:int=Query(1,ge=1,le=743), end:int=Query(743,ge=1,le=743)):
    df = subset(data()[0],kind,start,end)
    totals = {c:float(df[c].sum()) for c in ['transactions','fraud','amount','fraud_amount']}
    totals['rate'] = totals['fraud']/max(1,totals['transactions'])
    by_type = df.groupby('type')[['transactions','fraud','fraud_amount']].sum().reset_index()
    hourly = df.groupby('step')[['transactions','fraud','fraud_amount']].sum().reindex(range(start,end+1),fill_value=0).reset_index()
    hourly['moving_average'] = hourly.fraud_amount.rolling(24,min_periods=1).mean()
    by_hour = df.assign(hour=df.step%24).groupby('hour')[['transactions','fraud']].sum().reindex(range(24),fill_value=0).reset_index()
    by_hour['rate'] = by_hour.fraud/by_hour.transactions.replace(0,np.nan)
    peak = hourly.loc[hourly.fraud_amount.idxmax()]
    narrative = f"This selection contains {int(totals['fraud']):,} labelled fraud cases among {int(totals['transactions']):,} transactions ({totals['rate']:.3%}). Peak observed fraud amount is {peak.fraud_amount:,.0f} PaySim units at simulation step {int(peak.step)}. These are retrospective observations, not forecasts."
    return dict(totals=totals,types=records(by_type),timeline=records(hourly),hours=records(by_hour),narrative=narrative)

@app.get('/api/evaluation')
def evaluation(model:Model=DEFAULT_MODEL, threshold:float|None=Query(None,ge=0,le=1),kind:Kind='ALL',start:int=Query(1,ge=1,le=743),end:int=Query(743,ge=1,le=743)):
    threshold = review_threshold(model, threshold)
    df = subset(scored(model),kind,start,end)
    y,p = df.isFraud.to_numpy(),df.fraud_probability.to_numpy()
    result = metrics(y,p,threshold)
    result.update(rows=len(df),fraud=int(y.sum()),amount_caught=float(df.loc[(p>=threshold)&(y==1),'amount'].sum()))
    calibration=[]
    boundaries = np.linspace(0, 1, 11)
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if mask.sum():
            observed=float(y[mask].mean()); n=int(mask.sum()); z=1.96
            center=(observed+z*z/(2*n))/(1+z*z/n)
            half=z*np.sqrt(observed*(1-observed)/n+z*z/(4*n*n))/(1+z*z/n)
            calibration.append(dict(predicted=float(p[mask].mean()),observed=observed,n=n,low=max(0,center-half),high=min(1,center+half)))
    result['calibration']=calibration
    result['curve']=[metrics(y,p,float(t)) for t in np.linspace(0,1,21)]
    result['subgroups']=[dict(type=k,rows=len(g),**metrics(g.isFraud,g.fraud_probability,threshold)) for k,g in df.groupby('type',observed=True)]
    result['days']=[dict(day=int(k),rows=len(g),**metrics(g.isFraud,g.fraud_probability,threshold)) for k,g in df.groupby('day')]
    result['scope']='Complete held-out TRANSFER/CASH_OUT period; selected filters apply. Threshold changes here are exploratory, not test-set tuning.'
    return result

@app.get('/api/transactions')
def transactions(model:Model=DEFAULT_MODEL,threshold:float|None=Query(None,ge=0,le=1),kind:Kind='ALL',start:int=Query(1,ge=1,le=743),end:int=Query(743,ge=1,le=743),status:Literal['all','flagged','missed','false_alarm']='flagged',page:int=Query(0,ge=0),query:str=Query('',max_length=20)):
    threshold = review_threshold(model, threshold)
    df=subset(scored(model),kind,start,end)
    flag=df.fraud_probability>=threshold
    if status=='flagged': df=df[flag]
    if status=='missed': df=df[~flag & df.isFraud.eq(1)]
    if status=='false_alarm': df=df[flag & df.isFraud.eq(0)]
    if query: df=df[df.txn_id.astype(str).str.contains(query,regex=False)]
    count=len(df)
    df=df.sort_values(['fraud_probability','amount'],ascending=False).iloc[page*20:(page+1)*20]
    return dict(total=count,page=page,rows=records(df[['txn_id','step','type','amount','isFraud','fraud_probability']]))

@app.get('/api/explanation-cases')
def explanation_cases(model:Model=DEFAULT_MODEL,threshold:float|None=Query(None,ge=0,le=1),kind:Kind='ALL',start:int=Query(1,ge=1,le=743),end:int=Query(743,ge=1,le=743)):
    threshold = review_threshold(model, threshold)
    columns = ['txn_id','step','type','amount','isFraud','fraud_probability']
    df = subset(scored(model)[columns],kind,start,end)
    return dict(model=model,model_label=MODEL_LABELS[model],threshold=threshold,rows=len(df),
                cases=select_cases(df,threshold),
                scope='Real held-out TRANSFER/CASH_OUT transactions, steps 324–743, intersected with your filters. Examples are deliberately selected using known labels to illustrate behaviour, not to estimate prevalence.')

@lru_cache(maxsize=1)
def history_bundle():
    history_report()
    path = CACHE/f'{HISTORY_SCHEMA}.joblib'
    if not path.is_file():
        raise HTTPException(503, 'The selected model file is missing. Rebuild the model bundle.')
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        raise HTTPException(503, 'Could not load the account-history model bundle.') from exc
    if (list(getattr(bundle['model'], 'feature_names_in_', [])) != ALL_FEATURES
            or list(bundle['background'].columns) != ALL_FEATURES):
        raise HTTPException(503, 'Model inputs differ from the safe account-history feature contract.')
    return bundle


@lru_cache(maxsize=4)
def get_model(model):
    if model == HISTORY_MODEL:
        return history_bundle()['model']
    model_report()
    path = CACHE/f'{MODEL_SCHEMA}-{model}.joblib'
    if not path.is_file():
        raise HTTPException(503, 'The selected model file is missing. Rebuild the model bundle.')
    try:
        estimator = joblib.load(path)
    except Exception as e:
        raise HTTPException(503, f'Model runtime incompatible. Rebuild the model bundle. {type(e).__name__}') from e
    if list(getattr(estimator, 'feature_names_in_', [])) != FEATURES:
        raise HTTPException(503, 'Model inputs differ from the balance-free feature contract.')
    return estimator

@lru_cache(maxsize=4)
def get_explainer(model):
    if model == HISTORY_MODEL:
        bundle = history_bundle()
        return probability_explainer(bundle['model'], bundle['background'])
    import shap
    return shap.TreeExplainer(get_model(model))

@lru_cache(maxsize=96)
def local_explanation(txn_id, model):
    row=scored(model).loc[lambda d:d.txn_id.eq(txn_id)]
    if row.empty: raise HTTPException(404,'Transaction not in held-out period.')
    estimator = get_model(model)
    x = model_inputs(row)
    if model == HISTORY_MODEL:
        cached_history = pd.read_parquet(CACHE/f'{HISTORY_SCHEMA}.parquet',
                                         columns=list(HISTORY_FEATURES), filters=[('txn_id', '=', txn_id)])
        if len(cached_history) != 1:
            raise HTTPException(503, 'Expected one saved history row for this transaction.')
        x = pd.concat([x.reset_index(drop=True), cached_history.reset_index(drop=True)], axis=1)[ALL_FEATURES]
    started=time.perf_counter()
    ex=get_explainer(model)(x)
    if ex.values.ndim==3: ex=ex[:,:,1]
    p=float(estimator.predict_proba(x)[0,1]); base=float(np.asarray(ex.base_values).ravel()[0]); values=ex.values[0]
    if not np.isclose(base+values.sum(),p,atol=1e-5): raise HTTPException(500,'SHAP additivity check failed.')
    if not np.isclose(p, float(row.fraud_probability.iloc[0]), atol=1e-12, rtol=0): raise HTTPException(409,'Saved model differs from scores. Rebuild model outputs.')
    contributions=sorted([dict(feature=f,value=float(x[f].iloc[0]),impact=float(v),
                               **feature_context(f,float(x[f].iloc[0])))
                          for f,v in zip(x.columns,values)],key=lambda r:abs(r['impact']),reverse=True)
    note = ('This model also uses outgoing and incoming activity from earlier hours.'
            if model == HISTORY_MODEL else 'This model uses type, amount and simulated hour of day.')
    return dict(txn_id=txn_id,model=model,model_label=MODEL_LABELS[model],base=base,probability=p,
                recorded_score=float(row.fraud_probability.iloc[0]),contributions=contributions,
                positive_total=float(values[values>0].sum()),negative_total=float(values[values<0].sum()),
                milliseconds=round((time.perf_counter()-started)*1000,1),actual=int(row.isFraud.iloc[0]),
                amount=float(row.amount.iloc[0]),type=str(row.type.iloc[0]),step=int(row.step.iloc[0]),
                additivity_verified=True,
                note=note + ' SHAP describes the model’s score on this simulation.')

@app.get('/api/explain/{txn_id}')
def explain(txn_id:int,model:Model=DEFAULT_MODEL,threshold:float|None=Query(None,ge=0,le=1)):
    threshold = review_threshold(model, threshold)
    result=local_explanation(txn_id,model)
    return {**result,'assessment':decision_context(result['recorded_score'],threshold,result['actual'])}

@app.get('/api/global')
def global_importance(model:Model=DEFAULT_MODEL):
    if model == HISTORY_MODEL:
        report = result = history_report()
    else:
        report = model_report()
        result = next(row for row in report['models'] if row['key'] == model)
    rows = sorted(result['global_shap'], key=lambda row: row['mean_abs_shap'], reverse=True)
    return dict(model=model, rows=[{**row, 'label': FEATURE_LABELS[row['feature']]} for row in rows],
                sample_rows=report['shap_sample_rows'],
                scope='Mean absolute SHAP over a fixed random sample of the complete held-out period.')

@app.get('/api/experiments')
def experiments():
    return dict(can_train=False, report=model_report())

@app.get('/api/history-benchmark')
def history_benchmark():
    return history_report()


@app.get('/api/export')
def export(model:Model=DEFAULT_MODEL,threshold:float|None=Query(None,ge=0,le=1),kind:Kind='ALL',start:int=Query(1,ge=1,le=743),end:int=Query(743,ge=1,le=743)):
    threshold = review_threshold(model, threshold)
    df=subset(scored(model),kind,start,end)[['txn_id','step','type','amount','isFraud','fraud_probability']].copy()
    df['predicted_fraud']=(df.fraud_probability>=threshold).astype(int)
    def chunks():
        for start in range(0,len(df),10000):
            yield df.iloc[start:start+10000].to_csv(index=False,header=start==0)
    return StreamingResponse(chunks(),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="{model}_full_test.csv"'})

@app.get('/api/powerbi')
def powerbi():
    return storage.read('powerbi', {'embed_url':''})

class Embed(BaseModel):
    embed_url:str=Field(max_length=2048)

@app.post('/api/powerbi')
def set_powerbi(body:Embed):
    if body.embed_url:
        u=urlparse(body.embed_url)
        if u.scheme!='https' or u.hostname!='app.powerbi.com' or u.path!='/reportEmbed' or u.username or u.password:
            raise HTTPException(422,'Use the secure https://app.powerbi.com/reportEmbed URL from Power BI > Embed report > Website or portal.')
    storage.write('powerbi', body.model_dump())
    return body.model_dump()

@app.get('/api/artifact/{name}')
def artifact(name:Literal['pbix','pdf','paper','slides','powerbi_csv']):
    paths={'pbix':'powerbi/FINAL_Dashboard.pbix','pdf':'FINAL_Dashboard_Completed.pdf','paper':'paper/main.tex','slides':'VDUI_Fraud_Final_Deck.pptx','powerbi_csv':'outputs/fraud_scored_for_powerbi.csv'}
    path=SOURCE/paths[name]
    if not path.exists(): raise HTTPException(404,'Artifact missing from original project.')
    return FileResponse(path,filename=None if name=='pdf' else path.name,media_type='application/pdf' if name=='pdf' else None)

@app.get('/api/reviews')
def reviews():
    return storage.read('reviews', {})

class Review(BaseModel):
    key:Literal['domain','task','visual','algorithm']
    note:str=Field(min_length=5,max_length=2000)

@app.post('/api/reviews')
def review(body:Review):
    with job_lock:
        notes=reviews(); notes[body.key]={'note':body.note,'saved_at':time.time()}
        storage.write('reviews', notes)
    return notes

app.mount('/figures',StaticFiles(directory=SOURCE/'outputs/figures'),name='figures')
app.mount('/',StaticFiles(directory=ROOT/'frontend',html=True),name='frontend')
