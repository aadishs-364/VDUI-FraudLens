"""Package regenerated model and display artifacts for the hosted showcase."""
import json
import shutil

from config import CACHE, HISTORY_SCHEMA, MODEL_KEYS, MODEL_SCHEMA, ROOT, SOURCE


def copy(source, target):
    if source.resolve() != target.resolve():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


if __name__ == '__main__':
    destination = ROOT / 'cloud'
    bundle = ['aggregate.parquet', 'test.parquet', 'metadata.json', 'experiments.json',
              'history_benchmark.json', f'{HISTORY_SCHEMA}.joblib', f'{HISTORY_SCHEMA}.parquet']
    for model in MODEL_KEYS:
        bundle.extend([f'{MODEL_SCHEMA}-{model}.joblib', f'{MODEL_SCHEMA}-{model}_scores.parquet'])
    for name in bundle:
        copy(CACHE / name, destination / 'cache' / name)

    metadata = destination / 'cache/metadata.json'
    report = json.loads(metadata.read_text())
    report.pop('source', None)
    metadata.write_text(json.dumps(report, indent=2) + '\n')

    archive = ['powerbi/FINAL_Dashboard.pbix', 'FINAL_Dashboard_Completed.pdf',
               'VDUI_Fraud_Final_Deck.pptx', 'paper/main.tex', 'outputs/fraud_scored_for_powerbi.csv']
    for name in archive:
        copy(SOURCE / name, destination / 'source' / name)
    figures = SOURCE / 'outputs/figures'
    packaged_figures = destination / 'source/outputs/figures'
    if figures.resolve() != packaged_figures.resolve():
        shutil.copytree(figures, packaged_figures, dirs_exist_ok=True)
    print('Cloud artifacts ready.')
