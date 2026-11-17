"""Local paths; original project is read-only input."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('VDUI_SOURCE', str(Path.home() / 'Downloads' / 'VDUI_Fraud_Project')))
CACHE = Path(os.environ.get('VDUI_CACHE', str(ROOT / 'cache')))
CACHE.mkdir(exist_ok=True)
FEATURES = ['is_transfer', 'amount', 'hour']
TEST_COLUMNS = ['txn_id', 'step', 'type', 'amount', 'isFraud', 'day']
MODEL_KEYS = ('weighted', 'upsampling', 'smote')
DEFAULT_MODEL = MODEL_KEYS[0]
MODEL_SCHEMA = 'paysim-no-balances-v1'
HISTORY_MODEL = 'history'
HISTORY_SCHEMA = 'paysim-history-v1'
