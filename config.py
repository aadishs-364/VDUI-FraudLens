"""Local paths; original project is read-only input."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('VDUI_SOURCE', str(Path.home() / 'Downloads' / 'VDUI_Fraud_Project')))
CACHE = Path(os.environ.get('VDUI_CACHE', str(ROOT / 'cache')))
CACHE.mkdir(exist_ok=True)
FEATURES = ['is_transfer', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'errorBalanceOrig', 'errorBalanceDest', 'hour']
PRIMITIVES = ['is_transfer', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest', 'hour']
