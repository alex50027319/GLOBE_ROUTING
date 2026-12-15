"""Generate a standalone, filterable Korean HTML report. No network requests."""
from pathlib import Path
import json
import sys
import pandas as pd
from .shared import NAMES

def build(out):
    rows=pd.read_csv(out/'by_condition.csv')
    data=rows[['policy','population','generator','hello','speed_mps','post_tx_pct',
               'deadline','ddr','pdr','no_exit','mean_tx_B','attempts']].to_json(orient='records')
    html=Path(__file__).with_name('dashboard.html').read_text(encoding='utf8')
    device='Google Colab A100 + CPU' if (out/'runtime.json').exists() else '로컬 CPU'
    html=html.replace('/*ROWS*/',data).replace('/*LABELS*/',json.dumps(NAMES,ensure_ascii=False)).replace('%%DEVICE%%',device)
    (out/'comparison.html').write_text(html,encoding='utf8')
if __name__=='__main__':
    build(Path(sys.argv[1]))
