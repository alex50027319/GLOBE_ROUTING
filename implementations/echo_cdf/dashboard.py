"""Self-contained, offline explorer for a balanced factorial experiment."""
from pathlib import Path
import json
from .figures import NAMES,OUT,read

def main():
    doc=Path(__file__).with_suffix('.html').read_text(encoding='utf8')
    fields=['split','policy','population','generator','speed_mps','post_tx_pct','hello','deadline',
            'ddr','pdr','delay_ms','success_hops','control_bytes','tx_total_bytes','n_keys']
    cells=read('cells')[fields]
    assert len(cells)==2*13*16*2*4 and cells.groupby('split').n_keys.nunique().eq(1).all()
    doc=doc.replace('/*NAMES*/',json.dumps(NAMES)).replace('/*CELLS*/',cells.to_json(orient='records'))
    (OUT/'explorer.html').write_text(doc,encoding='utf8')
if __name__=='__main__':main()
