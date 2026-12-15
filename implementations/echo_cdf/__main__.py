"""Replay one packet with the selected policy and compare to the archived row."""
import argparse
import csv
import gzip
import json
from .policy import CDF, RadioWorld, D, SEEDS, load_model, evaluate
from .train import OUT, rows
from .experiment import digest

def replay(split, index, deadline, seed):
    if split not in ('test', 'shift') or deadline not in D or seed not in SEEDS:
        raise ValueError('Use a published split, deadline and seed.')
    inputs = list(rows(split))
    if not 0 <= index < len(inputs):
        raise ValueError(f'Index must be in [0, {len(inputs) - 1}].')
    row = inputs[index]
    spec = json.loads((OUT / 'selection.json').read_text())
    byte = spec['byte']
    path = OUT / 'models' / f'cdf_{byte}_{seed}.npz'
    if digest(path) != spec['sha'][path.name]:
        raise ValueError('Model digest differs from the frozen selection.')
    router = CDF(byte, load_model(path), deadline, spec['weights'][str(byte)])
    r = evaluate(RadioWorld(row), router)
    with gzip.open(OUT / f'{split}.csv.gz', 'rt', encoding='utf8') as file:
        old = next(o for o in csv.DictReader(file) if o['key128'] == row['key128']
                   and int(o['hello']) == row['hello'] and o['policy'] == f'cdf{byte}'
                   and int(o['deadline']) == deadline and int(o['train_seed']) == seed)
    fields = ('route', 'elapsed_ms', 'delivered', 'attempts', 'tx_total_bytes',
              'control_bytes', 'backtracks', 'terminal_reason', 'hops')
    result = {key: r[key] for key in fields}
    if any(str(result[k]) != old[k] for k in fields):
        raise AssertionError('Replay differs from archived results.')
    return dict(**row, **result, deadline=deadline, seed=seed, changes=router.changes,
                on_time=bool(r['delivered'] and r['elapsed_ms'] <= deadline), verified=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', choices=['test', 'shift'], default='test')
    p.add_argument('--index', type=int, default=0)
    p.add_argument('--deadline', type=int, choices=D, default=25)
    p.add_argument('--seed', type=int, choices=SEEDS, default=42)
    print(json.dumps(replay(**vars(p.parse_args())), indent=2))
