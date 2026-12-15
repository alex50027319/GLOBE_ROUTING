"""Reconstruct the normal SwitchGLOBE branch from archived teacher examples.
This is an adaptation, not the unavailable original Phase 12 checkpoint.
"""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as fn
from implementations.lite_globe.models.student_policy import GeographicResidualStudentPolicy
from .prepare import OUT, SEEDS, sha

DATA=Path("deliverables/predictive_prior_causal_ablation_20260907/extracted")
KEYS=("self_features","neighbor_features","edge_features","packet_features","action_mask",
      "candidate_forwardability","teacher_probabilities","selected_actions","oracle_actions")
PARAMS=('geographic_strength','forwardability_binary_strength','forwardability_count_strength',
        'margin_strength','lifetime_strength','queue_headroom_strength','onward_lifetime_strength',
        'break_penalty','predictive_weight')
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def train(seed):
    folder=DATA/f'seed_{seed}'
    df=folder/'common_labeled_dataset.npz'
    pf=folder/'learned_parameters_and_test_agreement.csv'
    with pf.open(encoding='utf8') as stream:
        r=next(row for row in csv.DictReader(stream) if row['method']=='Existing Phase11 Predictive Prior')
        assert float(r['residual_weight'])==0
        predictive=np.array([r[k] for k in PARAMS],dtype='<f4')
    with np.load(df) as z:
        x={k:torch.as_tensor(z[k]) for k in KEYS}
        hold=torch.tensor((z['episode_seeds']%8)==0)
    torch.manual_seed(seed)
    net=GeographicResidualStudentPolicy(32,64)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.0001)
    def loss(ix):
        b={k:v[ix] for k,v in x.items()}
        z=net(b).masked_logits
        y=fn.log_softmax(z,-1)
        kd=-(b['teacher_probabilities']*y.masked_fill(~b['action_mask'].bool(),0)).sum(-1).mean()
        return kd+.75*fn.cross_entropy(z,b['oracle_actions'])+.05*fn.cross_entropy(z,b['selected_actions'])
    idx=(~hold).nonzero().flatten()
    valid=hold.nonzero().flatten()
    record=[]
    best=float('inf')
    for epoch in range(1,13):
        for i in idx[torch.randperm(len(idx))].split(256):
            opt.zero_grad()
            l=loss(i)
            assert torch.isfinite(l)
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        with torch.no_grad():
            test=float(loss(valid))
            record.append(test)
            if test<best:
                best=test
                chosen=epoch
                params=[fn.softplus(net.log_prior_strength),fn.softplus(net.log_forwardability_strength)]
                for layer in (net.neighbor_encoder[0],net.neighbor_encoder[2],net.candidate_scorer[0],
                              net.candidate_scorer[2],net.drop_scorer[0],net.drop_scorer[2]):
                    params.extend([layer.weight.T,layer.bias])
                blob=predictive.tobytes()+b''.join(v.numpy().astype('<f4').tobytes() for v in params)
    result=dict(seed=seed,fit=len(idx),holdout=len(valid),chosen=chosen,validation=record,
                npz_sha256=sha(df),prior_sha256=sha(pf))
    print(seed,chosen,best,len(blob),flush=True)
    return blob,result

if __name__=='__main__':
    models=OUT/'models'
    models.mkdir(exist_ok=True,parents=True)
    parts,rows=zip(*(train(seed) for seed in SEEDS))
    (models/'switch.dat').write_bytes(b''.join(parts))
    (models/'switch.json').write_bytes((json.dumps(rows,indent=2)+'\n').encode())
