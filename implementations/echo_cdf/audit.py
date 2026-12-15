"""Historical agreement, ranking time and out-of-sample calibration diagnostics."""
import json
from time import perf_counter_ns
import numpy as np
import pandas as pd
from .train import OUT,OLD,rows
from .experiment import init,single,digest
from .policy import load_model,RadioWorld,CDF,Rule,SEEDS,D,predict,features,evaluate
from implementations.onward_compare.shared import testing
from implementations.onward_compare import stop

def historical():
    init(OUT,'replay')
    df=pd.DataFrame([r for i,w in enumerate(testing(100)) if i%100<4 for r in single((i,w))])
    cols=['key128','hello','policy','train_seed','deadline']
    old=pd.concat([pd.read_csv(f,dtype={'key128':str}) for f in [OLD/'rules.csv.gz',*sorted(OLD.glob('external_*.csv.gz'))]])
    assert all(digest(OLD/k)==v for k,v in json.loads((OLD/'runtime.json').read_text())['output_sha256'].items())
    f=df.merge(old,on=cols,suffixes=('_new','_old'),validate='one_to_one')
    assert len(f)==len(df)==3328
    fields=['delivered','route','elapsed_ms','attempts','tx_total_bytes','control_bytes','backtracks','hops','terminal_reason']
    changed=pd.DataFrame({k:f[k+'_new']!=f[k+'_old'] for k in fields})
    f.loc[changed.any(axis=1)].to_csv(OUT/'replay_diff.csv',index=False)
    assert not changed.delivered.any()
    a,b=[old[old.policy==p].set_index(['key128','hello','deadline']).sort_index() for p in ('stop','both')]
    assert len(a)==12800 and a.index.equals(b.index)
    s,r=[z.delivered.eq(1)&(z.elapsed_ms<=z.index.get_level_values('deadline')) for z in (a,b)]
    stats={'replayed':len(f),'mismatches':changed.sum().to_dict(),'historical_pairs':len(a),
           'route_changes':int((a.route!=b.route).sum()),'intervention_changes':int((a.intervened!=b.intervened).sum()),
           'stop_wins':int((s&~r).sum()),'risk_wins':int((~s&r).sum()),'joint':int((s&r).sum())}
    (OUT/'agreement.json').write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)

class Capture(Rule):
    def __init__(self):
        super().__init__(True)
        self.initial=None
    def __call__(self,actions,state):
        a=super().__call__(actions,state)
        if len(actions)>1 and self.initial is None:
            self.initial=(self.view,self.seen,actions,state,actions.index(a))
        return a

def bench(models):
    inputs=[]
    for row in rows('dev'):
        p=Capture()
        evaluate(RadioWorld(row),p)
        if p.initial:inputs.append(p.initial)
    records=[]
    for i,(v,seen,actions,state,_) in enumerate(inputs[:80]+inputs):
        policies={'stop':stop.Stop('stop',3,{}),'rule1':Rule(1),'cdf1':CDF(1,models[0],100,.35)}
        names=list(policies)
        for name in names[i%3:]+names[:i%3]:
            pi=policies[name]
            t=perf_counter_ns()
            if name!='stop':pi.observe(v,seen)
            pi(actions,state)
            if i>=80:records.append((name,len(actions),(perf_counter_ns()-t)/1000))
    df=pd.DataFrame(records,columns=['policy','candidates','us'])
    df.to_csv(OUT/'timing.csv',index=False)
    print(df.groupby('policy').us.quantile([.5,.95]),flush=True)

def calibration(models):
    records=[]
    # First nontrivial choice of the rule policy. The measured continuation
    # matches the policy used in the targets. No target from the chosen CDF path.
    for split in ['test','shift']:
        for row in rows(split):
            p=Capture()
            out=evaluate(RadioWorld(row),p)
            if not p.initial:continue
            v,seen,actions,state,j=p.initial
            x=features(v,seen,actions,state,True)[0][j:j+1]
            cdf=np.stack([predict(m,x)[0].cumsum() for m in models])
            for d in D:
                k=(d-state[1])//5
                if k<=0:continue
                y=int(out['delivered'] and out['elapsed_ms']<=d)
                for seed,prob in zip(SEEDS,cdf[:,k-1]):
                    records.append((split,row['key128'],row['hello'],d,seed,float(prob),y))
    df=pd.DataFrame(records,columns=['split','key128','hello','deadline','seed','p','y'])
    df.to_csv(OUT/'forecasts.csv.gz',index=False,compression={'method':'gzip','mtime':1})
    df['sq']=(df.p-df.y)**2
    df['bin']=np.clip((df.p*10).astype(int),0,9)
    t=df.groupby(['split','bin']).agg(count=('p','size'),prob=('p','mean'),actual=('y','mean'),brier=('sq','mean'))
    t.to_csv(OUT/'calibration.csv')
    print(df.groupby('split')[['p','y','sq']].mean())

def main():
    historical()
    models=[load_model(OUT/f'models/cdf_1_{s}.npz') for s in SEEDS]
    bench(models)
    calibration(models)
if __name__=='__main__':main()
