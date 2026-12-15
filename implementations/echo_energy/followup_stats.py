"""Exploratory paired intervals, not pooled into the preselected primary effects."""
import numpy as np
import pandas as pd
from .core import OUT, D, SEEDS
from .analyze import STRATA
from .recover import followup
from .figures import plt,save,F,TEAL,BLUE,INK,RED

def main():
    x=pd.read_csv(OUT/'followup.csv.gz',usecols=lambda c:c!='route')
    assert len(x)==768000
    assert not x.duplicated(['key128','hello','mode','block','seed','deadline']).any()
    assert (x.attempts<=3*16).all() and (x.redirects<=x.retries).all()
    assert set(x.seed)==set(SEEDS) and set(x.deadline)==set(D)
    assert set(x['mode'])=={'v1','mutual','tuned','redirect'} and set(x.block)=={0,10,25}
    assert set(zip(x.key128,x.hello))=={(r['key128'],r['hello']) for r in followup()}
    x['ddr']=100*x.delivered*(x.elapsed_ms<=x.deadline)
    x['pdr']=100*x.delivered
    x['energy_mj']=x.air_mj+x.control_mj
    x['switched_pct']=100*(x.redirects>0)
    x['success_ms']=x.elapsed_ms.where(x.delivered==1)
    g=x.groupby(['split','block','mode'])
    tab=g[['ddr','pdr','energy_mj','attempts','retries','switched_pct','success_ms']].mean()
    tab['mj_on']=100*tab.energy_mj/tab.ddr
    tab['keys']=g.key128.nunique()
    tab.to_csv(OUT/'followup_summary.csv',float_format='%.8f',lineterminator='\n')
    print(tab[['ddr','pdr','mj_on','switched_pct']].round(3).to_string())
    records=[]
    rng=np.random.default_rng(208)
    for (split,block),group in x.groupby(['split','block']):
        a=group.groupby(STRATA+['key128','mode'])[['ddr','energy_mj']].mean().unstack()
        assert len(a)==800 and a.notna().all().all()
        y=a.to_numpy()
        sim=np.zeros((10000,y.shape[1]))
        for key,ix in a.groupby(level=STRATA).indices.items():
            sim+=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),size=len(sim))@y[ix]
        b=pd.DataFrame(np.vstack([y.mean(0),sim/len(a)]),columns=a.columns)
        for base in ['v1','tuned','mutual']:
            def cost(m):return 100*b['energy_mj',m]/b['ddr',m]
            for metric,v in [('ddr_pp',b['ddr','redirect']-b['ddr',base]),('mj_on',cost('redirect')-cost(base))]:
                lo,hi=np.quantile(v.iloc[1:],[.025,.975])
                records.append(dict(split=split,block=block,base=base,metric=metric,
                                 delta=v.iloc[0],lo=lo,hi=hi))
    pd.DataFrame(records).to_csv(OUT/'followup_intervals.csv',index=False,float_format='%.8f',lineterminator='\n')
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.2))
    fig.subplots_adjust(left=.064,right=.98,bottom=.24,top=.82,wspace=.16)
    for ax,s,t in zip(axes,['regular','stress'],['Reference','Stress']):
        z=tab.loc[s].ddr.unstack()
        for m,c,k,txt in [('v1',BLUE,'D','v1'),('mutual','#2987a2','^','Mutual only'),
                          ('tuned',RED,'o','Tuned'),('redirect',TEAL,'s','Retry redirect')]:
            ax.plot(z.index,z[m],lw=2.4,ms=7,marker=k,color=c,label=txt,linestyle='--' if m=='tuned' else '-')
        ax.set_title(t+'  /  on-time delivery (%)')
        ax.grid()
        ax.set_ylim(20,90)
        ax.set_xticks([0,10,25],['0% blocked','10% blocked','25% blocked'])
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
    F.mkdir(exist_ok=True)
    save(fig,'followup')
if __name__=='__main__':main()
