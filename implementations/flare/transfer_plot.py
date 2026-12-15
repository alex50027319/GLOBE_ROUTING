"""Draw the one-factor response curves and a separate costs/benefits chart."""
from .figures import plt,save,pd,OUT,green,blue,orange,purple
import json
from pathlib import Path
import numpy as np
def main():
    cols={'mc':green,'fr':blue,'evo':orange,'evor':purple}
    names={'mc':'AsymHop','fr':'Fast-R','evo':'Evo-A','evor':'Evo-A-R','geo':'Geo','geor':'Geo-R',
           'fast':'Fast','aodv':'AODV','olsr':'OLSR','rule':'Rule'}
    df=pd.read_csv(OUT/'sweep.csv').set_index(['profile','policy'])
    items=[('range','Range (m)',[250,300,350,400,450]),('side','Cube side (m)',[400,600,800,1000,1200]),
           ('nodes','Aircraft',[20,30,40,50,60]),('speed','Speed limit (m/s)',[5,10,20,40,60])]
    for key,lab in [('pdr','Packet delivery (%)'),('ddr8','Delivery by 8 ms (%)')]:
        fig,axs=plt.subplots(2,2,figsize=(7.25,4.65),sharey=True)
        lower=max(0,5*np.floor((df[key].min()-1)/5))
        for i,(a,(col,title,x)) in enumerate(zip(axs.flat,items)):
            for policy,marker in zip(cols,'os^D'):
                y=[df.loc[('xu' if j==2 else col+str(v),policy),key] for j,v in enumerate(x)]
                a.plot(x,y,marker=marker,color=cols[policy],label=names[policy],linewidth=1.5,
                    markersize=4,markerfacecolor='white' if policy!='mc' else green,zorder=9 if policy=='mc' else 4)
            a.set_xlabel(title);a.set_xticks(x)
            if i%2==0:a.set_ylabel(lab)
            a.set_ylim(lower,101.2);a.grid(axis='y',alpha=.9)
            a.tick_params(length=0)
        fig.legend(*axs[0,0].get_legend_handles_labels(),ncols=4,loc='upper center')
        fig.tight_layout(rect=(0,0,1,.95))
        save(fig,'sweep_'+key)
    dd=pd.read_csv(OUT/'transfer.csv').set_index(['profile','policy'])
    p=pd.read_csv(OUT/'fixed.csv').set_index('policy')
    mean=pd.read_csv(OUT/'sweep_mean.csv').set_index(['metric','policy'])
    data={}
    for k in ['pdr','ddr8','tx_ms','event_uj','delay_ms']:
        data[k]=[]
        for name in ['all','xu','xue','fixed']:
            values=[]
            for code in ['mc','evor','evo','geor','geo','fr','fast','rule','olsr','aodv']:
                if name=='all':
                    if code not in cols and code not in ['geor','geo','fast','rule']: continue
                    a=mean.loc[(k,code),'mean']
                elif name=='fixed':
                    if k=='event_uj':continue
                    a=p.loc['learn' if code=='mc' else code,'tx_ms_per_packet' if k=='tx_ms' else k]
                else:
                    a=dd.loc[(name,code),'mean_ms' if k=='delay_ms' else k]
                if not pd.isna(a):values.append([names[code],float(a)])
            data[k].append(values)
    html=Path(__file__).with_name('transfer.html').read_text(encoding='utf8').replace('PROFILE_DATA',json.dumps(data))
    (OUT/'transfer.html').write_bytes(html.encode())
if __name__=='__main__':main()
