"""Regenerate the publication figures as editable text SVG and high resolution PNG."""
from .core import OUT
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt

INK='#142f45'
TEAL='#007369'
BLUE='#3758ac'
RED='#b04a32'
MUTE='#536c7d'
GOLD='#af611c'
PALE='#c8d9e0'
F=OUT/'figures'
LABEL={'original_v1':'Echo-CDF v1','expanded_tuned':'Tuned 1 B','original_tuned':'Tuned / old pool',
       'expanded_rule':'Echo rule','expanded_v1':'v1 / same pool','mutual_tuned':'Tuned / mutual',
       'expanded_stop':'Stop only','expanded_local':'Local','expanded_evo':'Evo-QGeo*',
       'expanded_gat':'GAT-GRU*','expanded_rdqn':'RDQN-HERP*','expanded_greedy':'Greedy',
       'expanded_fixed':'Fixed 1 B'}
C={'original_v1':BLUE,'expanded_tuned':TEAL,'expanded_rule':GOLD,'expanded_v1':'#8e66a6','mutual_tuned':'#297e9c'}
BUDGET=['expanded_tuned','expanded_v1','expanded_rule','expanded_stop','expanded_fixed','expanded_rdqn',
        'expanded_gat','expanded_greedy','expanded_local','expanded_evo']
SPLITS=['regular','stress']
TITLES=['Reference','Stress']
mpl.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'echov2','font.family':'DejaVu Sans',
 'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
 'axes.spines.bottom':False,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlepad':16,
 'axes.titlesize':13,'text.color':INK,'axes.labelcolor':MUTE,'ytick.color':INK,'xtick.color':MUTE,
 'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,'grid.linewidth':.65,'grid.color':'#d9e4e9'})

def save(fig,name):
    fig.savefig(F/(name+'.svg'),metadata={'Date':None})
    fig.savefig(F/(name+'.png'),dpi=185)
    plt.close(fig)

def table(name):
    df=pd.read_csv(OUT/(name+'.csv'))
    if 'view' in df:
        df['policy']=df['view']+'_'+df['method']
    return df

def compact(ax,title):
    ax.set_title(title)
    ax.grid(axis='x')

def bars():
    data=table('metrics')
    fig,axes=plt.subplots(1,3,figsize=(12.5,4.75))
    fig.subplots_adjust(left=.155,right=.99,bottom=.19,top=.84,wspace=.23)
    metrics=['ddr','pdr','radio_per_ontime']
    titles=['On-time delivery (%)','Delivery (%)','mJ / on-time packet']
    pairs=[data[data.split==s].set_index('policy').loc[BUDGET] for s in SPLITS]
    for j,(ax,col) in enumerate(zip(axes,metrics)):
        compact(ax,titles[j])
        y=np.arange(len(BUDGET))
        for idx,(tab,offset,color) in enumerate(zip(pairs,[-.16,.16],[TEAL,BLUE])):
            ax.barh(y+offset,tab[col],height=.27,color=color,label=TITLES[idx])
        ax.set_yticks(y,[LABEL[p] for p in BUDGET] if j==0 else ['']*len(y))
        ax.invert_yaxis()
        ax.set_xlim(0,max(pairs[0][col].max(),pairs[1][col].max())*1.06)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,loc='lower center',frameon=False)
    save(fig,'shared_pool')

def sensitivity():
    t=table('cache_dev')
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.9))
    fig.subplots_adjust(left=.06,right=.98,bottom=.24,top=.81,wspace=.23)
    for ax,k,title in zip(axes,SPLITS,TITLES):
        ax.set_title(title+' / validation DDR (%)')
        for i,c,m,l in [(0,BLUE,'o','Reciprocal echo required'),(1,TEAL,'s','Received HELLO allowed')]:
            d=t[(t.split==k)&(t.id%2==i)]
            ax.plot([1.,1.5,2.],d.ddr,marker=m,color=c,label=l,lw=2.4)
        ax.set_xticks([1,1.5,2],['1.0 s','1.5 s','2.0 s'])
        ax.grid()
    z=table('score_dev').query("split=='equal'")
    ax=axes[2]
    ax.set_title('14 scores / equal split weight')
    ax.scatter(z.ddr,z.mj_on,color=MUTE,s=36)
    x=z[z.selected].iloc[0]
    ax.scatter(x.ddr,x.mj_on,color=TEAL,marker='*',s=210,zorder=4)
    ax.axvline(z.ddr.max()-.15,color=GOLD,ls='--')
    ax.set_xlabel('DDR (%)')
    ax.set_ylabel('mJ / on-time packet',labelpad=5)
    ax.grid()
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.085,0),ncol=2,frameon=False)
    save(fig,'selection')

def ablations():
    keys=['original_v1','original_tuned','mutual_tuned','expanded_rule','expanded_v1','expanded_tuned']
    data=table('metrics')
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.6))
    fig.subplots_adjust(left=.16,right=.98,bottom=.12,top=.83,wspace=.17)
    for j,(ax,col,title) in enumerate(zip(axes,['ddr','radio_per_ontime'],['DDR (%)  /  higher is better','mJ per on-time packet  /  lower is better'])):
        compact(ax,title)
        z=data.pivot(index='policy',columns='split',values=col).loc[keys]
        low=z.min().min();high=z.max().max();span=high-low
        ax.set_xlim(low-.14*span,high+.17*span)
        ax.set_ylim(len(keys)-.35,-.66)
        for i,(p,r) in enumerate(z.iterrows()):
            if p=='expanded_tuned':ax.axhspan(i-.45,i+.45,color='#e2f4ee',lw=0)
            ax.plot([r.regular,r.stress],[i,i],color=PALE,lw=2)
            for k,c,m in [('regular',TEAL,'o'),('stress',BLUE,'s')]:
                x=r[k]
                sign=1 if x>=r.mean() else -1
                ax.plot(x,i,marker=m,color=c,ms=7)
                ax.annotate(f'{x:.2f}',(x,i),xytext=(sign*7,0),textcoords='offset points',
                         va='center',ha='left' if sign==1 else 'right',size=10.5,color=c,weight='bold')
        ax.set_yticks(range(len(keys)),[LABEL[p] for p in keys] if not j else ['']*len(keys))
    save(fig,'ablation')

def timing():
    tab=table('deadlines')
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.25))
    fig.subplots_adjust(left=.06,right=.98,bottom=.24,top=.84,wspace=.15)
    for j,(ax,k) in enumerate(zip(axes,SPLITS)):
        ax.set_title(TITLES[j]+'  /  on-time delivery (%)')
        t=tab[tab.split==k].pivot(index='deadline',columns='policy',values='ddr')
        for p,mark,ls in zip(['original_v1','mutual_tuned','expanded_stop','expanded_rule','expanded_tuned'],
                             ['D','v','^','s','o'],['-','--',':','--','-']):
            ax.plot(range(4),t[p],color=C.get(p,MUTE),marker=mark,linestyle=ls,lw=2.2,label=LABEL[p],
                    ms=9 if p=='expanded_rule' else 5,mfc='white' if p=='expanded_rule' else C.get(p,MUTE))
        ax.set_xticks(range(4),[str(x)+' ms' for x in t.index])
        ax.grid()
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,loc='lower center',ncol=5)
    save(fig,'deadline')

def power():
    data=table('metrics')
    keys=['original_v1','mutual_tuned','expanded_rule','expanded_v1','expanded_tuned']
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.2))
    fig.subplots_adjust(left=.16,right=.98,bottom=.25,top=.81,wspace=.18)
    for j,(ax,k) in enumerate(zip(axes,SPLITS)):
        compact(ax,TITLES[j]+'  /  mJ per injection')
        z=data[data.split==k].set_index('policy').loc[keys]
        y=np.arange(len(keys))
        ax.barh(y,z.control_mj,height=.49,color=PALE,label='HELLO + location')
        ax.barh(y,z.air_mj,left=z.control_mj,height=.49,color=TEAL,label='Data + ACK')
        for i,r in enumerate(z.itertuples()):
            ax.text(r.total_mj+2,i,f'{r.total_mj:.2f}',va='center',color=INK,weight='bold')
            ax.text(r.control_mj+r.air_mj/2,i,f'{r.air_mj:.1f}',ha='center',va='center',size=10,color='white')
        ax.set_ylim(len(keys)-.38,-.62);ax.set_xlim(0,154)
        ax.set_yticks(y,[LABEL[p] for p in keys] if not j else ['']*len(keys))
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=2,frameon=False,loc='lower center')
    save(fig,'energy')

def asymmetric():
    t=table('asymmetry')
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.3))
    fig.subplots_adjust(left=.062,right=.98,bottom=.24,top=.84,wspace=.15)
    for j,(ax,k) in enumerate(zip(axes,SPLITS)):
        ax.set_title(TITLES[j]+'  /  on-time delivery (%)')
        z=t[t.split==k].pivot(index='block',columns='policy',values='ddr')
        for p,m in zip(['original_v1','mutual_tuned','expanded_tuned'],['D','v','o']):
            ax.plot(z.index,z[p],marker=m,color=C[p],label=LABEL[p],lw=2.3,ms=7)
        ax.set_xticks([0,10,25],['0% blocked','10% blocked','25% blocked'])
        ax.grid()
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
    save(fig,'asymmetry')

def literature():
    t=table('literature')
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.2))
    fig.subplots_adjust(left=.16,right=.976,bottom=.22,top=.82,wspace=.47)
    ax=axes[0]
    compact(ax,'Drones 10(5) 336   /   EPSDP (mJ, log)')
    x=t[t.measurement=='EPSDP'].pivot(index='condition',columns='method',values='value')
    x=x.loc[['Star 15 m','Rectangle 100 m','Square 400 m']]
    y=np.arange(3)
    ax.set_xscale('log')
    for v,label,c,m in [('No QoS','No QoS',MUTE,'s'),('AI SMOTE EMERGENCY','AI QoS',TEAL,'o')]:
        ax.scatter(x[v],y,color=c,s=60,label=label,marker=m,zorder=2)
        for i,value in enumerate(x[v]):
            ax.annotate(f'{value:.2f}',(value,i),xytext=(0,12 if m=='s' else -18),
                         textcoords='offset points',color=c,ha='center',weight='bold',size=10)
    ax.set_ylim(2.6,-.65);ax.set_xlim(.25,2000)
    ax.set_yticks(y,x.index)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),frameon=False,ncol=2)
    ax=axes[1]
    compact(ax,'Reported change vs each paper’s reference (%)')
    tests=[('RLFR','routing energy change'),('RLFR','delay change'),('TLQ-Geo','energy change'),
           ('TLQ-Geo','delay change'),('TLQ-Geo','overhead change')]
    labels=['RLFR · energy','RLFR · delay','TLQ · energy','TLQ · delay','TLQ · overhead']
    ax.axvline(0,color=INK,lw=1)
    for j,(method,measurement) in enumerate(tests):
        v=t[(t.method==method)&(t.measurement==measurement)].value.iloc[0]
        c=BLUE if method=='RLFR' else GOLD
        ax.barh(j,v,height=.38,color=c)
        ax.text(v+(1 if v>0 else -1),j,f'{v:+.2f}',ha='right' if v<0 else 'left',va='center',weight='bold',color=c,size=10.5)
    ax.set_yticks(range(5),labels);ax.set_ylim(4.55,-.6);ax.set_xlim(-47,23)
    ax.set_xlabel('RLFR vs QNS     /     TLQ-Geo vs QRCF')
    save(fig,'papers')

def price():
    z=table('metrics')
    traffic=[1,2,5,10,20,50]
    fig,axes=plt.subplots(1,2,figsize=(12.5,4.1))
    fig.subplots_adjust(left=.06,right=.98,bottom=.24,top=.83,wspace=.16)
    records=[]
    for ax,k,title in zip(axes,SPLITS,TITLES):
        t=z[z.split==k].set_index('policy')
        ax.set_title(title+'  /  mJ per on-time packet')
        for p,ls,m in [('original_v1','--','o'),('expanded_tuned','-','s')]:
            r=t.loc[p]
            for full in [False,True]:
                power=r.fixed_total-r.control_mj if full else r.air_mj
                y=(power+r.control_mj/np.array(traffic))*100/r.ddr
                for rate,val in zip(traffic,y):
                    records.append(dict(split=k,policy=p,fixed=full,assumed_packets_per_s=rate,mj_on=val))
                ax.plot(traffic,y,ls=ls,color=C[p],marker=m,ms=5,lw=1.8,
                        mfc='white' if full else C[p],label=LABEL[p]+(' · fixed' if full else ' · distance'))
        ax.set_xscale('log')
        ax.set_xticks(traffic,list(map(str,traffic)))
        ax.grid()
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False,fontsize=10.5)
    pd.DataFrame(records).to_csv(OUT/'cost_sensitivity.csv',index=False)
    save(fig,'power_check')

def main():
    F.mkdir(exist_ok=True)
    for fn in (sensitivity,bars,ablations,timing,power,asymmetric,price,literature):
        fn()

if __name__=='__main__':main()
