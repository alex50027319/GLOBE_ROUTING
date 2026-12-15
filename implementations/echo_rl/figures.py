"""Rebuild comparison and learning diagnostics from the archived packet-level results."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json
from .prepare import OUT
from .select_model import HARD
from .analyze import ARMS
from implementations.echo_ns3.run import CHANNELS
from implementations.echo_ns3.analyze import DELAY
from implementations.echo_ns3.figures import TEAL,BLUE,COL,GRAY,AMBER,RED,CH

F=OUT/'figures'
plt.rcParams.update({'svg.hashsalt':'echo-mc-20261215','font.size':10})
NAME=dict(adaptive='Adaptive',fast='Fast',light='Light',expanded='Expanded',mutual='Mutual',redirect='Redirect',
          early='Early-2',two='Rule-2',q1='MC-1',q2='MC-2',mode='Mode only',rank='Relay only',
          aodv='AODV',olsr='OLSR')
PAL=dict(adaptive=COL,fast=BLUE,light=GRAY,two=AMBER,q1='#6f64a2',q2=TEAL,early=RED,
         aodv=RED,olsr='#77629b',redirect=GRAY)
def save(fig,tag):
    fig.savefig(F/(tag+'.png'),dpi=225,bbox_inches='tight',pad_inches=.13)
    fig.savefig(F/(tag+'.svg'),metadata={'Date':None},bbox_inches='tight',pad_inches=.13)
    plt.close(fig)

def vals(p,k):
    return [mt.at[(ch,p),k] for ch in CHANNELS]

def bars(ax,policies,k,title,labels):
    width=.82/len(policies)
    for i,p in enumerate(policies):
        h=vals(p,k)
        b=ax.bar(np.arange(5)+width*(i-(len(policies)-1)/2),h,.94*width,label=NAME[p],color=PAL[p])
        if p in labels:
            ax.bar_label(b,fmt='%.1f',padding=4,color=PAL[p],fontsize=9,fontweight='bold')
    ax.set_xticks(range(5),CH)
    ax.set_xlim(-.55,4.55)
    ax.set_ylim(0,ax.get_ylim()[1]*1.14)
    ax.grid(axis='y');ax.set_title(title,loc='left',pad=10)

def overview():
    fig,ax=plt.subplots(figsize=(9.4,4.25))
    bars(ax,['adaptive','fast','q1','q2'],'ddr8','Delivery within 8 ms   /   % of injected packets',['adaptive','q2'])
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.11),ncol=4)
    save(fig,'delivery')
    fig,axs=plt.subplots(2,1,figsize=(9.4,6))
    bars(axs[0],['adaptive','q1','q2'],'j_timely','All radios including idle   /   J per on-time packet',['adaptive','q2'])
    bars(axs[1],['adaptive','q1','q2'],'increment_mj_timely','Above idle   /   mJ per on-time packet',['adaptive','q2'])
    axs[0].legend(loc='lower center',bbox_to_anchor=(.5,1.14),ncol=3)
    fig.tight_layout(h_pad=2.3)
    save(fig,'energy')
    fig,axs=plt.subplots(2,1,figsize=(9.4,6))
    bars(axs[0],['adaptive','fast','q1','q2'],'dupes_per100','Extra arrivals   /   per 100 injections',['adaptive','q2'])
    bars(axs[1],['adaptive','fast','q1','q2'],'tx_ms_per_packet','Network sum of PHY transmit time   /   ms per injection',['adaptive','q2'])
    axs[0].legend(loc='lower center',bbox_to_anchor=(.5,1.14),ncol=4)
    fig.tight_layout(h_pad=2.4)
    save(fig,'cost')

def learn():
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.55),sharey=True)
    for i,ax in enumerate(axes,1):
        h=pd.DataFrame(json.loads((OUT/f'models/train{i}.json').read_text())['history'])
        for k,color in [('holdout',COL),('train',TEAL)]:
            z=h[h.epoch>0].groupby('epoch')[k]
            ax.plot(z.mean(),lw=2.2,color=color,label=k.capitalize())
            ax.fill_between(z.mean().index,z.min(),z.max(),color=color,alpha=.12)
        p=h[h.chosen]
        ax.scatter(p.epoch,p.holdout,c=AMBER,s=32,zorder=3,edgecolors='white',label='Saved')
        ax.grid(axis='y');ax.set_xticks([1,5,10,15,20]);ax.set_xlabel('Epoch')
        ax.set_title('Policy iteration '+str(i),loc='left')
    axes[0].set_ylabel('Paired value loss')
    axes[1].legend(loc='best',fontsize=9)
    fig.tight_layout()
    save(fig,'learning')
    x=pd.read_csv(OUT/'selection.csv')
    fig,axes=plt.subplots(1,2,figsize=(9.35,3.55),sharey=True)
    for j,ax in enumerate(axes,1):
        for stage,color in [(1,TEAL),(2,BLUE)]:
            y=x[(x.budget==j)&(x.stage==stage)].sort_values('margin')
            ax.plot(y.margin,y.score,marker='o',ms=6,color=color,lw=2,label=f'Iteration {stage}')
        v=x[x.budget==j].iloc[0]
        ax.scatter([v.margin],[v.score],marker='*',s=165,color=AMBER,zorder=3)
        ax.grid(axis='y');ax.set_xlabel('Minimum predicted advantage')
        ax.set_xticks([0,.04,.1],['0','0.04','0.10'])
        ax.set_title(f'Broadcast limit {j}',loc='left')
    axes[0].legend(loc='best');axes[0].set_ylabel('Validation score')
    fig.tight_layout()
    save(fig,'selection')

def confirmation():
    cn=pd.read_csv(OUT/'confirm_metrics.csv').set_index(['channel','policy'])
    ci=pd.read_csv(OUT/'confirm_intervals.csv').query('metric=="ddr8_pp"')
    fig,axes=plt.subplots(2,1,figsize=(9.4,6.3),gridspec_kw={'height_ratios':[1.15,1]})
    ax=axes[0]
    for j,(p,label,color) in enumerate([('adaptive','Adaptive',COL),('fast','Fast',BLUE),
                                       ('q1','MC-1',TEAL),('short','MC-1 Short',AMBER)]):
        ys=[cn.at[(ch,p),'ddr8'] for ch in CHANNELS]
        ax.bar(np.arange(5)+.2*(j-1.5),ys,.186,color=color,label=label)
    ax.set_xticks(np.arange(5),CH);ax.set_ylim(0,105);ax.grid(axis='y')
    ax.legend(ncol=4,bbox_to_anchor=(.5,1.13),loc='lower center')
    ax.set_title('New terrains   /   8 ms delivery (%)',loc='left',pad=14)
    ax=axes[1];ax.axvline(0,lw=1,ls='--',color=COL)
    names=dict(**NAME,short='MC-1 Short',rapid='Light Short')
    for i,r in enumerate(ci.itertuples()):
        color=TEAL if r.lo>0 else RED if r.hi<0 else AMBER
        ax.plot([r.lo,r.hi],[i,i],lw=3,color=color)
        ax.scatter([r.estimate],[i],c=color,s=54,ec='white',zorder=3)
        ax.text(1.02,i,f'{r.estimate:+.2f}   [{r.lo:+.2f}, {r.hi:+.2f}]',transform=ax.get_yaxis_transform(),
                fontsize=9,weight='bold',va='center')
    ax.set_yticks(range(5),[names[x]+'  vs  '+names[y] for x,y in zip(ci.subject,ci.reference)])
    ax.grid(axis='x');ax.set_ylim(4.5,-.5)
    ax.set_xlabel('Asymmetric mean difference (pp)')
    ax.set_title('Five comparisons   /   family-wise 95% intervals',loc='left')
    fig.tight_layout(h_pad=2.3)
    save(fig,'confirmation')

def comparisons():
    df=pd.read_csv(OUT/'paired_hard.csv').query('primary')
    fig,ax=plt.subplots(figsize=(9.05,3.05))
    ax.axvline(0,color=COL,lw=1,ls='--')
    for i,r in enumerate(df.itertuples()):
        color=TEAL if r.lo>0 else RED if r.hi<0 else AMBER
        ax.plot([r.lo,r.hi],[i,i],solid_capstyle='round',lw=3,color=color)
        ax.scatter([r.estimate],[i],s=65,c=color,ec='white',zorder=3)
        ax.text(1.02,i,f'{r.estimate:+.2f}    [{r.lo:+.2f}, {r.hi:+.2f}]',ha='left',va='center',
                transform=ax.get_yaxis_transform(),fontsize=10,color=COL,weight='bold')
    ax.set_yticks(range(4),[NAME[r.subject]+'  vs  '+NAME[r.reference] for r in df.itertuples()])
    ax.set_ylim(3.6,-.6);ax.grid(axis='x')
    ax.set_xlabel('8 ms delivery difference (percentage points)')
    ax.set_title('Three asymmetric conditions   /   family-wise 95% intervals',loc='left',pad=14)
    save(fig,'paired')
    ps=['adaptive','light','fast','early','two','mode','rank','q1']
    tab=np.array([np.subtract(vals('q2','ddr8'),vals(p,'ddr8')) for p in ps])
    fig,ax=plt.subplots(figsize=(9,3.85))
    cmap=matplotlib.colors.LinearSegmentedColormap.from_list('grad',[RED,'#f8fbfa',TEAL])
    ax.imshow(tab,cmap=cmap,vmin=-3,vmax=3,aspect='auto')
    for i,p in enumerate(ps):
        for j,cell in enumerate(tab[i]):
            ax.text(j,i,f'{cell:+.2f}',ha='center',va='center',weight='bold',color='white' if abs(cell)>1.9 else COL)
    ax.set_xticks(range(5),CH);ax.xaxis.tick_top()
    ax.set_yticks(range(len(ps)),[NAME[p] for p in ps])
    ax.set_xticks(np.arange(-.5,5,1),minor=True);ax.set_yticks(np.arange(-.5,len(ps),1),minor=True)
    ax.tick_params(which='minor',length=0)
    ax.grid(which='minor',color='white',lw=2.5)
    ax.set_title('MC-2 minus control   /   8 ms delivery (pp)',loc='left',pad=14)
    save(fig,'ablation')

def latency():
    df=pd.concat([pd.read_csv(OUT/(tag+'.csv.gz')) for tag in ['reference','learned']])
    fig,axs=plt.subplots(2,2,figsize=(9.6,5.25),sharey=True,sharex=True)
    for ax,ch,title in zip(axs.flat,CHANNELS[1:],CH[1:]):
        for key in ['aodv','olsr','adaptive','q1','q2']:
            d=df[(df.channel==ch)&(df.policy==key)][DELAY].to_numpy().ravel()/1e6
            x=np.geomspace(.8,100,500)
            y=np.searchsorted(np.sort(d[d>0]),x,side='right')/len(d)*100
            ax.step(x,y,where='post',lw=2.2 if key=='q2' else 1.55,color=PAL[key],label=NAME[key],
                    ls='--' if key in ['aodv','olsr','adaptive'] else '-')
        ax.set_title(title,loc='left',fontsize=10)
        ax.set_xscale('log');ax.set_xticks([1,2,4,8,15,25,50,100],[1,2,4,8,15,25,50,100]);ax.minorticks_off()
        ax.axvline(8,ls=':',color=GRAY);ax.grid(axis='y')
        ax.set_ylim(0,104);ax.set_xlim(.8,105)
    for ax in axs[:,0]:ax.set_ylabel('Delivered (%)')
    for ax in axs[1]:ax.set_xlabel('Deadline (ms, log)')
    axs[0,0].legend(ncol=5,loc='lower left',bbox_to_anchor=(.08,1.12))
    fig.tight_layout(w_pad=1.5,h_pad=1.4)
    save(fig,'deadlines')

if __name__=='__main__':
    F.mkdir(exist_ok=True,parents=True)
    mt=pd.read_csv(OUT/'metrics.csv').set_index(['channel','policy'])
    learn();overview();comparisons();latency();confirmation()
