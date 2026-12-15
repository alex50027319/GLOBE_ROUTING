"""Rebuild the publication figures from the paired ns-3 run files."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .analyze import OUT, DELAY, IDLE
from .run import CHANNELS

F=OUT/'figures'
COL='#102d47'
TEAL='#007d71'
AMBER='#c16a16'
BLUE='#436db2'
RED='#ae4563'
GRAY='#7592a7'
PAL=dict(rescue=TEAL,redirect=COL,mutual=AMBER,expanded=GRAY,guard=BLUE,aodv=RED,olsr='#77539c',
         simple='#95721b',wide='#4e7b9a')
NAME=dict(rescue='Rescue',redirect='Redirect',mutual='Mutual',expanded='Expanded',guard='Guard',
          olsr='OLSR',aodv='AODV',noMemory='No memory',noProbe='No probe',simple='No neural score',
          late='Late only',wide='Wide')
CH=['Clean','Fixed 10%','Fixed 25%','Changing 25%','Soft 10 dB']
plt.rcParams.update({'figure.dpi':145,'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'axes.titleweight':'bold','text.color':COL,'axes.labelcolor':COL,'axes.titlecolor':COL,
    'xtick.color':COL,'ytick.color':COL,'xtick.major.size':0,'ytick.major.size':0,
    'legend.frameon':False,'svg.hashsalt':'rescue-v1','axes.axisbelow':True,
    'axes.grid':False,'grid.color':'#d8e3ec','grid.linewidth':.7})
def save(fig,name):
    fig.savefig(F/(name+'.svg'),metadata={'Date':None},bbox_inches='tight',pad_inches=.12)
    fig.savefig(F/(name+'.png'),bbox_inches='tight',pad_inches=.12,dpi=225)
    plt.close(fig)
def values(key,metric):
    return np.array([m.at[(c,key),metric] for c in CHANNELS])
def grouped(ax,metric,title,methods,labels=True):
    centers=np.arange(5)
    w=.82/len(methods)
    for j,key in enumerate(methods):
        ys=values(key,metric)
        bars=ax.bar(centers+w*(j-(len(methods)-1)/2),ys,w*.94,color=PAL[key],label=NAME[key])
        if labels and key in ['rescue','redirect']:
            ax.bar_label(bars,fmt='%.1f',padding=4,color=PAL[key],fontsize=8.7,fontweight='bold')
    ax.set_xticks(centers,CH);ax.set_xlim(-.55,4.55)
    ax.set_title(title,loc='left',pad=12)
    ax.grid(axis='y')
    ax.set_ylim(0,ax.get_ylim()[1]*1.14)
def performance():
    fig,ax=plt.subplots(figsize=(9.5,4.45))
    grouped(ax,'ddr8','Delivered within 8 ms   /   % of all packets',
            ['expanded','mutual','redirect','rescue'])
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.105),ncol=4)
    save(fig,'delivery')
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.65))
    for ax,metric,title in zip(axes,['ddr8_pp','pdr_pp'],['8 ms delivery','Delivery by end of run']):
        df=ci[(ci.reference=='redirect')&(ci.metric==metric)].set_index('channel').loc[CHANNELS]
        ax.axvline(0,color=COL,lw=1)
        for j,r in enumerate(df.itertuples()):
            color=TEAL if r.low>0 else AMBER
            ax.plot([r.low,r.high],[j,j],lw=2.7,color=color,solid_capstyle='round')
            ax.plot(r.difference,j,'o',color=color,mec='white',ms=8)
            ax.text(r.high+.8,j,f'{r.difference:+.2f}',va='center',fontsize=9,fontweight='bold')
        ax.set_yticks(range(5),CH)
        ax.set_xlim(min(-4,df.low.min()-1),df.high.max()+9)
        ax.set_ylim(4.5,-.5); ax.grid(axis='x')
        ax.set_title(title,loc='left',pad=10);ax.set_xlabel('Rescue minus Redirect   /   pp')
    fig.tight_layout(w_pad=1)
    save(fig,'paired')

def delay():
    raw=pd.read_csv(OUT/'test.csv.gz')
    fig,axes=plt.subplots(2,2,figsize=(9.6,5.5),sharey=True,sharex=True)
    for ax,ch,title in zip(axes.flat,CHANNELS[1:],CH[1:]):
        for key in ['aodv','olsr','mutual','redirect','rescue']:
            d=raw[(raw.channel==ch)&(raw.policy==key)][DELAY].to_numpy().ravel()/1e6
            x=np.geomspace(.75,100,420)
            y=np.searchsorted(np.sort(d[d>0]),x,side='right')/len(d)*100
            ax.step(x,y,where='post',lw=2.3 if key=='rescue' else 1.55,
                    color=PAL[key],label=NAME[key],ls='--' if key in ['aodv','olsr'] else '-')
        ax.set_title(title,loc='left',fontsize=10)
        ax.set_xscale('log');ax.set_xticks([1,2,4,8,15,25,50,100],[1,2,4,8,15,25,50,100]);ax.minorticks_off()
        ax.axvline(8,ls=':',lw=1.25,color=GRAY);ax.grid(axis='y')
        ax.set_ylim(0,103);ax.set_xlim(.8,105)
    for ax in axes[:,0]:ax.set_ylabel('Delivered (%)')
    for ax in axes[1]:ax.set_xlabel('Deadline (ms, log)')
    axes[0,0].legend(ncol=5,loc='lower left',bbox_to_anchor=(.07,1.13))
    fig.tight_layout(w_pad=1.4,h_pad=1.5)
    save(fig,'deadlines')

def cost():
    fig,axes=plt.subplots(2,1,figsize=(9.2,6))
    methods=['mutual','redirect','rescue']
    grouped(axes[0],'j_timely','All 24 radios, including idle   /   J per on-time delivery',methods)
    grouped(axes[1],'increment_mj_timely','Energy above idle   /   mJ per on-time delivery',methods)
    axes[0].legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.15))
    fig.tight_layout(h_pad=2.4)
    save(fig,'energy')
    fig,axes=plt.subplots(2,1,figsize=(9.2,6))
    grouped(axes[0],'data_frames_per_packet','Large PHY frames per injected packet   /   count',methods)
    grouped(axes[1],'dupes_per100','Extra sink arrivals per 100 injections   /   count',methods)
    axes[0].legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.15))
    fig.tight_layout(h_pad=2.4)
    save(fig,'traffic')

def ablation():
    fig,ax=plt.subplots(figsize=(9.6,4.3))
    ids=['expanded','mutual','redirect','guard','late','noMemory','noProbe','simple']
    vals=np.array([values('rescue','ddr8')-values(k,'ddr8') for k in ids])
    colors=matplotlib.colors.LinearSegmentedColormap.from_list('heat',['#b65031','#fbfbfa',TEAL])
    ax.imshow(np.clip(vals,-12,12),vmin=-12,vmax=12,aspect='auto',cmap=colors)
    for i,key in enumerate(ids):
        for j,ch in enumerate(CHANNELS):
            val=vals[i,j]
            r=ci[(ci.reference==key)&(ci.channel==ch)&(ci.metric=='ddr8_pp')].iloc[0]
            ax.text(j,i,f'{val:+.2f}'+(' *' if r.low>0 or r.high<0 else ''),ha='center',va='center',
                    color='white' if abs(val)>7.2 else COL,fontweight='bold')
    ax.set_xticks(range(5),CH); ax.xaxis.tick_top()
    ax.set_yticks(range(len(ids)),[NAME[k] for k in ids])
    ax.set_xticks(np.arange(-.5,5,1),minor=True); ax.set_yticks(np.arange(-.5,len(ids),1),minor=True)
    ax.tick_params(which='minor',length=0); ax.grid(which='minor',color='white',lw=2.5)
    ax.set_title('Rescue minus each reference   /   8 ms delivery, pp',pad=16,loc='left')
    save(fig,'ablation')

def adaptive():
    ext=pd.read_csv(OUT/'extra_metrics.csv').set_index(['channel','policy'])
    fig,ax=plt.subplots(figsize=(9.5,4.2))
    for j,(key,color) in enumerate([('redirect',COL),('wide',AMBER),('rescue',BLUE),('adaptive',TEAL)]):
        ys=[ext.at[(c,key),'ddr8'] for c in CHANNELS]
        bars=ax.bar(np.arange(5)+.2*(j-1.5),ys,.19,label=key.capitalize(),color=color)
        if key in ['adaptive','wide']:
            ax.bar_label(bars,fmt='%.1f',color=color,fontweight='bold',fontsize=9,padding=4)
    ax.set_xticks(np.arange(5),CH)
    ax.grid(axis='y');ax.set_ylim(0,105)
    ax.legend(ncol=4,bbox_to_anchor=(.5,1.1),loc='lower center')
    ax.set_title('Follow-up   /   Delivered within 8 ms (%)',loc='left',pad=14)
    save(fig,'adaptive')

def groups():
    tab=pd.read_csv(OUT/'populations.csv').set_index(['channel','policy','pop'])
    fig,axes=plt.subplots(1,2,figsize=(9.5,3.95),sharey=True)
    for ax,pop in zip(axes,['ordinary','bottleneck']):
        for i,c in enumerate(CHANNELS):
            a,b=[tab.at[(c,p,pop),'ddr8'] for p in ('redirect','rescue')]
            ax.plot([a,b],[i,i],lw=2.8,color='#a9c2ce')
            ax.scatter([a,b],[i,i],s=55,c=[COL,TEAL],edgecolors='white',zorder=3)
            ax.text(102,i,f'{b-a:+.1f}',va='center',fontsize=9,color=TEAL if b>a else RED,fontweight='bold')
        ax.grid(axis='x');ax.set_xlim(0,119);ax.set_ylim(4.5,-.5);ax.set_xticks([0,25,50,75,100])
        ax.set_title(pop.capitalize(),loc='left')
        ax.set_yticks(range(5),CH);ax.set_xlabel('8 ms delivery (%)                         Δ pp')
    fig.tight_layout(w_pad=2)
    save(fig,'population')
if __name__=='__main__':
    F.mkdir(exist_ok=True)
    m=pd.read_csv(OUT/'metrics.csv').set_index(['channel','policy'])
    ci=pd.read_csv(OUT/'intervals.csv')
    performance();delay();cost();ablation();groups();adaptive()
