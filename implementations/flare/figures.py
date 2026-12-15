"""Publication plots and presentation copies from the frozen summary tables."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from .prepare import OUT
F=OUT/'figures'
F.mkdir(exist_ok=True,parents=True)
NAMES=dict(fast='Fast',short='MC-1 Short',learn='AsymHop',adaptive='Adaptive',one='One',warm='Warm',rule='Rule',
           sg='SG-Local',sgplus='SG-Recovery',sgnow='SG-Now',fr='Fast-R',cap='Fast-3',aodv='AODV',olsr='OLSR')
blue='#163956';green='#00796c';orange='#af4c13';slate='#516c88';purple='#624a93'
pal=dict(fast=blue,short=slate,learn=green,sg=orange,sgplus=purple,fr='#cb750b',warm=purple,rule=orange)
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'axes.titleweight':'bold','axes.titlecolor':blue,'text.color':blue,'xtick.color':blue,
    'ytick.color':blue,'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True,'grid.color':'#d5e1e7',
    'legend.frameon':False,'pdf.fonttype':42,'svg.hashsalt':'asymhop'})
def save(fig,name):
    for ext in ['pdf','png','svg']:
        metadata={'CreationDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else {}
        fig.savefig(F/(name+'.'+ext),dpi=280,metadata=metadata,bbox_inches='tight',pad_inches=.10)
    plt.close(fig)

def diagram():
    fig,ax=plt.subplots(figsize=(7.05,2.82))
    ax.set(xlim=(0,10),ylim=(0,4.05));ax.axis('off')
    def box(x,y,w,h,s,c=blue,bg='#edf3f8'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.045,rounding_size=0.08",fc=bg,ec=c,lw=.9))
        ax.text(x+w/2,y+h/2,s,va='center',ha='center',color=c,fontsize=8.6,linespacing=1.3)
    def arrow(x,y,a,b):
        ax.annotate('',xy=(a,b),xytext=(x,y),arrowprops=dict(arrowstyle='->',color=slate,lw=1.1))
    box(.1,2.28,2.23,1.09,'Local HELLO cache\nACK and loss history\nTime and hop budget')
    box(2.8,2.28,2.2,1.09,'Rule action\n+ feasible mask\n+ 144 features')
    box(5.46,2.28,1.88,1.09,'Mean of five\nvalue networks\nMargin 0.04',green,'#e7f6f2')
    box(7.84,2.28,2.05,1.09,'Preferred or\nalternative\nunicast')
    for x,y in [(2.33,2.8),(5.,5.46),(7.34,7.84)]:arrow(x,2.82,y,2.82)
    box(5.46,.21,1.88,1.16,'Recovery\nbroadcast\nif quota remains',green,'#e7f6f2')
    box(7.84,.21,2.05,1.16,'Receiver timer\nForward or cancel\non decoded data')
    arrow(6.4,2.25,6.4,1.4);arrow(7.35,.79,7.83,.79)
    box(.1,.21,4.9,1.16,'Training only   /   fork at one decision\nChange one action and resume the rule\nUse first arrival, attempts and duplicates',purple,'#f4f0fa')
    ax.text(.06,3.8,'Per-hop forwarding with locally observed feedback',fontweight='bold',fontsize=11)
    save(fig,'policy')

def learning():
    h=pd.DataFrame(json.loads((OUT/'models/train.json').read_text())['history'])
    grid=pd.read_csv(OUT/'development.csv').query("group=='grid'")
    fig,axs=plt.subplots(1,2,figsize=(7.05,2.58))
    ax=axs[0]
    for key,c in [('train',blue),('holdout',green)]:
        x=h.groupby('epoch')[key]
        ax.fill_between(x.mean().index,x.min(),x.max(),alpha=.1,color=c)
        ax.plot(x.mean(),label=key.capitalize(),color=c,lw=1.8)
    ax.scatter(h[h.chosen].epoch,h[h.chosen].holdout,s=19,color=orange,zorder=3,label='Saved')
    ax.set_xticks([0,3,6,9,12,15]);ax.set_xlabel('Epoch');ax.set_title('(a)  Paired value loss',loc='left')
    ax.legend(fontsize=7.5)
    ax=axs[1]
    for k,c in [(2,slate),(3,green)]:
        g=grid[grid.budget==k].sort_values('margin')
        ax.plot(g.margin,g.score,marker='o',ms=4,lw=1.7,color=c,label=f'Quota {k}')
    ax.set_title('(b)  Development score',loc='left');ax.set_xlabel('Action margin')
    ax.set_xticks([0,.04,.10,.18]);ax.legend(fontsize=7.5)
    for ax in axs:ax.grid(axis='y')
    fig.tight_layout()
    save(fig,'learning')

def outcome(m):
    fig,axs=plt.subplots(1,2,figsize=(7.2,3.18))
    for j,(metric,title) in enumerate([('ddr8','Delivered by 8 ms'),('pdr','Eventually delivered')]):
        ax=axs[j]
        ps=['sg','sgplus','fast','short','fr','learn']
        for i,p in enumerate(ps):
            vals=[m.at[(p,c),metric] for c in ['p10','p25']]
            bars=ax.barh(np.arange(2)+(i-2.5)*.135,vals,.115,color=pal[p],label=NAMES[p])
            ax.bar_label(bars,fmt='%.2f',fontsize=7.6,padding=3)
        ax.set_yticks([0,1],['10%','25%']);ax.invert_yaxis();ax.set_xlim(0,93);ax.set_xticks([0,20,40,60,80])
        ax.grid(axis='x');ax.set_xlabel('Share of injections (%)')
        ax.set_title(f'({"ab"[j]})  {title}',loc='left')
    fig.tight_layout()
    fig.legend(*axs[0].get_legend_handles_labels(),ncol=6,loc='lower center',bbox_to_anchor=(.5,.97),fontsize=8,columnspacing=1.2,handlelength=1.2)
    save(fig,'delivery')

def effects():
    df=pd.read_csv(OUT/'paired.csv')
    df=df.query('policy=="learn" and metric=="ddr8"')
    fig,ax=plt.subplots(figsize=(6.98,3.54))
    grid=[('p10','fast'),('p25','fast')]+[('fixed',p) for p in ['short','cap','fr','one','warm','rule','sgplus','sgnow']]
    ax.axvline(0,ls='--',color=slate,lw=1)
    names=[]
    for i,(ch,p) in enumerate(grid):
        r=df[(df.ref==p)&(df.channel==ch)].iloc[0]
        names.append(NAMES[p]+({'p10':'   10%','p25':'   25%','fixed':''}[ch]))
        c=green if r.primary else blue
        ax.plot([r.lo,r.hi],[i,i],color=c,lw=2)
        ax.scatter(r.estimate,i,ec='white',color=c,s=36,zorder=3)
        ax.text(1.018,i,f'{r.estimate:+.2f}   [{r.lo:+.2f}, {r.hi:+.2f}]',transform=ax.get_yaxis_transform(),va='center',fontsize=8.4,color=c)
    ax.set_yticks(range(len(grid)),names);ax.set_ylim(9.6,-.75);ax.grid(axis='x')
    ax.axhline(1.53,color=slate,lw=.65)
    ax.set_xlabel('AsymHop minus comparator (percentage points)')
    ax.set_title('On-time delivery    /    paired intervals',loc='left')
    fig.tight_layout()
    save(fig,'effects')

def cost(m):
    order=['fast','fr','rule','warm','short','learn']
    fig,axs=plt.subplots(1,3,figsize=(7.1,2.58))
    for i,(ax,key,title) in enumerate(zip(axs,['tx_ms_per_packet','dupes_per100','increment_mj_timely'],['TX ms / packet','Duplicates / 100','Extra mJ / on time'])):
        v=m.loc[order,key]
        bars=ax.barh(np.arange(len(v)),v,color=[pal[p] if p in ['learn','fast'] else '#98afbd' for p in order],height=.66)
        ax.bar_label(bars,fmt='%.2f',fontsize=7.4,padding=2)
        ax.set_yticks(range(len(v)),[NAMES[p] for p in order] if i==0 else ['']*len(v));ax.invert_yaxis()
        ax.set_xlim(0,max(v)*1.33);ax.set_title(title,fontsize=9);ax.grid(axis='x')
    fig.tight_layout()
    save(fig,'cost')

def strata():
    df=pd.read_csv(OUT/'strata.csv')
    x=df.pivot(index=['pop','family','speed'],columns='policy',values='ddr8')
    c=x[['fast','short','warm','rule']].rsub(x.learn,axis=0)
    fig,ax=plt.subplots(figsize=(6.8,3.3))
    hm=ax.imshow(c,aspect='auto',vmin=-6,vmax=6,cmap='BrBG')
    ax.set_xticks(range(4),[NAMES[k] for k in c]);ax.xaxis.tick_top()
    ax.set_yticks(range(8),[f'{p.title()} {f}   {v} m/s' for p,f,v in c.index])
    for j,row in enumerate(c.values):
        for i,v in enumerate(row):
            ax.text(i,j,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>3.9 else '#142a33')
    fig.colorbar(hm,ax=ax,pad=.03,label='Difference (pp)')
    fig.tight_layout()
    save(fig,'strata')
if __name__=='__main__':
    diagram();learning();outcome(pd.read_csv(OUT/'metrics.csv').set_index(['policy','channel']))
    effects();cost(pd.read_csv(OUT/'fixed.csv').set_index('policy'));strata()
