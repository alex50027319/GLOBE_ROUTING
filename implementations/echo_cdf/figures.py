"""Generate editable SVG and high-resolution PNG from the archived tables."""
import json
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from .train import OUT

NAMES={'stop':'Stop only','both':'Stop + risk','evo':'Evo-QGeo*','gat':'GAT-GRU-DDQN*',
       'rdqn':'RDQN-HERP*','fixed':'Fixed 1 B','local':'Local','greedy':'Greedy',
       'rule0':'Echo rule 0 B','rule1':'Echo rule 1 B','once':'CDF once','cdf0':'Echo-CDF 0 B','cdf1':'Echo-CDF 1 B'}
INK='#12304a';MUTE='#50677a';TEAL='#00776e';BLUE='#375bb0';GOLD='#b6521d';RED='#a43948'
COLOR=dict(stop=BLUE,cdf1=TEAL,rule1=GOLD,cdf0='#2089ab',both='#8c6897',fixed='#765ca7')
mpl.rcParams.update({'text.color':INK,'axes.labelcolor':MUTE,'xtick.color':MUTE,'ytick.color':INK,
 'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
 'font.size':11.5,'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'EchoCDF',
 'xtick.major.size':0,'ytick.major.size':0,'axes.titleweight':'bold','axes.titlelocation':'left',
 'axes.titlepad':14,'axes.titlesize':14,'axes.axisbelow':True,'grid.color':'#dbe6eb','grid.linewidth':.7})
F=OUT/'figures'
def read(k):return pd.read_csv(OUT/(k+'.csv'))
def save(fig,name):
    fig.savefig(F/(name+'.svg'),metadata={'Date':None})
    fig.savefig(F/(name+'.png'),dpi=190)
    plt.close(fig)

def compare():
    m=read('metrics')
    order=list(m[m.split=='test'].sort_values('ddr',ascending=False).policy)
    fig,axes=plt.subplots(1,2,figsize=(12.4,5.3))
    fig.subplots_adjust(left=.165,right=.98,bottom=.10,top=.88,wspace=.15)
    for j,(ax,k,t) in enumerate(zip(axes,['test','shift'],['Reference conditions','Stress conditions'])):
        z=m[m.split==k].set_index('policy')
        ax.set_title(t+'  /  %')
        for i,p in enumerate(order):
            a,b=z.loc[p,['ddr','pdr']]
            if p in ('stop','cdf1'):ax.axhspan(i-.47,i+.47,color=COLOR[p],alpha=.08,lw=0)
            ax.plot([a,b],[i,i],color='#829bad',lw=2)
            ax.plot(b,i,'o',ms=7,mfc='white',mec=INK,mew=1.6)
            ax.plot(a,i,'o',ms=8,color=COLOR.get(p,MUTE))
            ax.text(94,i,f'{a:5.2f}    {b:5.2f}',ha='right',va='center',fontsize=10.6,
                    fontweight='bold' if p in ('stop','cdf1') else 'normal',color=COLOR.get(p,INK))
        ax.set_xticks([30,40,50,60,70,80])
        ax.set_xlim(28,112);ax.set_ylim(len(order)-.4,-.65)
        for label in ax.texts:label.set_x(111)
        ax.text(111,-1.32,'DDR      PDR',ha='right',va='center',size=10,weight='bold')
        ax.set_yticks(range(len(order)),[NAMES[p] for p in order] if j==0 else ['']*len(order))
        ax.grid(axis='x')
    save(fig,'delivery')

def forest():
    d=read('bootstrap').query("metric=='ddr' & method=='cdf1'")
    labels=['stop','both','fixed','rdqn','gat','greedy','local','rule0','cdf0','rule1','once']
    fig,axes=plt.subplots(1,2,figsize=(12.4,4.95))
    fig.subplots_adjust(left=.162,right=.98,bottom=.115,top=.87,wspace=.15)
    for j,(ax,k,title) in enumerate(zip(axes,['test','shift'],['Reference','Stress'])):
        ax.set_title(title+'  /  DDR gain over comparator (pp)')
        ax.axvline(0,color=INK,lw=1)
        z=d[d.split==k].set_index('base')
        for i,p in enumerate(labels):
            r=z.loc[p]
            c=TEAL if r.adj_lo>0 else GOLD
            ax.plot([r.adj_lo,r.adj_hi],[i,i],lw=2.2,color=c)
            ax.plot(r.delta,i,'o',color=c,ms=7)
            ax.text(6.25,i,f'{r.delta:+.3f}',ha='right',va='center',color=c,weight='bold',size=11)
        ax.set_xticks(range(-1,6));ax.grid(axis='x')
        ax.set_xlim(-1.1,6.4);ax.set_ylim(len(labels)-.35,-.65)
        ax.set_yticks(range(len(labels)),[NAMES[p] for p in labels] if j==0 else ['']*len(labels))
    save(fig,'paired')

def deadlines():
    d=read('deadline')
    fig,axes=plt.subplots(1,2,figsize=(12.4,4.4))
    fig.subplots_adjust(left=.065,right=.98,top=.86,bottom=.24,wspace=.15)
    for j,(ax,k,t) in enumerate(zip(axes,['test','shift'],['Reference','Stress'])):
        ax.set_title(t+'  /  on-time delivery (%)')
        z=d[d.split==k].pivot(index='deadline',columns='policy',values='ddr')
        for p,marker in zip(['stop','fixed','cdf0','rule1','cdf1'],['s','v','^','D','o']):
            ax.plot(range(4),z[p],color=COLOR[p],marker=marker,label=NAMES[p],lw=2.2 if p=='cdf1' else 1.6,
                    linestyle='--' if p=='rule1' else '-',mfc='white' if p=='rule1' else COLOR[p],ms=8 if p=='rule1' else 5)
        ax.set_xticks(range(4),[str(v)+' ms' for v in z.index]);ax.grid()
        for i,val in enumerate(z.cdf1-z.stop):
            ax.text(i,z.cdf1.iloc[i]+1.2,f'{val:+.2f}',ha='center',color=TEAL,weight='bold',fontsize=10)
        ax.set_xlim(-.25,3.25);ax.set_ylim((63,85) if j==0 else (44,69))
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=5,loc='lower center',frameon=False)
    save(fig,'deadlines')

def resources():
    z=read('metrics').query("split=='test'").set_index('policy')
    names=['cdf1','rule1','cdf0','stop','fixed','gat','rdqn','local','greedy']
    fig,axes=plt.subplots(1,4,figsize=(12.4,4.1))
    fig.subplots_adjust(left=.16,right=.99,bottom=.12,top=.82,wspace=.23)
    for j,(ax,col,t,lo,hi) in enumerate(zip(axes,['delay_ms','p95_ms','success_hops','tx_per_ontime'],
         ['Mean delay / ms','p95 delay / ms','Hops / arrival','B / on-time'],[15.8,31,2.85,8600],[17.9,42,3.26,9600])):
        ax.set_title(t,fontsize=12.5)
        for i,p in enumerate(names):
            v=z.loc[p,col]; c=COLOR.get(p,MUTE)
            ax.plot([lo,v],[i,i],color=c,lw=2.1);ax.plot(v,i,'o',color=c,ms=6)
            label=f'{v:.2f}' if j%2==0 else f'{v:.0f}'
            ax.text(hi,i,label,ha='right',va='center',fontsize=10.5,color=c,weight='bold')
        ax.set_yticks(range(len(names)),[NAMES[p] for p in names] if j==0 else ['']*len(names))
        ax.set_xlim(lo,hi);ax.set_ylim(len(names)-.35,-.7);ax.grid(axis='x')
        ax.set_xticks([[16,16.5,17],[32,35,38],[2.9,3,3.1],[8700,9000,9300]][j])
    save(fig,'resources')

def robustness():
    x=read('cells')
    fig,axes=plt.subplots(1,2,figsize=(12.4,4.5))
    fig.subplots_adjust(left=.145,right=.985,bottom=.16,top=.84,wspace=.13)
    for j,(ax,k,t) in enumerate(zip(axes,['test','shift'],['Reference','Stress'])):
        df=x[x.split==k]
        cols=['population','generator','speed_mps','hello']
        z=df.groupby(cols+['policy']).ddr.mean().unstack()
        v=(z.cdf1-z.stop).unstack(['speed_mps','hello'])
        a=v.to_numpy()
        ax.set_title(t+'  /  DDR gain vs Stop only (pp)')
        ax.imshow(a,aspect='auto',cmap=mpl.colors.LinearSegmentedColormap.from_list('gain',[RED,'#f6f9fa',TEAL]),
                  norm=mpl.colors.TwoSlopeNorm(vmin=-3,vcenter=0,vmax=max(12,a.max())))
        for (i,h),n in np.ndenumerate(a):
            ax.text(h,i,f'{n:+.2f}',ha='center',va='center',color='white' if n>=7 or n< -1.8 else INK,weight='bold')
        ax.set_yticks(range(4),[f'{p.title()} {g}' for p,g in v.index] if j==0 else ['']*4)
        ax.set_xticks(range(4),[f'{s} m/s\n{h}% loss' for s,h in v.columns],fontsize=10)
    save(fig,'robustness')

def learning():
    logs=json.loads((OUT/'models/training.json').read_text())
    fig,axes=plt.subplots(1,3,figsize=(12.4,3.85))
    fig.subplots_adjust(left=.055,right=.98,bottom=.18,top=.8,wspace=.26)
    ax=axes[0];ax.set_title('Training objective')
    for b in (0,1):
        a=np.array([r['loss'] for r in logs if r['byte']==b]);c=COLOR['cdf'+str(b)]
        ax.fill_between(np.arange(1,26),a.min(0),a.max(0),color=c,alpha=.17)
        ax.plot(range(1,26),a.mean(0),lw=2,color=c,label=f'{b} B')
    ax.set_xlabel('Epoch');ax.set_xticks([1,5,10,15,20,25])
    ax=axes[1];ax.set_title('Development DDR (%)')
    z=read('development').set_index('policy')
    grid=[0.,.012,.04,.12,.35]
    for b in (0,1):
        ax.plot(range(5),[100*z.loc[f'cdf{b}_{w}','ddr'] for w in grid],'-o',color=COLOR['cdf'+str(b)],label=f'{b} B')
    ax.set_xticks(range(5),['0','.012','.04','.12','.35']);ax.set_xlabel('Rule weight, no margin')
    ax=axes[2];ax.set_title('Observed vs forecast')
    z=read('calibration')
    ax.plot([0,1],[0,1],ls=':',color=MUTE)
    for s,c,t in [('test',TEAL,'Reference'),('shift',RED,'Stress')]:
        d=z[z.split==s]
        ax.plot(d.prob,d.actual,'o-',lw=2,label=t,color=c,ms=4)
    ax.set_xlabel('Predicted on-time probability');ax.set_xlim(0,1);ax.set_ylim(0,1)
    for ax in axes:ax.grid();ax.legend(frameon=False,fontsize=10.5)
    save(fig,'learning')

def traces():
    from .policy import RadioWorld,Rule,CDF,load_model,evaluate
    from .train import rows
    model=load_model(OUT/'models/cdf_1_42.npz')
    worlds=list(rows('test'))
    fig,axes=plt.subplots(2,1,figsize=(12.4,4.9))
    fig.subplots_adjust(left=.146,right=.97,bottom=.12,top=.865,hspace=.9)
    records=[]
    for ax,idx,desc in zip(axes,[1584,2376],['A   /   Bottleneck B','B   /   Ordinary A']):
        ax.set_title(f'{desc}     ·     test index {idx}',fontsize=13)
        w=RadioWorld(worlds[idx])
        fn=w.transmit
        ax.axvline(25,ls='--',lw=1.8,color=INK)
        for j,pi,color in [(1,Rule(1),GOLD),(0,CDF(1,model,25,.35),TEAL)]:
            def tx(u,v,t,k):
                status=fn(u,v,t,k)
                records.append(dict(index=idx,policy='rule1' if j else 'cdf1',u=u,v=v,start_ms=t,attempt=k,status=status))
                lost=status!='ok'
                ax.barh(j,4.9,left=t,height=.68,color=RED if lost else color)
                ax.text(t+2.45,j,('× ' if lost else '')+f'{u}→{v}',ha='center',va='center',color='white',weight='bold',size=10.5)
                return status
            w.transmit=tx
            r=evaluate(w,pi)
            t=r['elapsed_ms']
            ax.text(t+.35,j,f'{t} ms',ha='left',va='center',weight='bold',size=11,color=INK)
        ax.set_yticks([0,1],['Echo-CDF 1 B','Echo rule 1 B'])
        ax.set_xticks(range(0,36,5));ax.set_xlim(0,35);ax.grid(axis='x')
    axes[1].set_xlabel('Time since injection (ms)')
    pd.DataFrame(records).to_csv(OUT/'example_attempts.csv',index=False)
    save(fig,'traces')

if __name__=='__main__':
    F.mkdir(exist_ok=True)
    for f in [compare,forest,deadlines,robustness,resources,learning,traces]:f()
