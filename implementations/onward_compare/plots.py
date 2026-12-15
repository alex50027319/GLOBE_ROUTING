"""Vector and print-ready figures. Keeps the legacy 2D study on its own page."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.lines import Line2D
from .shared import POLICIES,NAMES,D,EXTERNAL

NAVY='#102b44'; MUTE='#526776'; GREEN='#007c6b'; GOLD='#b45417'; BLUE='#326aab'
base=['local','fixed','greedy','evo','rdqn','gat','first','risk','stop','both']
plotmain=['local','fixed','evo','rdqn','gat','both']
colors=dict(zip(base,[NAVY,'#8351aa','#58758c',GOLD,BLUE,'#947535','#687b91','#548995','#2d7b99',GREEN]))
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.labelcolor':MUTE,
    'xtick.color':MUTE,'ytick.color':NAVY,'text.color':NAVY,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlesize':13,'pdf.fonttype':42,
    'svg.fonttype':'none','axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0})
def start(i,heading,desc,device):
    f=plt.figure(figsize=(13.6,7.8),facecolor='white')
    f.text(.047,.943,'FANET    /    '+device.upper(),color=GREEN,fontsize=10,weight='bold')
    f.text(.953,.943,f'{i:02d}    /    06',color=MUTE,ha='right',fontsize=10)
    f.text(.046,.871,heading,fontsize=21,weight='bold')
    f.text(.047,.827,desc,color=MUTE,fontsize=11.2)
    f.add_artist(Line2D([.047,.953],[.089,.089],transform=f.transFigure,color='#cedde4',lw=.8))
    return f

def finish(f,folder,name,pdf,note):
    f.text(.047,.049,note,fontsize=9.6,color=MUTE,linespacing=1.4,va='center')
    pdf.savefig(f)
    for ext in ['png','svg','pdf']:
        f.savefig(folder/(name+'.'+ext),dpi=190,facecolor='white')
    plt.close(f)

def grid(ax,axis='x'):
    ax.grid(axis=axis,color='#e2eaed',lw=.85)
def labels(ax,order):
    ax.set_yticks(range(len(order)),[NAMES[x] for x in order])
    for tick,k in zip(ax.get_yticklabels(),order):
        if k=='both':tick.set_color(GREEN);tick.set_weight('bold')

def chart1(folder,pdf,dev,overall,paired):
    f=start(1,'Which policies deliver before the deadline?',
        '1,600 held-out topologies  ·  2 HELLO loss levels  ·  4 deadlines  ·  all policies share one backtrack',dev)
    a=f.add_axes([.171,.182,.326,.535]); b=f.add_axes([.584,.182,.363,.535])
    order=overall.sort_values('ddr',ascending=False).index.tolist()
    s=paired.query('population=="all" and deadline==0').set_index('reference')
    a.set_title('Mean on-time delivery (%)',pad=18)
    b.set_title('Stop + risk minus each policy (pp)',pad=18)
    b.axvline(0,c=NAVY,lw=1,ls='--')
    for ax in (a,b):
        ax.set_ylim(9.55,-.55);grid(ax)
        for i in range(0,10,2):ax.axhspan(i-.49,i+.49,color='#f4f8fa',zorder=-5)
    labels(a,order); b.set_yticks([])
    for i,k in enumerate(order):
        val=overall.loc[k,'ddr']
        a.barh(i,val,height=.46,color=colors[k])
        a.text(val+1.35,i,f'{val:.3f}',va='center',fontsize=10,weight='bold')
        if k=='both':
            b.text(.985,i,'reference',transform=b.get_yaxis_transform(),ha='right',va='center',color=GREEN)
            continue
        r=s.loc[k]; eff=r.delta_pp
        col=GREEN if r.lo>0 else GOLD if r.hi<0 else MUTE
        if abs(eff)>5:
            b.text(.98,i,f'Outside scale    {eff:+.2f}   [{r.lo:.2f}, {r.hi:.2f}]  →',
                   va='center',ha='right',transform=b.get_yaxis_transform(),color=col,weight='bold')
            continue
        b.plot([r.lo,r.hi],[i,i],color=col,lw=2.7,solid_capstyle='round')
        b.plot(eff,i,'o',color=col,ms=6,mec='white',mew=.7)
        b.annotate(f'{eff:+.3f}' if abs(eff)>.0001 else '0.000',(r.hi,i),xytext=(7,0),textcoords='offset points',va='center',fontsize=10,color=col)
    a.set_xlim(0,100);a.set_xticks(range(0,101,20))
    near=s[s.delta_pp.abs()<=5]
    width=max(1.5,near.hi.max()-min(near.lo.min(),0))
    b.set_xlim(min(near.lo.min(),0)-width*.08,max(0,near.hi.max())+width*.22)
    finish(f,folder,'01_paired_delivery',pdf,
      'Intervals are pointwise 95% paired bootstrap estimates over topology keys. Positive values favor Stop + risk. Equal weighting across deadlines.\n* Simulator adaptation.  † Architecture control. Training seeds are averaged within each topology. All rates use all injected packets.')

def chart2(folder,pdf,dev,deadline):
    f=start(2,'Short deadlines change the ranking',
        'On-time delivery across four end-to-end budgets  ·  800 topologies per population  ·  both HELLO loss levels',dev)
    handles=[]
    for i,(pop,label) in enumerate([('bottleneck','Bottleneck'),('ordinary','Ordinary mobility')]):
        ax=f.add_axes([.09+.46*i,.25,.383,.46])
        t=deadline.query('population==@pop').pivot(index='deadline',columns='policy',values='ddr')
        ax.set_title(label,pad=14);grid(ax,'y')
        for j,k in enumerate(plotmain):
            l,=ax.plot(range(4),t[k],color=colors[k],marker=['s','^','P','v','X','o'][j],
                markersize=6.6,markerfacecolor='white' if k!='both' else GREEN,
                markeredgewidth=1.6,ls=['--','-.',':','--','-.','-'][j],lw=2.6 if k=='both' else 1.75,
                label=NAMES[k])
            if i==0:handles.append(l)
        ax.set_xticks(range(4),[str(d)+' ms' for d in D])
        ax.set_ylim(max(0,5*np.floor((t[plotmain].min().min()-4)/5)),min(100,5*np.ceil((t[plotmain].max().max()+4)/5)))
        ax.set_ylabel('On-time delivery (%)')
        ax.tick_params(pad=6)
    f.legend(handles=handles,loc='lower center',ncol=6,frameon=False,bbox_to_anchor=(.5,.117),fontsize=10)
    finish(f,folder,'02_deadlines',pdf,'The x-axis shows discrete deadline settings. The same topology is reused at all deadlines. Panels use different vertical ranges.\nDeadline-blind policies use the same route at every deadline. Stop + risk selects a separate output head before transmission.')

def heat(ax,t,colormap,norm,fmt):
    ax.imshow(t.to_numpy(),aspect='auto',cmap=colormap,norm=norm)
    ax.set_xticks(range(len(t.columns)),t.columns)
    ax.set_yticks(range(len(t)),t.index)
    ax.tick_params(pad=8)
    for i,row in enumerate(t.to_numpy()):
        for j,v in enumerate(row):
            rgba=colormap(norm(v))
            color='white' if (.299*rgba[0]+.587*rgba[1]+.114*rgba[2])<.57 else NAVY
            ax.text(j,i,format(v,fmt),ha='center',va='center',color=color,fontsize=10)

def chart3(folder,pdf,dev,overall):
    f=start(3,'Delivery, delay and the cost of a successful packet',
        'Full evaluation mix  ·  the data plane uses 5 ms per attempt  ·  signaling bytes included in the cost proxy',dev)
    t=overall.loc[base].copy()
    cols=['pdr','connected_pdr','ddr','p95_ms','mean_tx_B','bytes_per_deadline_delivery','no_exit']
    heads=['PDR\n%','Connected\nPDR %','On time\n%','p95 delay\nms','Sent\nkB / input','Sent\nkB / on time','No exit\n%']
    ax=f.add_axes([.046,.154,.908,.592]); ax.axis('off')
    vals=[]
    for k in base:
        a=t.loc[k]
        vals.append([NAMES[k]]+[f'{a[q]/(1000 if q in ("mean_tx_B","bytes_per_deadline_delivery") else 1):.2f}' for q in cols])
    tab=ax.table(cellText=vals,colLabels=['Policy']+heads,cellLoc='center',colLoc='center',loc='center',
                 colWidths=[.19,.09,.125,.103,.106,.13,.142,.11],bbox=[0,0,1,1])
    tab.auto_set_font_size(False);tab.set_fontsize(11)
    for (i,j),c in tab.get_celld().items():
        c.set_linewidth(.7);c.set_edgecolor('white')
        if i==0:c.set_facecolor(NAVY);c.set_text_props(color='white',weight='bold',fontsize=10.5);c.set_height(c.get_height()*1.45)
        else:
            c.set_facecolor('#e1f4ee' if i==10 else ('#f1f5f8' if i%2 else '#fbfcfd'))
            if i==10:c.set_text_props(weight='bold',color=GREEN)
            if j==0:c.set_text_props(ha='left')
    finish(f,folder,'03_delay_cost',pdf,'p95 is conditional on successful delivery. Missing packets remain failures in PDR and on-time delivery. kB = 1,000 B.\nFixed data frames exclude any extra state serialization. The CSV reports an additional 256 B/attempt sensitivity for the temporal comparator.')

def chart4(folder,pdf,dev,deadline,overall):
    f=start(4,'Does waiting to intervene help?',
        'Ablation of the continuation value and the no-exit risk filter  ·  shared action-value model and recovery budget',dev)
    ax=f.add_axes([.174,.219,.457,.472]);b=f.add_axes([.715,.219,.222,.472])
    labels=['B / 25','B / 35','B / 50','B / 100','O / 25','O / 35','O / 50','O / 100']
    z=deadline.pivot(index=['population','deadline'],columns='policy',values='ddr')
    arms=['local','fixed','first','risk','stop','both']
    tab=z[arms].sub(z.local,axis=0).T
    tab.index=[NAMES[k] for k in arms];tab.columns=labels
    m=max(.15,abs(tab.to_numpy()).max())
    cm=LinearSegmentedColormap.from_list('gain',['#ab4626','#f4f7f8','#007664'])
    heat(ax,tab,cm,TwoSlopeNorm(0,-m,m),'+.2f')
    ax.set_title('On-time delivery vs Local + R (pp)',pad=17)
    b.set_title('Override rate (%)',pad=17)
    b.set_ylim(len(arms)-.5,-.5);b.set_yticks([]);grid(b)
    for i,k in enumerate(arms):
        rate=overall.loc[k,'intervention']
        if np.isnan(rate):b.text(.1,i,'n/a',va='center',color=MUTE);continue
        b.barh(i,rate,color=colors[k],height=.46)
        b.text(rate+.28,i,f'{rate:.2f}',va='center')
    b.set_xlim(0,overall.intervention.max()*1.37)
    finish(f,folder,'04_ablation',pdf,'B = bottleneck, O = ordinary. Column numbers are deadlines in ms. Positive differences favor the row policy.\nFirst gain changes the next hop at most once. Stop adds a continuation threshold. Risk adds a screen for increased no-exit probability.')

def diagnostic(folder,pdf,dev):
    df=pd.read_csv(folder.parent/'evo_diagnostic_summary.csv')
    f=start(5,'Why does the Evo-QGeo adaptation lag?',
        'Diagnostic only  ·  same topology, same Q table  ·  vary the weight on the learned term relative to the link score',dev)
    for j,(key,title) in enumerate([('ddr','On-time delivery (%)'),('no_exit','Route exhausted (%)')]):
        ax=f.add_axes([.087+.465*j,.255,.382,.45])
        ax.set_title(title,pad=14);grid(ax,'y')
        ax.set_ylim(0,100)
        for i,(pop,label,color) in enumerate([('ordinary','Ordinary',BLUE),('bottleneck','Bottleneck',GOLD)]):
            vals=df[df.population==pop].sort_values('alpha')[key].values
            bars=ax.bar(np.arange(3)+(i-.5)*.35,vals,width=.32,label=label,color=color)
            ax.bar_label(bars,fmt='%.2f',padding=4,fontsize=10,color=color)
        ax.set_xticks(np.arange(3),['Link score only','Score + 0.1 Q','Score + Q'])
        ax.tick_params(pad=7)
    f.legend(*ax.get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.5,.122),frameon=False)
    finish(f,folder,'05_evo_sensitivity',pdf,
       'Post-hoc test on the same evaluation set. The zero-Q rule is deterministic. Q variants average five training seeds.\nThe effect is specific to the shared 3D adaptation and its reward, state and action mapping. It is not a measurement of the original protocol.')

def history(folder,pdf):
    raw=Path('paper/diswitch_ieee_access/tables/statistics_by_scenario.csv')
    tab=pd.read_csv(raw)
    z=tab[tab.metric=='overall_pdr'].pivot(index='scenario',columns='method',values='mean')*100
    assert z.shape==(14,8)
    z=z.loc[tab.scenario.unique(),z.mean().sort_values(ascending=False).index]
    z.to_csv(folder.parent/'legacy_14_scenarios.csv')
    z.columns=[x.replace(' (Adapted)','*').replace('Greedy Geographic','Greedy').replace('Fast-DiSwitch','Fast-DS').replace('GAT-GRU-DDQN','GAT-GRU') for x in z]
    z.index=z.index.str.replace('_',' ')
    f=start(6,'Reference only   /   IEEE Access manuscript',
        'Archived 2D Lite-GLOBE study  ·  14 scenarios  ·  8 methods  ·  separate from the new 3D benchmark','archive    /    separate simulator')
    ax=f.add_axes([.261,.171,.69,.565])
    cm=LinearSegmentedColormap.from_list('pdr',['#f7ede4','#edcf89','#99cdca','#084b61'])
    heat(ax,z,cm,mpl.colors.Normalize(0,100),'.1f')
    ax.set_title('Overall packet delivery ratio (%)',pad=14)
    finish(f,folder,'06_archived_paper',pdf,'Source: paper/diswitch_ieee_access/tables/statistics_by_scenario.csv. Values are archived scenario means. * Adapted.\nThis figure contains no new runs. Differences from the previous pages cannot be attributed to the routing algorithms alone.')

def main(out):
    folder=out/'figures';folder.mkdir(exist_ok=True)
    overall=pd.read_csv(out/'overall.csv').set_index('policy')
    deadline=pd.read_csv(out/'by_deadline.csv')
    paired=pd.read_csv(out/'paired.csv')
    dev='Colab A100 + CPU' if (out/'runtime.json').exists() else 'Local CPU'
    with PdfPages(out/'comparison.pdf') as pdf:
        chart1(folder,pdf,dev,overall,paired);chart2(folder,pdf,dev,deadline)
        chart3(folder,pdf,dev,overall);chart4(folder,pdf,dev,deadline,overall)
        diagnostic(folder,pdf,dev);history(folder,pdf)
if __name__=='__main__':main(Path(sys.argv[1]))
