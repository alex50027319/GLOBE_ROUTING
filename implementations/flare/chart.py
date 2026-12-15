"""Compact Korean figure and self-contained local chart."""
import json
from pathlib import Path
from .prepare import OUT
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

def main():
    data=pd.read_csv(OUT/'metrics.csv').set_index(['policy','channel'])
    avg=pd.read_csv(OUT/'fixed.csv').set_index('policy')
    names=['Fast','MC-1 Short','Fast-R','AsymHop']
    codes=['fast','short','fr','learn']
    rows=[]
    for k,lab,unit in [('ddr8','8 ms 내 전달률','%'),('pdr','최종 전달률','%'),('tx_ms_per_packet','패킷당 송신시간',' ms'),('j_timely','정시 도착당 에너지',' J'),('increment_mj_timely','유휴 초과 에너지',' mJ')]:
        x=[[float((avg.loc[p] if ch=='both' else data.loc[p,ch])[k]) for p in codes] for ch in ['p10','p25','both']]
        rows.append(dict(key=k,lab=lab,unit=unit,x=x))
    html=(Path(__file__).with_name('chart.html')).read_text('utf8').replace('DATA_HERE',json.dumps(rows,ensure_ascii=False))
    (OUT/'comparison.html').write_bytes(html.encode())
    font=next((s for s in ['Malgun Gothic','Noto Sans CJK KR','NanumGothic'] if s in {f.name for f in fm.fontManager.ttflist}),None)
    if not font:return
    mpl.rcParams.update({'font.family':font,'axes.unicode_minus':False,'text.color':'#183554'})
    fig,axes=plt.subplots(1,2,figsize=(10,4.4))
    fig.subplots_adjust(left=.123,bottom=.22,right=.97,top=.72,wspace=.44)
    for i,(a,x) in enumerate(zip(axes,rows[0]['x'])):
        bar=a.barh(range(4),x,color=['#5c7494','#9bafbf','#d68a34','#00796b'],height=.60)
        a.set_yticks(range(4),names,fontsize=11)
        a.set_xlim(0,100);a.set_xticks(range(0,101,20));a.invert_yaxis()
        a.tick_params(length=0,pad=6,colors='#274360')
        a.set_axisbelow(True);a.grid(axis='x',color='#e3e9ef')
        a.spines[:].set_visible(False)
        a.bar_label(bar,labels=[f'{v:.2f}%' for v in x],padding=4,fontsize=10)
        a.set_title(f"고정 차단 {[10,25][i]}%     +{x[3]-x[0]:.2f}%p",loc='left',fontsize=13,fontweight='bold',color='#006b60')
    fig.text(.025,.905,'AsymHop  |  8 ms 안에 도착한 패킷 비율',fontsize=17,fontweight='bold')
    fig.text(.025,.047,'ns-3.46   ·   24대, 640개 지형, 조건·정책당 7,680개 주입   ·   증감은 Fast 대비   ·   Fast-R은 복구 조건을 맞춘 비교군',fontsize=10)
    fig.savefig(OUT/'figures'/'AsymHop-KR.png',dpi=200)
    plt.close(fig)
if __name__=='__main__': main()
