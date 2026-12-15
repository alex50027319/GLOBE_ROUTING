"""Offline HTML and A4 Korean PDF, using the same plots and numerical tables."""
from pathlib import Path
import base64
import pandas as pd
from playwright.sync_api import sync_playwright
import pymupdf
from .figures import F, NAME, CH
from .analyze import OUT, CHANNELS

m=pd.read_csv(OUT/'metrics.csv').set_index(['channel','policy'])
ci=pd.read_csv(OUT/'intervals.csv').set_index(['channel','reference','metric'])
groups=pd.read_csv(OUT/'populations.csv').set_index(['channel','policy','pop'])
labels=dict(zip(CHANNELS,['무차단','고정 10%','고정 25%','변동 25%','감쇠 10 dB']))
def v(ch,method,key='ddr8'):
    return m.at[(ch,method),key]
def val(ch,method='rescue',key='ddr8'):
    return f'{v(ch,method,key):.2f}'
def gap(ch,ref='redirect',key='ddr8_pp'):
    return f'{ci.at[(ch,ref,key),"difference"]:+.2f}'
def interval(ch,ref='redirect',key='ddr8_pp'):
    r=ci.loc[ch,ref,key]
    return f'[{r.low:+.2f}, {r.high:+.2f}]'
def trend(ch,key):
    return f'{val(ch,"redirect",key)} → {val(ch,"rescue",key)}'
def img(key):
    data=base64.b64encode((F/(key+'.svg')).read_bytes()).decode()
    return f'<img alt="{key}" src="data:image/svg+xml;base64,{data}">'
def table(top,rows):
    h=''.join('<th>'+x+'</th>' for x in top)
    body=''
    for row in rows:
        cls='hi' if row[0] in ['Rescue','고정 25%'] else ''
        body+=f'<tr class="{cls}">'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>'
    return f'<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'
def methods(ch):
    order=['expanded','mutual','redirect','guard','rescue','simple','late','noProbe','noMemory','aodv','olsr']
    if ch=='soft':order.append('wide')
    return table(['방법','8 ms %','25 ms %','PDR %','평균 ms','p95 ms','kbps','J/정시'],
        [[NAME[p]]+[val(ch,p,k) for k in ['ddr8','ddr25','pdr','delay_ms','p95_ms','goodput_kbps','j_timely']] for p in order])
def small(ch):
    return table(['방법','8 ms %','PDR %','첫 패킷 %','이후 11개 %','송신 ms/개','중복/100개'],
        [[NAME[p]]+[val(ch,p,k) for k in ['ddr8','pdr','first_ddr','later_ddr','tx_ms_per_packet','dupes_per100']]
            for p in ['redirect','rescue','aodv','olsr']])
def link(url,title):
    return f'<a href="{url}">{title}</a>'
pages=[]
def page(tag,title,body):
    pages.append(f'<section><header><b>GLOBE ROUTING</b><span>{tag}</span></header><h1>{title}</h1>{body}</section>')

def build():
    page('01  /  FINDINGS','비대칭 링크에서의 UAV 패킷 전달',f"""
    <div class="sub">Echo-CDF Rescue  ·  ns-3.46  ·  IEEE 802.11a  ·  2026.12.15</div>
    <p class="lead">고정 25% 방향 차단에서 8 ms 안에 도착한 비율이 <b>{val('p25','redirect')}%에서 {val('p25')}%</b>로 높아졌다. 방향이 400 ms마다 바뀔 때는 {gap('switch')}%p 개선됐으나, 중복과 송신시간이 늘었다.</p>
    {img('delivery')}
    <p class="cap">그림 1　모든 주입을 분모로 계산한 정시 전달률(DDR). 감쇠 실험은 거리 상한도 해제한 별도 조건이다.</p>
    {table(['방향 조건','Redirect %','Rescue %','차이 %p','구간 %p','평가'],
        [[labels[c],val(c,'redirect'),val(c),gap(c),interval(c),('충족' if ci.at[(c,'redirect','ddr8_pp'),'decision']=='met' else '미충족') if c!='soft' else '탐색'] for c in CHANNELS])}
    <p class="cap">4개 주 대조는 가족 신뢰수준 95% 보정. 무차단 기준은 −1%p 비열등성, 나머지 세 조건은 0%p 초과다. 감쇠 조건은 개별 95% 구간이다.</p>
    <div class="note"><b>권장안</b>　반경을 모를 때는 관측 거리에 맞춰 후보를 넓히는 Adaptive를 권한다. 별도 192개 지형의 감쇠 조건에서 Rescue 80.69%, Adaptive 94.66%였다. 12쪽에서 확인할 수 있다.</div>""")
    page('02  /  PROTOCOL','송신자가 모르는 이웃도 복구에 참여한다',"""
    <p class="lead">UAV가 상대의 HELLO를 들었다는 사실은 상대의 송신 방향이 열려 있다는 뜻이다. 내 데이터가 상대에게 도착할지, 돌아오는 ACK까지 받을지는 별도 문제다.</p>
    <h2>동적 방향 그래프에서의 다음 홉 선택</h2>
    <p>시간 t의 24개 노드를 V, 방향별 전파·간섭 조건을 반영한 링크를 E(t)로 둔다. 목표는 주입한 패킷이 기한 D = 8 ms 안에 도착할 확률을 높이는 것이다. 무선 에너지와 송신시간, 중복은 별도 비용으로 기록한다. 경로의 홉 수는 16 이하, 노드가 한 번의 전달을 처리할 때 최대 세 번 시도하며 경로별로 한 번 되돌아갈 수 있다. 제어 대상은 데이터 패킷이다. 기체의 비행 궤적은 외생 입력이다.</p>
    <h2>세 단계의 의사결정</h2>
    <div class="step"><b>1　수신 증거로 순위를 조정한다</b><p>이웃이 보낸 24비트 수신 목록에 자신이 있는지 확인한다. 최근 350 ms의 로컬 ACK·실패 기록과 광고된 경로를 더한다. 직접 도착이 가능해 보이면 공유한 목적지 주소로 시도할 수 있다. 전송 전에는 실제 방향 차단표를 조회하지 않는다.</p></div>
    <div class="step"><b>2　실패하면 후보를 바꾼다</b><p>첫 번째 실패 뒤에는 시도하지 않은 후보를 다시 평가한다. 두 번 실패하거나, 복귀할 수 없는 막다른 길이면 방송을 고려한다. 목적지가 아닌 후보에 유효한 경로 광고가 없고 전진량이 0 이하이거나 상호 수신 증거가 부족하면 더 일찍 방송한다. 직접 되돌아가는 중에는 방송하지 않는다.</p></div>
    <div class="step"><b>3　실제로 받은 노드가 중계를 결정한다</b><p>방송에 송신자의 추정 잔여 거리 4 B를 넣는다. 수신자는 최소 12 m 전진하거나 미방문 방향의 경로를 광고할 수 있어야 한다. 목적지가 멀면 다음 후보도 필요하다. 경로 정보와 전진량에 따라 120~1,885 μs 대기하며 다른 중계 프레임을 들으면 취소한다.</p></div>
    <div class="note"><b>중복 경계</b>　방송 사용 표시는 패킷 분기마다 한 번만 허용한다. ACK 유실과 서로 들리지 않는 중계기 때문에 전체 네트워크에서 한 번만 전송된다는 보장은 없다. 도착은 목적지의 패킷 ID별 최초 1회만 센다.</div>""")
    page('03  /  IMPLEMENTATION','기존 학습 점수와 새 복구 규칙',"""
    <h2>동결한 신경망과 전달 점수</h2>
    <p>기존 EchoEnergy의 학습 시드 42, 77, 123, 314, 2718에 해당하는 91→64→48→22 네트워크를 C++로 옮겼다. 출력은 5 ms 간격 20개 구간과 기한 초과·실패 질량이다. 다섯 기대 점수의 평균을 사용했다. 이번에는 추가 학습을 하지 않았다.</p>
    <div class="formula">S = mean[F̂(8 − t) + 0.25 P(delivery) − 0.002 E[min(K,20)]]<br>　　 + 0.35 g − 0.12 (d / 150)² + Δ</div>
    <p>t는 주입 후 경과 시간(ms), K는 1부터 시작하는 출력 구간 번호, g는 전진량·여유 거리·링크 수명·이웃 출구·광고 홉을 반영한 기존 점수다. d는 추정 이웃 거리(m)다. 8 ms 기한에서 누적 질량은 남은 시간이 5 ms 미만이면 0이고 그 이상이면 첫 구간만 쓴다. ns-3에서 확률이 보정됐다고 해석할 수 없다.</p>
    <h2>로컬 보정값 Δ</h2>
    <table><tr><th>조건</th><th>점수 변화</th></tr>
    <tr><td>최근 실패가 ACK보다 최신이고 350 ms 이내</td><td>−5.00</td></tr>
    <tr><td>상호 수신 미확인이고 최근 성공 증거도 없음</td><td>−2.60</td></tr>
    <tr><td>유효한 1 B 광고가 추정한 홉 수 h</td><td>+1.20 − 0.12 h</td></tr>
    <tr><td>목적지 HELLO가 보이나 1홉 광고는 미확인이고 추정 거리 ≤ 153 m</td><td>−1.35</td></tr>
    <tr><td>최근 성공이 실패보다 최신이고 350 ms 이내</td><td>+0.25</td></tr>
    <tr><td>이웃 정보의 경과 시간 a (초)</td><td>−0.25 a</td></tr></table>
    <h2>배포 가정과 복잡도</h2>
    <p>목적지 우선 규칙과 강제 복귀는 점수 계산보다 앞선다. 2초 이내 실제 수신한 위치를 등속 외삽하고, 1초 이내 수신 목록과 상호 확인된 1 B 광고를 사용한다. 광고는 홉 수 3비트와 다음 노드 5비트다. 이웃 k개, 노드 N개, 네트워크당 P개 가중치라면 기본 평가량은 O(N + kN + 5kP)이며 전역 최적 경로는 보장하지 않는다.</p>
    <div class="note">100 μs 중계 처리 지연은 실험 가정이다. 5개 모델의 실기체 추론 지연과 CPU 전력은 측정하지 않았다. 신경망 항을 뺀 대조군도 동일 처리 시간을 적용했다.</div>""")
    page('04  /  EXPERIMENT','동일한 이동 궤적과 방향별 채널',"""
    <p class="lead">ns-3.46의 YansWifiChannel과 AdhocWifiMac에서 HELLO, 데이터, ACK를 실제 프레임으로 시뮬레이션했다. 방향 손실은 간섭과 제어 프레임에도 적용된다.</p>
    <table><tr><th>항목</th><th>고정 조건</th></tr>
    <tr><td>이동</td><td>24대, 480 × 480 × 80 m, 50 ms 간격의 3차원 위치 보간</td></tr>
    <tr><td>표본</td><td>일반·병목 × A/B × 명목 10·30 m/s × 48개, 총 384개 지형</td></tr>
    <tr><td>Wi-Fi</td><td>802.11a, 6 Mbps OFDM, 16 dBm, 전파 지연 반영, 임의 접근</td></tr>
    <tr><td>전파</td><td>1 m에서 46.68 dB, 거리 지수 2.2, 기본 150 m 상한</td></tr>
    <tr><td>트래픽</td><td>2.5 s 예열 후 60 ms마다 512 B × 12개. 3.5 s에 관측 종료</td></tr>
    <tr><td>전용 프로토콜</td><td>평균 0.5 s HELLO, 35 B 본문, 데이터 헤더 35 B, 복구 시 4 B 추가</td></tr>
    <tr><td>MAC 실패</td><td>전용 방식은 MPDU 1회씩 최대 3회, 표준 스택은 FrameRetryLimit 3</td></tr>
    <tr><td>비교</td><td>5조건 × 11방법 × 384 = 21,120회, Wide 보완 384회 별도</td></tr></table>
    <h2>방향 비대칭의 생성</h2>
    <p>노드 순서쌍 552개에 독립 난수를 배정한다. 고정 10%와 25%는 같은 난수에 임계값을 달리 적용해 선택 방향에 200 dB를 추가한다. 25%는 방향 하나의 차단 확률이다. 독립 모형에서 한 쌍의 한쪽만 차단될 확률은 2 × 0.25 × 0.75 = 37.5%다. 무차단에서도 MAC 충돌과 이동은 존재한다.</p>
    <p>변동 조건은 400 ms마다 25% 마스크를 다시 뽑는다. 감쇠 조건은 고정 25%와 같은 방향에 10 dB만 추가하고 반경 상한을 없앤다. 실제 안테나 패턴, 도심 건물, 기상·난류의 경험적 분포를 추정한 채널은 아니다.</p>
    <h2>비교 경계</h2>
    <p>전용 계열은 L2 직접 전달과 MAC 주소 목록을 쓴다. 송신원은 2초 시점의 목적지 위치와 속도를 미리 보유하며 그 획득 비용은 빠져 있다. ns-3 AODV·OLSR은 IPv4/UDP와 ARP를 쓴다. OLSR은 HELLO 0.5초, TC 1초다. AODV는 첫 수요에 경로를 찾는다. 따라서 알고리즘 변화의 주 대조는 같은 전달 구조의 Redirect다.</p>""")
    page('05  /  PAIRED EVIDENCE','같은 지형에서 얼마나 더 도착했는가',f"""
    {img('paired')}
    <p class="cap">그림 2　왼쪽은 8 ms 이내, 오른쪽은 관측 종료까지의 전달률 차이다. 점은 평균, 선은 지형별 대응 재표집 구간이다. 왼쪽 첫 네 행은 98.75%씩, 나머지는 95%씩이다.</p>
    {table(['조건','Redirect PDR %','Rescue PDR %','차이 %p','95% 구간 %p','8 ms 승/패 지형'],
        [[labels[c],val(c,'redirect','pdr'),val(c,'rescue','pdr'),gap(c,key='pdr_pp'),interval(c,key='pdr_pp'),
          str(ci.at[(c,'redirect','ddr8_pp'),'win_keys'])+' / '+str(ci.at[(c,'redirect','ddr8_pp'),'loss_keys'])] for c in CHANNELS])}
    <h2>독립 단위는 지형 384개</h2>
    <p>같은 지형에서 방법별 12개 패킷의 성공 수를 먼저 집계했다. 동일 시드의 모든 방법과 방향 조건을 묶어 8개 층에서 각각 48개 지형을 복원 추출하고 10,000회 반복했다. 8 ms 전달률이 동일한 지형은 승패 표에서만 생략했다. 시작할 때 단절된 지형도 포함했다.</p>
    <div class="note">고정 25%에서 Rescue는 총 {int(v('p25','rescue','timely')):,}개, Redirect는 {int(v('p25','redirect','timely')):,}개가 8 ms 내 도착했다. 두 방법 모두 주입은 4,608개다. 개발 지형 32개는 제외했다. 구간은 동결한 앙상블과 이 생성기들의 조건부 불확실성만 반영한다.</div>""")

    page('06  /  BENCHMARKS','고정 차단에서의 11개 방법 비교',f"""
    <h2>방향별 차단 확률 25%</h2>
    {methods('p25')}
    <p class="cap">표 1　8 ms와 25 ms 열은 누적 전달률이다. PDR은 3.5초 종료까지 수신한 비율이다. 지연은 도착한 패킷에 한정한다. 실효 처리량은 1초 관측 창당 고유 수신 바이트를 사용했다. 에너지는 총 3.5초의 무선 소모를 8 ms 내 도착 수로 나눴다.</p>
    <h2>방향별 차단 확률 10%</h2>
    {methods('p10')}
    <p class="cap">표 2　Expanded는 미확인 이웃도 사용하고 Mutual은 상호 수신을 요구한다. Redirect는 미확인 이웃에서 실패하면 수신 증거가 있는 대안을 먼저 쓴다. Guard는 개선안에서 복구 방송만 제거했다. AODV와 OLSR은 ns-3 모듈이다.</p>""")
    page('07  /  LATENCY','도착 지연과 손실을 함께 본다',f"""
    {img('deadlines')}
    <p class="cap">그림 3　가로축은 기한의 로그 척도다. 세로축은 전체 주입 중 기한까지 도착한 누적 비율이다. 점선 기준은 8 ms다. 정책을 바꾸지 않고 같은 전송을 여러 기한으로 재채점했다.</p>
    <h2>변동 25%에서 시작 비용과 반복 전달</h2>
    {small('switch')}
    <p class="cap">표 3　첫 패킷과 이후 열은 각각 8 ms 내 도착 비율이다. 송신시간은 네트워크 전체 PHY 송신시간 합을 주입 수로 나눴다. 동시 송신이 중첩될 수 있다.</p>
    <div class="note">변동 조건의 성공 지연 p95는 {trend('switch','p95_ms')} ms로 바뀌었다. 복구에 성공한 긴 경로가 추가되면 성공 표본의 지연은 늘어날 수 있다. 이 때문에 누적 도착률을 주 지표로 사용했다.</div>""")
    page('08  /  RADIO ENERGY','무선 에너지와 정시 전달 비용',f"""
    {img('energy')}
    <p class="cap">그림 4　위는 전체 무선 에너지, 아래는 같은 시간 동안 전 기기가 대기했을 때의 기준선을 차감한 값이다. 두 그래프 모두 총합을 8 ms 내 고유 도착 수로 나눈다. 단위가 다르다.</p>
    <p>ns-3 WifiRadioEnergyModel에 3 V, 송신 380 mA, 수신 313 mA, 대기·CCA 273 mA를 지정했다. 24대가 3.5초간 대기하면 68.796 J다. 고정 25%에서 전체 에너지는 {v('p25','redirect','joules'):.4f} → {v('p25','rescue','joules'):.4f} J다. 정시 전달당 총비용 변화는 {gap('p25',key='j_timely_pct')}%이고 개별 95% 구간은 {interval('p25',key='j_timely_pct')}%다.</p>
    <div class="note"><b>해석의 한계</b>　정시 전달당 비용은 성공 수가 늘어도 낮아진다. 변동 조건의 대기 초과분은 정시 1개당 {trend('switch','increment_mj_timely')} mJ다. 이 수치는 CPU·기체 추진·목적지 위치 획득 비용을 제외한다. 이전 거리 기반 mJ 표와 직접 환산할 수 없다.</div>""")
    page('09  /  OVERHEAD','복구 전송의 이득과 중복 비용',f"""
    {img('traffic')}
    <p class="cap">그림 5　위는 주입당 512 B 이상 PHY 데이터 프레임 수다. 아래는 목적지가 이미 받은 ID를 다시 수신한 횟수다. 중간 노드의 모든 중복을 뜻하지 않는다.</p>
    {table(['Rescue','방송/100','경쟁/100','취소/100','중계/100','중복/100','송신 ms/개'],
        [[labels[c]]+[val(c,'rescue',k) for k in ['broadcasts_per100','contenders_per100','cancelled_per100','winners_per100','dupes_per100','tx_ms_per_packet']] for c in CHANNELS])}
    <p class="cap">표 4　중계는 수신자의 대기 타이머가 끝나 전달 절차를 시작한 횟수다. ACK가 사라지면 송신자는 이미 도착한 패킷도 다시 보낼 수 있다. 타이머가 서로 가깝거나 상대의 중계 신호를 듣지 못하면 취소가 작동하지 않는다.</p>
    <p>고정 25%에서는 주입당 네트워크 송신시간이 {trend('p25','tx_ms_per_packet')} ms, 변동 조건에서는 {trend('switch','tx_ms_per_packet')} ms다. 부하가 커지는 환경에서는 중계 경쟁을 더 엄격하게 제한할 필요가 있다.</p>""")
    page('10  /  ABLATION','개선에 기여한 구성은 무엇인가',f"""
    {img('ablation')}
    <p class="cap">그림 6　Rescue에서 각 대조군을 뺀 정시 전달률 차이(%p). 별은 적용 구간이 0을 제외함을 표시한다. 색은 ±12%p에서 포화된다. Redirect의 주 대조 외에는 탐색적 비교다.</p>
    {table(['제거·변경한 구성','고정 Δ %p','개별 95% 구간','변동 Δ %p','개별 95% 구간'],
        [[t,gap('p25',p),interval('p25',p),gap('switch',p),interval('switch',p)] for t,p in [
            ('복구 방송 제거','guard'),('늦은 방송만 허용','late'),('성공·실패 기억 제거','noMemory'),
            ('목적지 추정 시도 제거','noProbe'),('신경망 항 제거','simple')]])}
    <p>두 열 모두 차단 확률은 25%다. Guard와의 차이는 방송을 사용할 수 있게 한 효과를 보여 준다. No memory는 최근 전송 결과에 따른 점수 보정을 끈다. No probe는 목적지 HELLO 없이 위치만으로 시도하는 예외를 끈다. 신경망 제거군도 1 B 광고와 기존 수동 점수를 유지한다.</p>
    <p>변동 25%에서 최근 이력 보정을 제거하면 DDR은 {val('switch','noMemory')}%로 더 높다. 다만 주입당 송신시간은 {val('switch','rescue','tx_ms_per_packet')} → {val('switch','noMemory','tx_ms_per_packet')} ms, 중복은 100개당 {val('switch','rescue','dupes_per100')} → {val('switch','noMemory','dupes_per100')}개다. 전송량을 줄이려면 이력 보정을 유지하는 편이 유리하다.</p>
    <div class="note"><b>학습 기여 판정</b>　신경망 항의 독립적인 이득은 작다. 후보 전환과 복구 방식의 개선 전체를 강화학습 모델의 기여로 돌리기 어렵다. 5 ms 구간을 실제 링크의 지연 분포에 맞춰 다시 학습할 근거가 된다.</div>""")
    page('11  /  TRANSFER','지형과 무선 범위에 따라 달라지는 순위',f"""
    {img('population')}
    <p class="cap">그림 7　남색은 Redirect, 녹색은 Rescue다. 오른쪽 숫자는 정시 전달률 차이(%p)다. 일반 지형은 3D Random Waypoint와 군집 이동, 병목은 분기와 이동 중계기 시나리오다. 각 집단은 192개 지형이다.</p>
    <h2>거리 상한을 없애고 일부 방향에 10 dB를 추가한 조건</h2>
    {methods('soft')}
    <p class="cap">표 5　Wide는 Redirect의 후보 탐색 한도를 150 m에서 225 m로 확대한 진단용 변형이다. 고정 거리 기준이 남아 있는 기존 특징과 복귀 규칙은 유지했다. 유효 범위가 달라지면 이웃 선정만으로도 결과가 크게 변할 수 있다.</p>
    <div class="note">감쇠 조건에서 정시 전달률은 Wide {val('soft','wide')}%, Rescue {val('soft')}%, OLSR {val('soft','olsr')}%다. 이 조건은 거리 상한과 감쇠가 함께 달라져 고정 차단 결과를 그대로 일반화할 수 없다.</div>""")
    e=pd.read_csv(OUT/'extra_metrics.csv').set_index(['channel','policy'])
    ec=pd.read_csv(OUT/'extra_intervals.csv').set_index(['channel','reference','metric'])
    def series(p,k='ddr8'):
        return [f'{e.at[(c,p),k]:.2f}' for c in CHANNELS]
    def estimate(c,p):
        x=ec.loc[c,p,'ddr8_pp']
        return f'{x.difference:+.2f}%p [{x.low:+.2f}, {x.high:+.2f}]'
    page('12  /  FOLLOW-UP','관측한 통신 거리에 맞춰 후보를 늘리면',f"""
    <p class="lead">앞선 감쇠 실험에서 Wide가 앞섰다. 새 지형 192개에서 6개 방법을 추가로 비교했다. 후속 5,760회는 주 평가와 별도로 해석한다.</p>
    {img('adaptive')}
    <p class="cap">그림 8　각 조건과 방법당 2,304개 패킷. Adaptive는 최근 1초 내 현재 캐시에 남은 HELLO 중 수신 시 추정 거리가 155 m를 넘는 것이 있으면 그 노드에서만 후보를 225 m까지 허용하고 조기 방송을 보류한다. 두 번의 실패와 복귀 불가능한 막다른 길에서는 여전히 방송할 수 있다.</p>
    {table(['8 ms DDR %','무차단','고정 10%','고정 25%','변동 25%','감쇠 10 dB'],
         [[p.capitalize()]+series(p) for p in ['redirect','wide','rescue','adaptive','light','fast']])}
    <p>감쇠에서 Adaptive의 차이는 Rescue 대비 {estimate('soft','rescue')}, Wide 대비 {estimate('soft','wide')}다. 구간은 탐색적 대응 95%다. Light는 Adaptive의 신경망 점수를 끄고 Fast는 ACK·실패 이력 보정을 끈다.</p>
    <div class="note">후속 감쇠 조건에서 주입 100개당 중복은 Rescue {series('rescue','dupes_per100')[-1]}개, Adaptive {series('adaptive','dupes_per100')[-1]}개, Wide {series('wide','dupes_per100')[-1]}개다. 환산 거리에는 위치 오차가 없다고 가정했다. 실제 채널에서는 이 임계값을 재검증해야 한다.</div>""")
    page('13  /  SCOPE & SOURCES','논문에서 주장할 수 있는 범위',f"""
    <div class="note"><b>최종 권장안</b>　범위를 미리 모르는 환경에서는 Adaptive를 검증 후보로 둔다. 후속 평가의 150 m 상한 조건 4개에서는 Rescue와 정시 전달률이 같았다. 변동 환경에서 최대 전달률을 원하면 Fast가 60.94%로 Adaptive의 59.16%보다 높았지만, 주입 100개당 중복은 36.24개에서 55.95개로 늘었다. CPU 제약이 크면 신경망을 생략한 Light를 우선 비교할 만하다.</div>
    <h2>주장과 한계</h2>
    <p>실험의 핵심은 수신 방향을 근거로 후보를 제한하는 비용과, 수신자에게 복구 기회를 열어 주는 비용을 같은 MAC에서 비교한 것이다. 1 B 경로 광고에 기존 수신 목록과 로컬 전송 결과를 결합하고 복구할 때만 4 B를 더 보냈다. 별도 방송 프레임과 복수 중계로 드는 비용은 측정값에 포함했다.</p>
    <p>네이티브 스택의 결과에는 주소 해석과 경로 준비가 포함된다. 세션 길이가 짧고 목적지가 하나이며 배경 흐름이 없다. 실제 비행, 장시간 혼잡, 임베디드 전력, 충돌 회피·비행 제약, GNSS 오차, 건물 차폐, 실측 채널 통계는 검증 범위에 포함하지 않았다. 미관측 지형 키를 사용했으나 생성기 자체는 기존 연구와 공유한다.</p>
    <h2>다음 실험에서 먼저 확인할 것</h2>
    <p>① 변동 채널은 중계 대기시간을 MPDU 길이와 혼잡에 맞추고, 1·4·8개 흐름에서 중복과 기한 초과를 함께 제한한다. ② 장거리 수신 조건에 위치 오차를 더해 후보 범위 전환의 안정성을 검증한다. ③ 동일한 IPv4 전달 계층과 목적지 정보 비용, 충분한 경로 준비 시간을 부여한다. ④ 신경망은 1 ms 미만 구간까지 세분한 도착 분포로 다시 학습하고 규칙 단독 대비 이득을 새 지형에서 판정한다.</p>
    <h2>관련 연구와 구현 근거</h2>
    <p class="ref">{link('https://www.rfc-editor.org/rfc/rfc6130.html','RFC 6130 · NHDP')}　1홉·대칭 이웃 구분. {link('https://www.rfc-editor.org/rfc/rfc6551.html','RFC 6551 · ETX')}　전송·역방향 성공률과 비용의 관계. 이 실험에서 ETX를 직접 계산하지 않았다.</p>
    <p class="ref">{link('https://www.sciencedirect.com/science/article/abs/pii/S1570870503000386','Füßler et al. · Contention-based forwarding (2003)')} 및 {link('https://www.cs.cmu.edu/~dga/15-849/papers/biswas-exor2005.pdf','Biswas & Morris · ExOR (2005)')}　수신자 경쟁과 기회적 전달은 기존 연구가 있는 방식이다.</p>
    <p class="ref">{link('https://doi.org/10.4218/etrij.2024-0298','QLR-FANET (2025)')}　링크 계층 재전송 피드백. {link('https://www.mdpi.com/2504-446X/10/2/145','Drones 10(2), 145 (2026)')}　이동 특성과 PDR·지연·처리량·부하 비교. 외부 논문 수치는 본 실험의 순위에 넣지 않았다.</p>
    <p class="ref">{link('https://www2.nsnam.org/docs/models/html/wifi-design.html','ns-3 Wi-Fi Design')}　AckedMpdu, DroppedMpdu, PHY 송신 추적. {link('https://www2.nsnam.org/docs/models/html/energy.html','Energy Framework')}　Wi-Fi 상태별 전류와 누적 에너지. 실행 환경은 Ubuntu 26.04, ns-3.46, g++ 15.2.0이다.</p>
    <div class="note">재현 자료는 저장소의 review/EchoNS3에 있다. PLAN.md, 지형 키·해시, 모든 패킷의 최초 도착 시각, 집계표, 보정 구간과 그림을 함께 제공한다.</div>""")

def render():
    build()
    html=Path(__file__).with_name('layout.html').read_text(encoding='utf8')
    blocks=[]
    for i,x in enumerate(pages,1):
        foot=f'<footer><span>FANET　 /　 ECHO-CDF RESCUE　　 ·　　 NS-3.46</span><b>{i:02d}　/　{len(pages)}</b></footer>'
        blocks.append(x.replace('</section>',foot+'</section>'))
    html=html.replace('{{body}}','\n'.join(blocks))
    path=OUT/'report.html'
    path.write_bytes(html.encode('utf8'))
    dest=Path('output/pdf/EchoCDF-NS3.pdf')
    dest.parent.mkdir(exist_ok=True,parents=True)
    with sync_playwright() as pw:
        try:browser=pw.chromium.launch(channel='chrome')
        except Exception:browser=pw.chromium.launch()
        tab=browser.new_page()
        tab.goto(path.resolve().as_uri(),wait_until='load')
        tab.emulate_media(media='print')
        tab.evaluate('document.fonts.ready')
        assert tab.evaluate('Array.from(document.images).every(x=>x.complete && x.naturalHeight>0)')
        gaps=tab.locator('section').evaluate_all("""all=>all.map(x=>{
            const f=x.querySelector('footer')
            return Math.floor(f.getBoundingClientRect().top-f.previousElementSibling.getBoundingClientRect().bottom)
        })""")
        print('Footer clearance',gaps)
        tab.pdf(path=str(dest),prefer_css_page_size=True,print_background=True)
        browser.close()
    with pymupdf.open(dest) as pdf:
        print(len(pdf),'pages',sum(len(p.get_links()) for p in pdf),'links')
        assert len(pdf)==len(pages) and all(len(p.get_text())>140 for p in pdf)
        assert '비대칭' in pdf[0].get_text()
    assert min(gaps)>4
if __name__=='__main__':render()
