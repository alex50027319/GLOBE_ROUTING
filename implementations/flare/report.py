"""Korean technical companion to the three journal layouts."""
from pathlib import Path
import base64
import json
import pandas as pd
from playwright.sync_api import sync_playwright
import pymupdf
from .prepare import OUT
F=OUT/'figures'
NAME={'fast':'Fast','adaptive':'Adaptive','short':'MC-1 Short','learn':'AsymHop','cap':'Fast-3',
    'fr':'Fast-R','rule':'Rule','warm':'Warm','one':'One','sg':'SG-Local','sgplus':'SG-Recovery',
    'sgnow':'SG-Now','aodv':'AODV','olsr':'OLSR','evo':'Evo-A','evor':'Evo-A-R','geo':'Geo','geor':'Geo-R','mc':'AsymHop'}
fixed=pd.read_csv(OUT/'fixed.csv').set_index('policy')
m=pd.read_csv(OUT/'metrics.csv').set_index(['policy','channel'])
paired=pd.read_csv(OUT/'paired.csv').set_index(['policy','ref','channel','metric'])
def fmt(x): return f'{x:.3f}'
def cells(keys,cols):return [[NAME[k]]+[fmt(fixed.loc[k,c]) for c in cols] for k in keys]
def ci(a,b,ch='fixed'):
    r=paired.loc[(a,b,ch,'ddr8')]
    return [f'{r.estimate:+.3f}',f'[{r.lo:+.3f}, {r.hi:+.3f}]',f'{int(r.positive)} / {int(r.negative)} / {int(r.ties)}']
def img(key):
    data=base64.b64encode((F/(key+'.svg')).read_bytes()).decode()
    return f'<img alt="{key}" src="data:image/svg+xml;base64,{data}">'
def table(top,rows):
    h=''.join('<th>'+x+'</th>' for x in top)
    body=''
    for row in rows:
        cls='hi' if row[0] in ['AsymHop'] else ''
        body+=f'<tr class="{cls}">'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>'
    return f'<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'
def link(url,title):
    return f'<a href="{url}">{title}</a>'
pages=[]
def page(tag,title,body):
    pages.append(f'<section><header><b>GLOBE ROUTING</b><span>{tag}</span></header><h1>{title}</h1>{body}</section>')

def build():
    pages.clear()
    assert int(fixed.loc['learn','timely'])==11000 and int(fixed.loc['fast','timely'])==10613
    page('RESEARCH BRIEF     /     2026.12.15','AsymHop은 고정 비대칭 링크에서 Fast를 앞섰다',f"""
    <div class="sub">ASYMHOP　 /　 DEADLINE-AWARE UAV PACKET FORWARDING</div>
    <p class="lead">같은 비행 궤적과 전파 차단을 적용했을 때, 8 ms 안에 도착한 패킷은 15,360개 중 Fast가 10,613개, AsymHop이 11,000개였다. 차이는 <b>387개</b>다. 한편 복구 절차까지 맞추면 학습의 추가 효과는 불확실하다.</p>
    <div class="box"><div>고정 차단 10%<b>+1.45%p</b>보정 구간 +0.22 ~ +2.75</div><div>고정 차단 25%<b>+3.59%p</b>보정 구간 +1.88 ~ +5.49</div><div>패킷당 총 송신시간<b>+11.2%</b>4.705 → 5.231 ms</div></div>
    {img('delivery')}
    <p class="cap">그림 1. 각 차단 조건에서 정책당 640개 지형 × 12개 패킷을 주입했다. 왼쪽은 8 ms 안에 도착한 비율이고 오른쪽은 종료 전까지 한 번이라도 도착한 비율이다.</p>
    <h2>논문에서 주장할 수 있는 범위</h2>
    <p>두 차단 조건에서 기존 Fast 대비 개선을 확인했다. 기존 MC-1 Short 대비 차이도 +2.168%p였다. 그러나 복구 절차를 맞춘 Fast-R 대비 차이는 +0.749%p이고 95% 구간은 −0.078 ~ +1.634%p다. 재학습이 개선의 전부를 설명한다는 주장은 성립하지 않는다.</p>
    <div class="note"><b>권장안</b>　기한 내 전달이 우선인 병목형 네트워크에서는 AsymHop을 검토한다. 무선 채널 점유와 구현 비용이 더 중요하다면 Fast-R과 규칙 기반 Rule을 함께 검토한다. 모든 수치는 ns-3.46 시뮬레이션 결과다.</div>""")

    page('MODEL     /     01','무선 링크의 방향과 전달 기한을 함께 모델링한다',f"""
    <p class="lead">u가 v의 비콘을 받았다는 것은 v → u 방향의 증거다. u → v 데이터 전송 가능성과 ACK 반환 가능성을 따로 고려해야 한쪽 링크가 끊어진 상황을 설명할 수 있다.</p>
    <h2>동적 유향 그래프에서의 순차 의사결정</h2>
    <p>G(t) = (V, E(t))에서 V는 24대의 무선 노드이고, E(t)는 시각 t에 거리와 방향별 감쇠가 허용하는 잠재 링크다. 실제 성공은 매체 경합과 수신 상태에도 달려 있다. 한 패킷의 첫 도착시간 Tᵢ는 주입 이후의 경과시간이며 미도착이면 무한대로 둔다.</p>
    <div class="formula">DDR(d) = (1/M) Σᵢ 1[Tᵢ ≤ d]　　 d = 8 ms<br>π* ∈ arg max<sub>π</sub> E[DDR(8)]　　 H ≤ 16,　 B ≤ 3</div>
    <p>M은 전체 주입량이다. 전달 성공률 PDR은 종료 전 첫 도착을 세며 중복은 제외한다. 지연 p95는 도착한 패킷에서만 구한다. B는 복제된 각 경로가 사용하는 방송 횟수다. 숨은 수신자가 동시에 전송하면 네트워크 전체에서는 이 수를 초과할 수 있다.</p>
    <h2>관측이 제한된 상황에서 생기는 두 종류의 실패</h2>
    <div class="step"><b>수신 가능한 노드를 놓치는 경우</b><p>순방향은 열려 있어도 역방향 HELLO가 도착하지 않으면 송신자는 그 릴레이의 존재를 모른다. 데이터 자체를 방송하면 실제 수신자가 다음 전송을 결정할 수 있다.</p></div>
    <div class="step"><b>전달됐지만 ACK가 사라지는 경우</b><p>수신자는 이미 전송을 이어가고 송신자는 재시도한다. 첫 도착이 빨라질 수 있지만 중복 전송과 에너지 비용이 생긴다. 경쟁 패킷을 실제로 복호한 경우에만 대기하던 전달을 취소한다.</p></div>
    <h2>무엇을 최적화했는가</h2>
    <p>주어진 이동 궤적 위에서 패킷의 다음 행동을 결정한다. 비행 경로, 방문 순서, 탑재중량, 추진 에너지, 장애물 회피와 비행금지구역은 최적화 대상에서 제외했다. 기한 8 ms는 실험용 설계값이다. 실제 비행제어의 안전 기한으로 해석할 근거는 없다.</p>
    <div class="note">고정 25%는 각 유향 노드 쌍에 25% 확률로 전파 차단을 고정한다는 뜻이다. 거리 제한을 적용하기 전, 두 방향 중 한쪽만 막힐 확률은 2p(1−p) = 37.5%다.</div>""")

    page('ALGORITHM     /     02','세대별로 무엇을 예측하고 어떤 행동을 바꾸는가',f"""
    {table(['방식','판단 근거','바꿀 수 있는 행동'],[
        ['SwitchGLOBE','기본·예측 점수와 위험도','두 순위의 후보를 전환'],
        ['Fast','기존 지연 분포와 지리 점수','우선 후보 전달, 1회 방송 복구'],
        ['MC-1 Short','한 번의 행동 변경에 따른 보상','유니캐스트 2종, 방송 1회'],
        ['AsymHop','행동 간 보상 차이와 링크 증거','후보 변경, 단계별 방송·우회']])}
    <h2>SwitchGLOBE의 전환 원리</h2>
    <p>일반 분기는 21차원 후보 특징을 두 층으로 부호화해 이웃 평균과 결합하고 학습 잔차를 지리 점수에 더한다. 예측 분기는 진행량 g, 출구 존재 f, 주변 연결도 k, 거리 여유 m, 수명 l, 다음 구간 수명 o, 위험도 ρ를 조합한다. 아래 식에서 계수는 기존 단계별 학습 기록에서 읽는다.</p>
    <div class="formula">S<sub>P</sub> = a₀g + a₁f + a₂k + α(a₃m + a₄l + a₅ + a₆o − a₇ρ)<br>Δ = (m + l + o)<sub>P</sub> − (m + l + o)<sub>N</sub></div>
    <p>일반 후보 N에서 DROP 선호 또는 ρ<sub>N</sub> &gt; 0.05이면 예측 후보 P로 바꾼다. 후보가 다르고 Δ &gt; 0.10이면서 위험이 낮아져도 전환한다. 방향 차단이 지속되면 거리·속도에서 계산한 수명이 길어도 전달을 보장하지 못한다.</p>
    <h2>Echo-RL MC-1 Short의 세 구성 요소</h2>
    <div class="step"><b>Echo</b>　HELLO에 24비트 이웃 수신 기록을 실어 반대 방향에서 내 프레임을 들었는지 확인한다. 별도 1바이트에는 다음 노드 ID 5비트와 홉 수 3비트를 싣는다.</div>
    <div class="step"><b>MC-1</b>　동일한 ns-3 상태에서 한 번만 행동을 바꾸고 나머지는 기준 규칙으로 진행해 Monte Carlo 반환을 얻는다. 실행할 때는 매번 다시 선택할 수 있다.</div>
    <div class="step"><b>Short</b>　방송을 받은 후보의 경쟁 대기시간을 줄인다. 기존 설정은 방송 1회와 기본 행동 유지 여유 0.10이다. 새 방식은 수신자 선정 조건까지 바꿨다.</div>
    <div class="note">Fast는 프로젝트의 지연 분포 기반 비교 정책이다. 예전 실험명의 FastSwitchGLOBE와 구별해야 한다. 새 방식은 두 분기 간 전환 대신 서로 다른 세 가지 전송 행동의 가치를 비교한다.</div>""")

    page('ALGORITHM     /     03','AsymHop은 언제 릴레이 선택을 수신자에게 맡기는가',f"""
    {img('policy')}
    <h2>1. 송신자가 순위를 만들고 행동 후보를 제한한다</h2>
    <p>캐시의 위치를 등속으로 외삽한다. 상대 위치 x와 속도 w에 대해 ‖x + wL‖ = R의 이탈 시점 L을 구한다. R = 150 m, m = [1 − ‖x‖/R]₊, l = min(L/0.25 s, 1), g는 목적지까지 줄어든 거리(m)다. 기존 지리 점수의 핵심 항은 다음과 같다.</p>
    <div class="formula">z = 10.326g/480 + 0.096m + 0.178l − 8.890([0.04−m]₊ + [0.20−l]₊)</div>
    <p>다음 구간의 경로, 미방문 이웃, 최근 0.35초의 성공·실패와 비콘 나이도 반영한다. 도착지 직접 시도와 강제 복귀는 학습 판단을 생략한다. 경로가 없고 상호 수신이 확인되지 않거나 이미 시도한 경우 방송 복구를 기준 행동으로 고려한다.</p>
    <h2>2. 수신자가 남은 기회와 예상 진척도에 따라 대기한다</h2>
    <div class="formula">τᵤ = 90 + ⌊210(1 − clip(g/R, 0, 1))⌋ + 3u + c　 [μs]</div>
    <p>u는 노드 번호다. c는 목적지 반경 안이면 0, 유효 경로가 있으면 130, 나머지 전진 후보는 365, 우회 후보는 850이다. 대기 구간은 일부 겹친다. 추가 방송 여유가 있어야 경로 없는 원거리 후보도 최대 28 m까지 후퇴할 수 있다.</p>
    <div class="note"><b>구현 경계</b>　155 m 밖 비콘을 최근 1초 내 받은 경우에만 탐색 범위를 225 m로 넓힌다. 2초보다 오래된 정보와 방문 노드는 제외한다. 타이머는 무선 경합을 없애지 못한다.</div>""")

    page('LEARNING     /     04','한 번의 행동 변경으로 장기 전달 결과를 학습한다',f"""
    <p>같은 시뮬레이터 상태에서 우선 유니캐스트, 대안 유니캐스트, 방송 중 가능한 행동을 각각 실행한다. 45 ms까지 첫 도착 여부 Y, 8 ms 성공 H, 데이터 시도 N, 추가 도착 C를 기록한다. t는 성공 시 첫 지연(ms), 실패 시 보상식 안에서만 0이다.</p>
    <div class="formula">G = H + 0.30Y − 0.006N − 0.03C − 0.003 min(t, 12)<br>eₐ = Qθ(s,a) − Gₐ　　 ℒ = meanₐ [(eₐ − mean(e))² + 0.10eₐ²]</div>
    <p>평균 잔차를 빼면 같은 상태의 모든 행동에 공통인 오차가 사라진다. 절대 반환 오차도 10% 남겨 값의 기준을 유지한다. 고정 조건은 가중치 1, 변동 조건은 0.35다. 채널 유형은 입력에서 제외했다. 이 방식은 기준 정책의 한 번의 행동 변경을 평가하는 오프라인 정책 개선이다.</p>
    {img('learning')}
    <p class="cap">그림 3. 학습 및 내부 검증 손실과 개발 지형의 선택 점수. 학습 손실은 계속 줄지만 내부 검증 손실은 일찍 정체한다. 다섯 모델의 선택 epoch는 5, 7, 11, 5, 7이다.</p>
    <h2>훈련 자료와 실행 규칙</h2>
    <p>1,920개 모의실험에서 11,832개 상태와 34,195개 행동 반환을 수집했다. 상태 10,367개로 모든 층을 재학습하고 1,465개로 체크포인트를 골랐다. 학습률 0.00065의 AdamW, 배치 256, 최대 15 epoch를 적용했다. 내부 검증과 정책 설정용 개발 지형은 분리했다.</p>
    <p>입력은 우선 후보 91차원, 대안 21차원, 맥락 32차원이다. 144→64→48→3 네트워크 다섯 개의 출력을 평균한다. 가능한 대안이 규칙보다 0.04를 초과해 높을 때만 바꾼다. 시험 중 해당 판단의 18.35%가 바뀌었다.</p>
    <div class="note">후보 k개와 노드 n개에 대한 비트 검사 비용은 O(nk+n)이다. 적격 판단당 신경망 곱셈·누산은 62,160회다. 임베디드 연산시간과 전력은 측정하지 않았으며 최적해 보장은 없다.</div>""")

    page('EVALUATION     /     05','시험 지형 전체를 대응시켜 정책 차이를 추정했다',f"""
    {table(['구분','적용한 조건'],[
       ['학습','610000부터 640개 지형, 방송 한도 2·3과 채널 세 조건'],
       ['개발','620000부터 128개 지형, 한도 2개 × 개입 여유 4개'],
       ['시험','630000부터 640개 지형, 정책 선택과 학습에서 제외'],
       ['이동','480×480×80 m, 일반·병목 × A·B × 10·30 m/s'],
       ['무선','802.11a, 6 Mb/s, 16 dBm, 경로손실 지수 2.2, 반경 150 m'],
       ['트래픽','2.5초 준비 후 512 B를 60 ms마다 12개 주입, 3.5초에 종료'],
       ['제어','HELLO 35 B, 0.5초 ±10%, 데이터 헤더 35 B, 방송 추가 4 B'],
       ['전파 차단','고정 10%와 25%, 방향마다 추가 감쇠 200 dB, ACK·HELLO 포함']])}
    <h2>공통 환경과 다른 조건</h2>
    <p>한 지형에서는 궤적·출발지·목적지·전파 마스크·주입 시각을 일치시켰다. 행동이 달라지면 경합과 난수 소비 순서도 달라진다. 7개 정책에 채널 5종, 나머지 11개 정책에 고정 채널 2종을 적용했다. 총 36,480회 시험, 437,760회 주입이다. 외부 논문 설정의 추가 실험은 별도다.</p>
    <p>자체 방식은 주소와 초기 목적지 위치·속도를 알고 링크 계층에서 전달한다. AODV와 OLSR은 ns-3의 UDP/IP 및 주소 확인을 거친다. 자체 방식은 릴레이가 최대 세 번 유니캐스트를 시도한다. MAC 재시도 한도 설정은 자체 방식 1, 표준 방식 3이다.</p>
    <h2>개발 설정은 시험 전에 고정했다</h2>
    <p>점수는 DDR8(%) + 0.30 PDR(%) − 0.6 × 주입당 데이터 프레임 − 0.03 × 100개당 중복이다. 방송 3회와 변경 여유 0.04가 85.326점으로 선택됐다. 시험 결과를 본 뒤 Fast-3, Fast-R과 문헌 변형판을 진단 목적으로 추가했다. 내부 계획과 고정 해시를 저장했으며 외부 사전등록은 하지 않았다.</p>
    <h2>통계 단위는 개별 패킷보다 큰 지형이다</h2>
    <p>8개 층에서 지형 80개씩을 복원추출했다. 같은 지형의 정책·채널·패킷을 묶어 20,000회 반복했다. Fast와의 두 주 대조는 각각 97.5% 양측 백분위 구간으로 가족 오류율을 보정했다. 나머지 95% 구간은 탐색적이다.</p>
    <div class="note">학습 시드 5개는 배포 앙상블 한 개를 이룬다. 제시한 구간은 지형에 따른 변동을 나타내며, 새로 재학습할 때의 불확실성이나 지형 생성기의 변경 효과는 포함하지 않는다.</div>""")

    page('ATTRIBUTION     /     06','Fast와의 격차 중 얼마가 학습에서 왔는가',f"""
    {img('effects')}
    <p class="cap">그림 4. AsymHop의 8 ms 내 전달률에서 각 비교군을 뺀 값이다. 점은 평균, 수평선은 대응 재표집 구간이다. 맨 위 두 줄만 주 대조이며 아래는 두 차단 조건의 평균이다.</p>
    {table(['대조','차이(%p)','구간(%p)','지형 승 / 패 / 무'],
        [[lab,*ci(a,b,c)] for lab,a,b,c in [
        ('AsymHop − Fast 10%','learn','fast','p10'),('AsymHop − Fast 25%','learn','fast','p25'),
        ('AsymHop − Fast 평균','learn','fast','fixed'),('Fast-3 − Fast','cap','fast','fixed'),
        ('Fast-R − Fast-3','fr','cap','fixed'),('AsymHop − Fast-R','learn','fr','fixed'),
        ('AsymHop − Warm','learn','warm','fixed'),('AsymHop − Rule','learn','rule','fixed')]])}
    <h2>무엇을 바꾸었을 때 차이가 줄었는가</h2>
    <p>Fast의 순위는 유지하고 방송 한도만 세 번으로 늘리면 +0.339%p, 여기에 복구 조건과 수신자 타이머를 교체하면 +1.432%p다. 나머지 +0.749%p에는 순위와 학습 차이가 함께 들어 있다. 순서에 따라 달라질 수 있는 분해다.</p>
    <p>같은 구조에서 이전 학습 가중치를 쓴 Warm보다 새 가중치가 0.781%p 높았다. 학습 개입을 제거한 Rule과 비교하면 0.723%p 차이지만 구간이 0을 지난다. 두 결과는 서로 다른 질문에 답한다.</p>
    <div class="note">Fast와 Fast-R은 연구팀 내부 대조군이다. Fast-R은 Fast에 같은 복구 권한을 준 이번 추가 실험이다. 방송 횟수의 상한을 맞춰도 실제 송신시간은 동일해지지 않는다.</div>""")

    page('PREDECESSOR     /     07','SwitchGLOBE에 어떤 정보를 주느냐가 중요하다',f"""
    <p class="lead">기존 SwitchGLOBE와의 격차는 재구성한 모델의 관측 범위와 복구 권한에 따라 달라진다. 복구를 맞추면 MC-1 Short와의 차이는 1.26%p, AsymHop과는 3.43%p다.</p>
    {table(['방식','정시 전달(%)','PDR(%)','p95(ms)','중복/100개'],cells(['sg','sgplus','sgnow','short','learn'],['ddr8','pdr','p95_ms','dupes_per100']))}
    <h2>같은 패킷을 주입한 세 가지 진단 조건</h2>
    <p><b>SG-Local</b>　수신한 HELLO 목록과 경로 바이트로 다음 구간의 출구를 추정한다. 한 방향만 들린 이웃을 실제로 전송 가능한 이웃으로 오인할 수 있다.</p>
    <p><b>SG-Recovery</b>　같은 순위에 방송 복구와 목적지 직접 시도를 허용한다. 복구 방식이 전체 결과에 미치는 영향을 보려는 대조다.</p>
    <p><b>SG-Now</b>　현재 시뮬레이터의 위치와 방향별 연결 정보를 읽는다. 실제 분산 단말이 갖기 어려운 정보다. 복구 권한도 달라서 성능의 상한으로 쓸 수 없다.</p>
    {table(['정시 전달률 대조','차이(%p)','탐색적 95% 구간','지형 승 / 패 / 무'],
        [[NAME[a]+' − '+NAME[b],*ci(a,b)] for b in ['sg','sgplus','sgnow'] for a in ['short','learn']])}
    <h2>원본 결과와 비교할 수 있는 한계</h2>
    <p>원본 체크포인트를 확보하지 못해 5개 시드의 기존 라벨로 일반 분기를 다시 학습했다. 교사 분포 교차엔트로피에 최단경로 행동 0.75와 기록 행동 0.05의 손실을 더했다. 예측 계수는 Phase 11 표에서 복구했다. 새 환경에서는 큐 입력을 0으로 두고 3차원 무선 거리와 수평 좌표 특징을 썼다.</p>
    <div class="note">과거 SwitchGLOBE Exact 원자료의 5개 시드 평균은 연결 조건 PDR 91.161%, 홉 기한 전달률 83.764%, 성공 p95 6스텝이다. 여기에 사용된 기한과 분모가 달라 이번 8 ms 결과와 직접 차감하지 않았다.</div>""")

    page('COST     /     08','전달은 늘었고 무선 자원도 더 썼다',f"""
    {img('cost')}
    <p class="cap">그림 5. 왼쪽부터 주입 패킷당 모든 무선장치의 누적 송신시간, 100개당 중복 도착 수, 정시 도착당 유휴 초과 에너지다. 동시에 송신하는 무선장치의 시간은 각각 합산한다.</p>
    {table(['방식','정시 kb/s','평균 지연 ms','p95 ms','회당 J','정시당 J','초과 mJ'],
        cells(['fast','fr','short','rule','warm','learn'],['timely_kbps','delay_ms','p95_ms','joules','j_timely','increment_mj_timely']))}
    <h2>유휴 에너지를 빼면 왜 순서가 바뀌는가</h2>
    <div class="formula">E₀ = 24 × 3 V × 0.273 A × 3.5 s = 68.796 J<br>E<sub>gross</sub> = ΣE / ΣH　　 E<sub>extra</sub> = 1000 Σ(E − E₀) / ΣH</div>
    <p>각 실행의 전체 무선 에너지 E와 정시 도착 수 H를 각각 합산했다. 송신·수신·유휴 전류는 각각 380·313·273 mA다. 전체 소모량은 거의 같아도 도착 수가 늘면 성공당 부담이 줄어든다. 반면 유휴 소비를 뺀 추가 에너지는 7.063에서 7.302 mJ로 약 3.4% 늘었다.</p>
    <h2>지연과 복제 비용</h2>
    <p>Fast의 100개당 방송은 약 36회, AsymHop은 약 131회다. 조건부 p95 지연은 0.353 ms 늘어났다. 추가로 살린 느린 패킷도 포함하므로 같은 패킷이 모두 느려졌다고 해석할 수 없다.</p>
    <div class="note">에너지 절감 주장은 기준을 명시해야 한다. 무선장치 전체 기준 정시 도착당 에너지는 약 3.5% 낮아졌지만, 추진계와 컴퓨터 전력은 제외했다. 배터리 사용 시간 개선으로 환산하지 않았다.</div>""")

    page('ROBUSTNESS     /     09','병목 대형에서 이득이 컸고 무차단에서는 줄었다',f"""
    {img('strata')}
    <p class="cap">그림 6. 고정 차단 2종에서 AsymHop과 열별 비교군 사이의 정시 전달률 차이(%p). 행마다 서로 다른 80개 지형을 사용한다. 각 열의 녹색은 AsymHop이 높고 옅은 갈색은 낮음을 뜻한다.</p>
    {table(['추가 조건','Fast(%)','AsymHop(%)','차이(%p)','95% 구간(%p)'],
        [[label,fmt(m.loc[('fast',ch),'ddr8']),fmt(m.loc[('learn',ch),'ddr8']),*ci('learn','fast',ch)[:2]]
         for ch,label in [('clean','무차단'),('switch','400 ms마다 재차단'),('soft','25%에 10 dB 감쇠')]])}
    <h2>어떤 환경에서 이득이 발생하는가</h2>
    <p>병목 4개 층의 Fast 대비 차이는 +3.28 ~ +5.83%p였다. 일반 대형 4개 층은 −0.21 ~ +1.35%p로 훨씬 작았다. 차단이 없는 조건에서는 7,680개 중 정시 도착이 11개 줄었다. 시나리오별 발생 빈도가 바뀌면 전체 평균도 바뀐다.</p>
    <p>변동 조건은 400 ms마다 방향 차단을 다시 추첨한다. 감쇠 조건은 150 m 절단 대신 일부 방향에 10 dB를 추가한다. 이 결과는 제안 방식이 부드러운 감쇠와 전면 차단에서 같은 방식으로 작동한다는 증명으로 쓰기 어렵다.</p>
    <div class="note">추가 시험은 설계 단계에 없었던 탐색적 비교다. 더 큰 기체 수, 다른 이동 모델과 더 긴 트래픽으로 옮겼을 때의 결과는 뒤의 논문 설정별 시험에 분리해 기록했다.</div>""")

    page('PUBLISHED METHODS     /     10','외부 논문 기반 비교와 내부 대조군을 구분했다',f"""
    <p class="lead">24대 고정 차단 환경에서 Evo-QGeo를 참고한 구현은 복구 절차를 맞추자 격차가 12.47%p에서 4.70%p로 줄었다. 이 차이를 원 논문 미공개 구현에 대한 승률로 제시할 수는 없다.</p>
    {table(['구분·방식','정시 전달(%)','PDR(%)','p95 ms','송신 ms','정시당 J'],cells(['aodv','olsr','geo','geor','evo','evor','fast','fr','learn'],['ddr8','pdr','p95_ms','tx_ms_per_packet','j_timely']))}
    <h2>문헌과 코드 사이의 대응 관계</h2>
    <p><b>AODV와 OLSR</b>　ns-3 내장 프로토콜이다. 실제 IP 제어 절차가 있는 계층과 사전 주소가 주어진 방식을 비교하면 단기 세션에서 결과가 크게 벌어진다. 장기 흐름 결과는 다음 쪽과 함께 봐야 한다.</p>
    <p><b>Geo와 Geo-R</b>　GPSR의 지리적 전진 원리를 적용했다. 방문 노드를 제외하고 목적지까지의 거리가 가장 줄어드는 후보를 고른다. 평면 그래프의 경계 우회는 구현하지 않아 전체 GPSR의 결과로 표기하지 않는다.</p>
    <p><b>Evo-A와 Evo-A-R</b>　{link('https://www.mdpi.com/2504-446X/10/2/150','Xu 등, Drones 2026')}의 투영 거리, 예상 수명, 수신율 적응 평활과 Q 업데이트를 사용했다. 초기값은 링크 점수다. 다음 식에서 η는 0.5, γ는 0.8이다.</p>
    <div class="formula">Qᵢⱼ ← (1−η)Qᵢⱼ + η(rᵢⱼ + γVⱼ)　　 r ∈ {{−10, LS, +10}}</div>
    <p>실패·출구 단절은 −10, 목적지 확인은 +10, 일반 성공은 링크 점수 LS다. 종료 시 Vⱼ는 0이다. 최신 최대값 4 B를 HELLO에 추가했다. 비콘 순번 차이로 수신율을 추정하고, 기하학적 우회 영역을 출구 비트와 광고값으로 근사했다. 가중치 갱신과 탐색 여부도 달라진다.</p>
    <div class="note">Evo-A-R과 Geo-R은 같은 복구 절차를 적용했다. 비교군은 온라인으로 값을 갱신하고 AsymHop은 사전학습 가중치로 시작한다. 짧은 흐름의 학습 기회 차이에 주의해야 한다.</div>""")

    tr=pd.read_csv(OUT/'transfer.csv').set_index(['profile','policy'])
    def prof(which):
        return [[NAME[p],int(tr.loc[(which,p),'received']),*[f'{tr.loc[(which,p),k]:.2f}' for k in ['pdr','ddr8','mean_ms','p95_ms']]]
                for p in ['aodv','olsr','geo','geor','evo','evor','fast','fr','mc']]
    page('TRANSFER     /     11','Evo-QGeo 기본 조건에서는 최종 전달률이 비슷했다',f"""
    <p class="lead">800 m 정육면체, 40대, 반경 350 m, 최고 20 m/s의 조건이다. 고정 방향 차단을 제거했다. 각 방식에 10개 동일 궤적을 주고 1,500개를 주입했다. 학습 가중치는 바꾸지 않았다.</p>
    {table(['방식','성공 수','PDR(%)','정시(%)','평균 ms','p95 ms'],prof('xu'))}
    <h2>최종 성공 수와 빠른 성공 수는 어떻게 달라졌나</h2>
    <p>Evo-A 대비 PDR은 +2.53%p다. 복구를 맞춘 Evo-A-R보다 정시 도착은 63개 많았지만 최종 도착은 1개 적었다. 8 ms 정시 전달률 차이는 +4.20%p이며 10개 반복의 대응 재표집 95% 구간은 +0.20 ~ +11.20%p로 넓다. 이 구간은 탐색적으로 해석해야 한다.</p>
    <p>Fast-R과 비교해도 최종 도착은 1개 적고 정시 도착은 5개 많았다. 이 조건에서는 복구 절차가 있는 방식끼리 PDR을 비교해 학습의 우위를 주장하기 어렵다.</p>
    <h2>원문과 맞춘 설정 및 다르게 구현한 부분</h2>
    <p>{link('https://www.mdpi.com/2504-446X/10/2/150','Evo-QGeo 표 1과 5절')}을 참조했다. 120초, 802.11b, 3초 HELLO, 수신감도 −98 dBm, 페이로드 200 bit, 응용 부하 250 bit/s, 손실 지수 2, 음영 표준편차 2 dB, 레일리 계수 1을 적용했다. 원문과 같은 10회 반복이다.</p>
    <p>ns-3.46의 802.11b PHY는 1 Mb/s를 사용했다. 원문 384 kHz 대역폭은 그대로 구현하지 못했다. 3차원 무정지 RWP 속도 하한 1 m/s, 전력 16 dBm, 100 ms 단위 방향별 페이딩, 단일 흐름과 출발·도착 ID 구간은 구현 가정이다. 장기 실험에서는 주입할 때마다 목적지 위치와 속도를 갱신했다.</p>
    <div class="note">장기 시험용으로 64비트 방문·이웃 마스크와 2 B 경로 필드를 사용했다. 데이터 헤더 40 B, HELLO 41 B이며 Evo-A 계열은 45 B다. 저자 코드·원시 궤적·하드웨어 실험은 확보하지 못했다.</div>""")

    page('TRANSFER     /     12','QEHLR 설정에서는 1,500개가 모두 직접 도착했다',f"""
    <p class="lead">25대, 500 m 정육면체의 Friis 자유공간 모델에서 AsymHop은 중계 후보를 선택할 필요가 없었다. 100% PDR은 이 환경에서 학습 정책을 관찰할 기회가 없었다는 뜻이다.</p>
    {table(['방식','성공 수','PDR(%)','정시(%)','평균 ms','p95 ms'],prof('xue'))}
    <h2>원문에 명시된 조건</h2>
    <p>{link('https://www.mdpi.com/2504-446X/7/7/459','Xue 등, Drones 2023, 표 6')}의 5초 초기화, IEEE 802.11g 2.4 GHz, 20 dBm 송신, 안테나 송수신 이득 각 1 dB, −85 dBm 수신감도, Friis, 등속 전파 지연, IdealWifiManager, RWP와 13.9 m/s를 적용했다. 25대 모두 같은 이동 궤적을 정책별로 재사용했다.</p>
    <h2>직접 연결이 지배한 이유</h2>
    <p>공간 대각선은 약 866 m다. 거리 제한을 따로 추가하지 않고 870 m를 지리 탐색 반경으로 두었다. 모서리 사이 경로의 자유공간 손실을 계산하면 약 98.8 dB다. 이때 20 + 1 + 1 − 98.8 ≈ −76.8 dBm으로 설정 감도보다 높다. 실제 성공에는 전송률, 잡음과 경합도 영향을 준다.</p>
    <p>AsymHop의 시뮬레이션 로그에서 직접 1홉 성공은 1,500개, 학습 판단은 0개였다. 표준 프로토콜의 소수 실패와 지연 차이를 다중 홉 학습의 이점으로 해석하면 안 된다.</p>
    <h2>원문을 재현한 범위</h2>
    <p>원문은 ns-3.33이다. 여기서는 ns-3.46, 총 125초, 512 B, 0.8초 주기, 1초 HELLO와 고정 속도를 사용했다. 내장 AODV·OLSR은 UDP/IP를 사용하며 자체 전달은 28 B를 추가한 링크 계층 구현이다. 원문의 에너지 레벨 1과 실제 전력량의 변환도 불명확하다.</p>
    <div class="note">QEHLR 프로토콜 자체를 재현한 결과는 없다. 이 표는 논문의 무선·이동 설정에 옮겨간 정책들의 조건부 비교다. 같은 이유로 공개된 도표의 PDR과 차감하지 않았다.</div>""")

    avg=pd.read_csv(OUT/'sweep_mean.csv').pivot(index='policy',columns='metric',values='mean')
    def show(p):
        a=avg.loc[p]
        return [NAME[p], f'{a.pdr:.2f}',f'{a.ddr8:.2f}',f'{a.delay_ms:.3f}',f'{a.tx_ms:.2f}',f'{a.event_uj/1000:.3f}']
    page('SENSITIVITY     /     13','원 논문의 17개 환경을 같은 비중으로 비교했다',f"""
    {img('sweep_pdr')}
    <p class="cap">그림 7. 왼쪽 위부터 반경, 공간 한 변 길이, 기체 수, 최대 속도를 한 번에 하나씩 바꾼 PDR이다. 각 그림의 가운데 점은 같은 기본 조건이다. 그래프를 합칠 때 해당 조건을 한 번만 세었다.</p>
    <div class="compact">{table(['방식','PDR(%)','정시(%)','평균 ms','송신 ms','에너지 mJ'],
        [show(k) for k in ['geo','geor','evo','evor','fast','fr','rule','mc']])}</div>
    <p>각 구현에 17개 조건 × 10회 × 150개로 총 25,500개를 주입했다. AsymHop은 Evo-A-R보다 129개를 더 전달했고, 8 ms 내 도착은 1,181개 많았다. PDR은 최종 전달률이며 정시 기준 8 ms는 우리 실험에서 추가했다. 평균 지연은 각 실행의 도착 패킷 평균을 동일 가중치로 합쳤다.</p>
    <p>원문의 사건별 단가를 적용해 HELLO 송수신 각 2.1·0.26 μJ, 데이터 송수신 각 0.46·0.12 μJ를 누적한 회당 에너지다. 앞쪽의 무선 상태별 전력 모델과 단위·부담 범위가 달라 합산할 수 없다.</p>
    <div class="note">설정당 반복 횟수는 10회다. 반복 번호를 설정 전체에 걸쳐 함께 재표집했다. 총량이 많아도 25,500개를 서로 독립인 표본으로 해석할 수 없다.</div>""")
    lookup=pd.read_csv(OUT/'sweep_mean.csv').set_index(['policy','metric'])
    def gap(p,k):
        z=lookup.loc[(p,k)]
        return f'{z.difference:+.2f} [{z.lo:+.2f}, {z.hi:+.2f}]'
    page('SENSITIVITY     /     14','정시 전달과 최종 전달을 별도로 판정했다',f"""
    {img('sweep_ddr8')}
    <p class="cap">그림 8. 각 조건에서 8 ms까지 도착한 비율이다. 기준선이 높아 차이가 작아 보이는 영역은 차이와 대응 구간을 함께 확인해야 한다.</p>
    {table(['AsymHop − 비교군','PDR 차이와 구간(%p)','정시 전달 차이와 구간(%p)'],
      [[NAME[k],gap(k,'pdr'),gap(k,'ddr8')] for k in ['evo','evor','geo','geor','fast','fr','rule']])}
    <h2>해석할 때 확인할 세 가지 조건</h2>
    <p>Evo-A-R 대비 최종 전달률은 6개 설정에서 상승, 9개에서 동일, 2개에서 하락했다. 반경 250 m에서는 +4.20%p였지만 450 m에서는 차이가 없었다. 설정별 빈도가 달라지면 결론도 달라질 수 있다.</p>
    <div class="note">95% 구간이 0을 포함하면 차이의 방향을 확정하기 어렵다. 여러 보조 지표와 설정은 탐색적으로 분석했다. 원저자 소프트웨어의 성능을 직접 측정한 것으로 인용해서는 안 된다.</div>""")
    journals=json.loads((OUT/'journals.json').read_text(encoding='utf8'))
    page('PUBLICATION     /     15','AsymHop이라는 이름과 세 가지 투고 형식',f"""
    <p class="lead"><b>AsymHop</b>은 링크 비대칭을 뜻하는 asymmetry와 다음 홉 선택을 결합한 이름이다. 약칭에 학습 횟수와 타이머 설정을 담지 않아 실험 버전이 달라져도 사용할 수 있다.</p>
    <h2>명명과 선행 연구</h2>
    <p>{link('https://doi.org/10.1109/LCOMM.2017.2656879','QGeo')}는 학습과 지리 정보를, {link('https://doi.org/10.1016/j.comcom.2019.11.011','QMR')}은 다목적 라우팅을 짧은 이름에 담았다. {link('https://www.mdpi.com/2504-446X/9/7/489','Traj-Q-GPSR')}와 {link('https://www.mdpi.com/2504-446X/10/2/150','Evo-QGeo')}는 무엇을 더 예측하는지 드러낸다. AsymHop은 해결하려는 전송 문제를 앞세운다. 이 명칭은 연구용 제안이며 독점성이나 상표 검토를 뜻하지 않는다.</p>
    <p>수신자 경합 자체는 {link('https://doi.org/10.1016/S1570-8705(03)00038-6','CBF')}, 수신 다양성은 {link('https://doi.org/10.1145/1080091.1080108','ExOR')}, 행동을 바꾼 뒤의 결과 비교는 {link('https://doi.org/10.1007/s10994-008-5069-3','rollout policy iteration')}에 선례가 있다. 논문의 초점은 이 개념을 국소 관측으로 조합하고 동일 복구 예산의 대조군으로 이득을 분리하는 데 있다.</p>
    <h2>저널 선택의 근거</h2>
    {table(['OpenAlex 제목 검색','UAV 라우팅','FANET 중심','학습 포함'],
       [[k,*[q['groups'].get(k,0) for q in journals]]for k in ['Drones','IEEE Access','Sensors','Electronics','Applied Sciences']])}
    <p class="cap">2020.01.01~2026.12.15, article, 출판지별 묶음. 검색식 원문은 {link(journals[0]['url'],'넓은 조건')}, {link(journals[1]['url'],'FANET 중심')}, {link(journals[2]['url'],'학습 포함')}을 참조한다. 논문 제목 색인 기반의 후보군 비교이며 전 학술지의 절대 순위는 아니다.</p>
    <p>1순위는 {link('https://www.mdpi.com/journal/drones/instructions','Drones')}다. 항공망 라우팅과 가장 직접적으로 맞고 세 검색 중 두 조건에서 이 후보군의 건수가 가장 많았다. {link('https://ieeeaccess.ieee.org/authors/submission-guidelines/','IEEE Access')}는 기법 분해와 프로토콜 평가, {link('https://www.mdpi.com/journal/sensors/instructions','Sensors')}는 시간 제약 데이터 전달과 통신 에너지를 강조한다.</p>
    <h2>투고 전 남은 검증</h2>
    <p>동일 송신시간을 강제하는 다중 흐름과 실제 무선 로그에서 Rule·Fast-R과 다시 비교할 필요가 있다. 지연에는 모델 실행시간, 위치 갱신 비용과 센서 오차를 반영해야 한다. 비행 데이터로 검증한 결과는 없다.</p>
    <div class="note">세 원고는 같은 연구의 대체 투고본이다. 저자와 소속은 유지했다. 교신자·이메일·기여도·재원·이해상충과 최종 승인은 미확정이다. 한 투고처를 선택하고 저자 검토를 거쳐야 한다.</div>""")

def render():
    build()
    html=Path('implementations/echo_ns3/layout.html').read_text(encoding='utf8')
    html=html.replace('Echo-CDF Rescue | 비대칭 FANET의 ns-3 평가','AsymHop | 비대칭 FANET의 ns-3 강화학습')
    html=html.replace('</style>', '''section:nth-child(1) img{max-height:83mm;object-fit:contain}
        section img{max-height:95mm;object-fit:contain}
        .formula{font:600 10.5pt/1.68 'Cambria Math','Malgun Gothic',sans-serif;letter-spacing:0}
        section:nth-child(4) td:nth-child(2){text-align:right}
        section:nth-child(7) img{max-height:81mm}
        section:nth-child(7) td,section:nth-child(7) th{padding-top:3px;padding-bottom:3px}
        section:nth-child(8) td,section:nth-child(8) th{padding-top:4px;padding-bottom:4px}
        .compact td,.compact th{padding-top:3px;padding-bottom:3px}
        .box{display:flex;gap:8px;margin:14px 0}
        .box div{flex:1;background:#eef4f6;padding:11px 12px;font-size:9.8pt}
        .box b{font:700 19pt Arial;display:block;margin:3px 0}
        </style>''')
    blocks=[]
    for i,x in enumerate(pages,1):
        foot=f'<footer><span>FANET　 /　 ASYMHOP　　 ·　　 NS-3.46</span><b>{i:02d}　/　{len(pages)}</b></footer>'
        blocks.append(x.replace('</section>',foot+'</section>'))
    html=html.replace('{{body}}','\n'.join(blocks))
    path=OUT/'report.html'
    path.write_bytes(html.encode('utf8'))
    dest=Path('output/pdf/AsymHop-NS3.pdf')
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
