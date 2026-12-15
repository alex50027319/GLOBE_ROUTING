"""Korean A4 report and standalone HTML. Run after analyze and figures."""
from pathlib import Path
import base64
import pandas as pd
from playwright.sync_api import sync_playwright
import pymupdf
from .figures import F, NAME
from .prepare import OUT

NAME=dict(NAME,short='MC-1 Short',rapid='Light Short')
CH={'clean':'무차단','p10':'고정 10%','p25':'고정 25%','switch':'변동 25%','soft':'감쇠 10 dB'}
metrics,cf=[pd.read_csv(OUT/(pre+'metrics.csv')).set_index(['channel','policy']) for pre in ['', 'confirm_']]
hard,follow=[pd.read_csv(OUT/(pre+'asymmetric.csv')).set_index('policy') for pre in ['', 'confirm_']]
selection=pd.read_csv(OUT/'selection.csv')
extra=pd.read_csv(OUT/'confirm_exploratory.csv').set_index(['reference','channel'])
def rows(frame,methods,keys):
    return [[NAME[x]]+[f'{frame.at[x,k]:.2f}' for k in keys.split()] for x in methods.split()]
def series(frame,methods,key='ddr8'):
    return [[NAME[x]]+[f'{frame.at[(ch,x),key]:.2f}' for ch in CH] for x in methods.split()]
def diff(ref,ch):
    x=extra.loc[(ref,ch)]
    return f'{x.estimate:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}]'
def img(key):
    data=base64.b64encode((F/(key+'.svg')).read_bytes()).decode()
    return f'<img alt="{key}" src="data:image/svg+xml;base64,{data}">'
def table(top,rows):
    h=''.join('<th>'+x+'</th>' for x in top)
    body=''
    for row in rows:
        cls='hi' if row[0] in ['MC-1','MC-1 Short','1회','변동 25%'] else ''
        body+=f'<tr class="{cls}">'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>'
    return f'<table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table>'
def link(url,title):
    return f'<a href="{url}">{title}</a>'
pages=[]
def page(tag,title,body):
    pages.append(f'<section><header><b>GLOBE ROUTING</b><span>{tag}</span></header><h1>{title}</h1>{body}</section>')

def build():
    page('01  /  FINDINGS','비대칭 UAV 네트워크에서 다시 학습한 전달 정책',f"""
    <div class="sub">Echo-RL　 /　 ns-3.46　 ·　 802.11a　 ·　 2026.12.15</div>
    <p class="lead"><b>중복을 억제하면서 8 ms 기한을 맞추려면 MC-1 Short를 후속 후보로 권한다.</b> 새 지형에서 같은 대기시간의 규칙보다 정시 전달률이 0.69%p 높았다. Fast가 정시 전달률에서 0.13%p 앞섰고, MC-1 Short는 주입 100개당 중복 도착이 7.64개 적었다.</p>
    <div class="box"><div>학습한 결정 상태<b>21,672</b>행동별 결과 62,375개</div><div>평가용 ns-3 실행<b>25,600</b>주 시험과 추가 검증 합계</div><div>평가 주입 패킷<b>307,200</b>학습·선택 자료 제외</div></div>
    {img('delivery')}
    <p class="cap">그림 1　주 시험의 8 ms 정시 전달률(DDR). MC-1과 MC-2의 숫자는 분기별 복구 방송 허용 횟수다. Short는 별도 지형에서 시험했으며 12~13쪽에 제시한다.</p>
    {table(['평가','학습 정책','비교 정책','DDR 차이 %p','보정 구간 %p'],
           [['주 시험','MC-2','Adaptive','+0.49','[−0.75, +1.81]'],
            ['주 시험','MC-1','Light','+1.03','[+0.30, +1.82]'],
            ['추가 검증','MC-1','Light','+0.49','[−0.10, +1.07]'],
            ['추가 검증','MC-1 Short','Light Short','+0.69','[+0.12, +1.27]']])}
    <div class="note">주 지표는 세 방향 차단 조건의 평균이다. 검증 단계에서 선택된 MC-2가 기존 Adaptive를 안정적으로 앞선다는 근거는 부족했다. 동일한 복구 예산과 타이머에서 확인한 학습 효과가 이번 결과의 핵심이다.</div>""")

    page('02  /  POLICY','한 번의 전달 결정을 세 가지 행동으로 나누다',"""
    <p class="lead">이웃의 HELLO를 받았더라도 반대 방향으로 보낸 데이터가 도착하거나 ACK가 돌아온다는 보장은 없다. 각 중계기는 현재 관측만으로 다음 수신자와 방송 여부를 함께 결정한다.</p>
    <h2>동적 유향 그래프에서의 패킷 전달</h2>
    <p>시각 t의 G(t) = (V, E(t))에서 V는 24개 노드, E(t)는 방향별 통신 가능한 링크다. 실제 링크 상태는 부분적으로만 관측한다. 목적지까지 8 ms 이내에 고유 패킷을 전달할 확률을 높이면서 송신 시도, 중복과 지연을 줄이는 유한 시간 강화학습 문제로 구성했다. 이동 궤적은 외생적으로 주어진다.</p>
    <div class="step"><b>관측　144개 입력</b><p>선호 후보의 기존 Echo 특징 91개, 대안 후보의 전진량·링크 수명 등 21개, 최근 ACK와 실패 기록·기한 여유·이웃 수·남은 방송 횟수 등 32개다. 채널 이름과 미래 링크 상태는 입력에서 제외했다.</p></div>
    <div class="step"><b>행동　기본 전송 / 대안 전송 / 복구 방송</b><p>Light가 고른 후보를 유지하거나 전진량·경로 광고·최근 성공 기록으로 선정한 대안에게 보낸다. 방송을 택하면 실제 수신한 이웃이 중계 경쟁에 참여한다. 이미 소진한 방송과 존재하지 않는 대안은 제외한다.</p></div>
    <div class="step"><b>개입 조건　예상 이득이 작으면 규칙을 유지</b><p>시드 5개가 출력한 행동 가치의 평균을 쓴다. 기본 규칙의 행동에 여유값 m을 더한 후 허용된 최댓값을 고른다. 후보가 없거나 목적지로 바로 전송하거나 강제 복귀하는 경우에는 기존 절차를 따른다.</p></div>
    <h2>훈련 보상과 시행 한도</h2>
    <div class="formula">R = I₈ + 0.18 I₄₅ − 0.004 N − 0.018 D − 0.002 min(T, 12)</div>
    <p>각 I는 해당 기한(ms)까지 최초 도착했을 때 1이다. N은 패킷의 모든 분기를 합한 데이터 송신 시도, D는 목적지 중복 수다. T는 최초 도착 지연(ms)으로 실패 시 지연 항만 0으로 둔다. 전송 횟수 벌점은 무선 비용의 근사치다. 에너지는 별도로 측정한다.</p>
    <p>TTL은 16홉, 중계 단계의 유니캐스트 시도는 최대 3회다. 경로당 한 번의 복귀와 분기당 최대 1회 또는 2회의 복구 방송을 허용한다. 기존 플래그 바이트에 횟수를 넣었다. 실제 방송 수는 분기가 복제되면 주입 수보다 많아질 수 있다.</p>
    <div class="note">노드 수 N, 후보 수 d에서 특징 계산은 O(N + Nd), 대안 탐색은 O(d)다. 여기에 고정 크기 신경망 추론 5회가 든다. 제한된 행동과 관측에서 동작하는 근사 정책이며 전역 최적성 보장은 없다.</div>""")

    page('03  /  REINFORCEMENT LEARNING','동일한 ns-3 상태에서 행동별 결과를 수집했다',f"""
    <p class="lead">Monte Carlo 정책 반복을 두 차례 수행했다. Linux에서 지정된 전달 시점의 시뮬레이터를 복제해 유효한 다른 행동을 하나씩 실행하고, 각 경우의 실제 송수신 결과로 행동 가치 Q를 학습했다.</p>
    {img('learning')}
    <p class="cap">그림 2　시드별 훈련 및 내부 검증 손실의 평균과 범위. 점은 내부 검증 손실이 가장 낮은 저장 시점이다. 각 회차의 데이터 구성이 다르다.</p>
    {table(['새로 수집한 자료','지형 × 채널','결정 상태','행동 결과','정시 성패가 달라진 상태'],
        [['1차 · 규칙으로 방문','512 × 5','14,347','41,331','1,928'],
         ['2차 · 1차 정책으로 방문','256 × 5','7,325','21,044','974'],
         ['합계','768 × 5','21,672','62,375','2,902']])}
    <h2>의사결정 직전까지 같은 무선 상태를 유지</h2>
    <p>한 패킷당 최대 한 지점을 뽑았다. 처음 두 패킷은 첫 결정, 이후에는 0~5번 중 미리 뽑은 순번에 12 ms 이내로 도달해야 한다. 복제한 프로세스는 한 행동을 바꾼 뒤 같은 정책을 따르고 주입 후 45 ms까지 집계한다. 행동에 따라 경쟁과 난수 소비 순서는 달라질 수 있다. 평가에서는 복제 없이 정책을 실행한다.</p>
    <h2>기존 인코더를 옮기고 모든 층을 갱신</h2>
    <p>Echo-CDF의 입력 정규화와 두 은닉층을 가져왔다. 신경망은 144 → 64 → 48 → 3 구조다. 행동별 예측 오차에서 해당 상태의 평균 오차를 뺀 제곱항에 원래 오차의 제곱을 0.12배 더했다. 2차는 1차 자료를 합쳐 기존 인코더부터 다시 적합했다.</p>
    <div class="note">768개 중 730개 지형에 학습 가능한 상태가 있었다. 2차 누적 19,002개 상태를 훈련, 2,670개를 내부 검증에 사용했다. 시드 평균 내부 손실은 1차 0.1274 → 0.0516, 2차 0.1221 → 0.0495였다. 전달률은 별도 폐루프 실행으로 평가했다.</div>""")
    page('04  /  EXPERIMENT','같은 궤적과 방향별 채널에서 비교했다',f"""
    <p class="lead">모든 정책을 ns-3.46 C++에서 실행했다. 동일 지형에서 정책만 바꾸고, 연결되지 않은 초기 상태와 전달에 실패한 패킷도 분모에 포함했다.</p>
    {table(['실험 축','공통 설정'],
       [['이동','24기 · 480 × 480 × 80 m · 3차원 좌표 50 ms 간격 · 10/30 m/s'],
        ['지형','일반 A/B와 병목 A/B × 두 속도, 총 8개 층'],
        ['Wi-Fi','802.11a Ad hoc · 6 Mbps · 16 dBm · Yans · 로그 거리 손실'],
        ['트래픽','단일 송수신 쌍 · 유효 512 B · 60 ms 간격으로 12개 주입'],
        ['시각','준비 2.5 s · 마지막 주입 3.16 s · 관측 종료 3.5 s'],
        ['주 지표','8 ms까지 도착한 고유 패킷 수 / 전체 주입 수 × 100'],
        ['분할','훈련 768 · 모델 선택 80 · 주 시험 256 · 추가 검증 256개 지형']])}
    <h2>방향별로 다르게 적용되는 전파 손실</h2>
    <p>송수신 순서쌍마다 방향을 독립 추출했다. 10%와 25%는 방향 차단을 뽑는 확률이다. 실제 패킷 손실률은 거리, MAC 경쟁, 재시도와 경로 변경에 따라 달라진다. DATA·HELLO·ACK가 모두 같은 전파 모형을 거친다.</p>
    {table(['표기','방향별 가산 손실과 갱신','거리 상한','집계'],
        [['무차단','추가 차단 없음','150 m','별도'],
         ['고정 10%','10% 방향에 200 dB 고정','150 m','주 지표'],
         ['고정 25%','25% 방향에 200 dB 고정','150 m','주 지표'],
         ['변동 25%','25% 방향에 200 dB, 400 ms마다 재추출','150 m','주 지표'],
         ['감쇠 10 dB','25% 방향에 10 dB 고정','해제','별도']])}
    <h2>전체 실행 규모와 독립 표본</h2>
    <p>훈련의 원본 실행은 3,840회다. 검증에서는 12개 학습 설정과 5개 대조군을 6,800회 실행했다. 주 시험은 256 × 5 × 14 = 17,920회, 추가 검증은 256 × 5 × 6 = 7,680회다. 평가용 단일 방법은 각 시험에서 주 지표에 9,216개 패킷을 제공한다.</p>
    <div class="note">통계 단위는 지형이다. 지형마다 세 방향 차단 조건과 36개 패킷을 묶는다. 8개 층마다 32개 지형을 복원 추출해 10,000회 반복했다. 주 시험 4개, 추가 검증 5개 대조는 각각 Bonferroni 방식으로 가족 신뢰수준 95%를 맞췄다. 두 계획은 내부 기록이다.</div>""")

    page('05  /  MODEL SELECTION','검증 지형에서 정책과 개입 기준을 고정했다',f"""
    <p class="lead">검증 점수가 가장 높았던 정책은 <b>MC-2</b>였다. 방송을 한 번만 허용하는 설정에서는 <b>MC-1</b>이 가장 높았다. 두 정책 모두 1차에 훈련한 같은 가중치를 쓴다.</p>
    {img('selection')}
    <p class="cap">그림 3　방송 한도별 2회 학습과 세 개의 개입 기준을 조합했다. 별은 각 한도에서 선택한 정책이다. 시드 5개의 출력 평균에 동일한 기준을 적용했다.</p>
    <div class="formula">Score = DDR₈ (%) − 0.4 × Frames / packet − 0.018 × Duplicates / 100</div>
    <p>세 방향 차단 조건에서 정시 전달률과 중복·데이터 송신 횟수를 함께 평가했다. 모델을 선택할 때 사용한 비용 가중치는 공학적 가정이다. 주 시험의 판단 기준은 DDR 차이다.</p>
    {table(['방송 한도','학습 회차','여유값','DDR %','송신/개','중복/100','선택 점수'],
        [[f'{x.budget}회',x.stage,f'{x.margin:.2f}',f'{x.ddr:.2f}',f'{x.frames:.2f}',f'{x.dup100:.2f}',f'{x.score:.3f}']
         for x in selection.drop_duplicates(['budget','stage']).itertuples()])}
    <h2>추가 훈련의 한계</h2>
    <p>2차는 새로운 정책이 방문한 상태 7,325개를 더 사용했다. 각 한도에서 가장 높은 검증 점수가 1차보다 낮았다. 그래서 2차 가중치는 보관하고 시험에는 1차 가중치를 적용했다. 반복 횟수를 늘리면 전달률이 더 높아진다는 근거는 얻지 못했다.</p>
    <div class="note">내부 검증은 지형 묶음 1/8을 보류했다. PyTorch CPU, AdamW, 학습률 0.0018, 가중치 감쇠 0.002, 배치 384, 20 에포크, 기울기 노름 상한 1을 적용했다. 학습 시드는 42, 77, 123, 314, 2718이다.</div>""")

    page('06  /  BENCHMARK','기존 방식과 학습 정책 14종의 주 시험 결과',f"""
    <p class="lead">세 방향 차단 조건을 합치면 MC-1의 8 ms 전달률이 <b>63.93%</b>로 가장 높았다. Fast와의 차이는 0.11%p다. 최종 전달률(PDR)은 Relay only가 65.90%로 가장 높았다.</p>
    {table(['정책','DDR₈ %','PDR %','평균 ms','p95 ms','kbps','중복/100','J/정시'],
        rows(hard,'expanded mutual redirect adaptive light fast two early mode rank q1 q2 aodv olsr','ddr8 pdr delay_ms p95_ms goodput_kbps dupes_per100 j_timely'))}
    <p class="cap">각 방법에 지형 256개, 주입 9,216개. 지연은 수신 성공 조건부, 처리량은 마지막 1초의 유효 데이터다. J/정시는 준비 시간을 포함한 24개 무선 장치 에너지를 정시 도착 수로 나눈 값이다.</p>
    <h2>어떤 차이를 비교했는가</h2>
    <p><b>Expanded · Mutual · Redirect</b>　기존 CDF 계열이다. Expanded는 수신 가능한 이웃을 폭넓게 고려하고, Mutual은 상호 확인 이웃으로 제한한다. Redirect는 실패한 링크의 상호 확인 여부에 따라 대안을 탐색한다.</p>
    <p><b>Adaptive · Light · Fast</b>　Adaptive는 관측한 HELLO 거리에 따라 후보 범위를 조정하며 제한된 복구 방송을 쓴다. Light는 기존 신경망 점수를, Fast는 최근 ACK 및 실패 이력 보정을 각각 제거했다.</p>
    <p><b>Rule-2 · Early-2 · Mode only · Relay only</b>　방송 예산, 개시 시점, 행동 선택의 효과를 분리하는 대조군이다. 자세한 정의는 8쪽에 있다.</p>
    <div class="note">AODV와 OLSR은 ns-3의 IPv4/UDP·ARP와 경로 준비 비용을 포함한다. 전용 정책은 L2에서 직접 전달하며 MAC 목록과 초기 목적지 정보를 받는다. 두 그룹의 큰 격차에는 계층과 초기 정보 비용이 섞여 있다. 학습 기여는 같은 전송 구조를 사용하는 규칙과 비교한다.</div>""")
    page('07  /  PAIRED ESTIMATES','같은 지형에서 학습의 순효과를 비교했다',f"""
    <p class="lead">주 시험 네 대조 중 보정 구간 하한이 0을 넘은 경우는 <b>MC-1 대 Light</b>였다. 같은 방송 예산에서 주입 9,216개 중 95개를 더 기한 안에 전달했다.</p>
    {img('paired')}
    <p class="cap">그림 4　왼쪽 정책에서 오른쪽 정책을 뺀 DDR 차이. 세로 점선은 차이 0, 가로선은 네 가지 대조에 대해 보정한 양측 구간이다. 각 구간의 개별 신뢰수준은 98.75%다.</p>
    {table(['주 시험 대조','정시 수 차이','우세 지형','열세 지형','동률 지형','해석'],
        [['MC-2 − Adaptive','+45',48,46,162,'판단 유보'],
         ['MC-2 − Rule-2','+11',47,46,163,'판단 유보'],
         ['MC-1 − Light','+95',45,16,195,'개선 근거'],
         ['MC-2 − Early-2','−1',38,48,170,'판단 유보']])}
    <h2>검증 단계의 1위가 시험에서 바뀐 이유</h2>
    <p>검증에서는 비용을 반영한 점수로 MC-2를 골랐다. 주 시험에서 MC-2는 MC-1보다 최종 수신이 5개 많지만, 8 ms까지 수신한 수는 50개 적다. 두 정책은 방송 한도와 행동 변경 여유값이 동시에 다르므로 어느 한 요인이 차이를 만들었다고 단정하기 어렵다.</p>
    <p>MC-2는 Adaptive보다 PDR이 0.97%p 높고 주입당 PHY 송신시간은 0.155 ms 짧았다. 개별 95% 구간은 각각 [+0.12, +1.86]%p와 [−0.286, −0.024] ms다. 비용과 PDR은 탐색 항목이다.</p>
    <div class="note">구간이 0에 걸친 비교는 차이를 판별할 근거가 부족하다. 동일 성능이나 비열등성까지 보장하지 않는다. 구간은 고정된 모델과 같은 이동 생성기에서 새 지형을 뽑는 불확실성을 나타낸다.</div>""")

    page('08  /  ABLATIONS','어떤 행동 선택이 유효했는가',f"""
    <p class="lead">방송 여부만 학습한 Mode only가 주 시험에서 MC-2보다 정시 전달률이 0.24%p 높고 주입당 PHY 송신시간도 0.14 ms 짧았다. 대안 중계기 선택의 추가 이득은 불확실하다.</p>
    {img('ablation')}
    <p class="cap">그림 5　각 셀은 MC-2의 DDR에서 해당 행의 정책 값을 뺀 %p다. 초록색은 양수, 붉은색은 음수다. 채널별 분석은 탐색적이며 색의 진하기는 추정 차이의 크기를 뜻한다.</p>
    {table(['방송 2회','DDR₈ %','규칙 변경 %','대안 선택 %','방송/100','중복/100','송신 ms/개'],
           rows(hard,'two early mode rank q2','ddr8 changed_pct alternate_pct broadcasts_per100 dupes_per100 tx_ms_per_packet'))}
    <p class="cap">변경·선택 비율은 실행 가능한 행동이 둘 이상인 결정 중 비율이다. 방송과 중복은 패킷 100개 주입 기준이다.</p>
    <p><b>Rule-2</b>는 Light의 방송 한도만 늘렸다. <b>Early-2</b>는 통상 범위에서 선호 중계기의 유효 경로 광고가 없을 때도 일찍 방송한다. 이를 통해 단순한 방송 빈도 증가의 효과를 비교했다.</p>
    <p><b>Mode only</b>는 기본 유니캐스트와 방송 사이에서 결정한다. <b>Relay only</b>는 규칙의 방송 결정을 유지하고 유니캐스트 후보만 바꾼다. 두 경우 모두 학습된 MC-2의 추론 행동을 제한했다.</p>
    <div class="note">MC-2와 Relay only의 정시 도착 수는 5,842개로 같았다. 중복은 각각 100개당 16.59개와 23.74개였다. 후속 연구에서는 방송 시점 선택이 중복 감소에 기여하는지 우선 검증할 가치가 있다.</div>""")

    page('09  /  DEADLINE','기한이 바뀔 때의 전달률과 지연',f"""
    <p class="lead">기한이 짧은 경우와 관측 종료까지 기다린 경우의 순위가 다르다. 변동 차단에서 MC-1은 8 ms까지 59.28%, 관측 종료까지 64.03%를 전달했다.</p>
    {img('deadlines')}
    <p class="cap">그림 6　가로축은 주입 후 경과 시간의 로그 척도, 세로축은 전체 주입 중 그 시점까지 도착한 비율이다. 세로 점선은 8 ms다. 미전달 패킷은 모든 시점에 분모에 남는다.</p>
    {table(['주 시험 %','4 ms','6 ms','8 ms','15 ms','25 ms','최종 PDR'],
        rows(hard,'adaptive fast q1 q2 aodv olsr','ddr4 ddr6 ddr8 ddr15 ddr25 pdr'))}
    <p>수신 성공 패킷의 평균과 p95 지연은 성공 집합에 따라 달라진다. 예를 들어 Expanded는 p95가 4.69 ms로 짧아도 42.19%만 도착한다. 미전달 표시는 지연 분포에서 제외했다.</p>
    <div class="note">보상은 45 ms까지 집계했으며 평가 PDR은 시뮬레이션 종료까지의 첫 도착을 센다. AODV는 첫 패킷의 DDR이 8.20%, 이후 패킷은 22.79%였다. 긴 세션 또는 충분히 준비된 경로에서 같은 격차를 기대하기는 어렵다.</div>""")
    page('10  /  RADIO LOAD','같은 전달률에서도 송신 부담은 달랐다',f"""
    <p class="lead">변동 25% 차단에서 MC-1과 Fast의 정시 전달률은 모두 <b>59.28%</b>였다. MC-1의 중복은 100개당 29.69개, Fast는 49.64개였다.</p>
    {img('cost')}
    <p class="cap">그림 7　상단은 목적지에 추가 도착한 복제본, 하단은 모든 노드의 PHY 송신 상태 지속시간을 합산해 전체 주입 수로 나눈 결과다. 같은 시각의 송신도 각각 합산하므로 채널 점유율과 다르다.</p>
    {table(['변동 25%','DDR₈ %','PDR %','송신 ms/개','무선 B/개','중복/100'],
        rows(metrics.loc['switch'],'adaptive fast q1 q2','ddr8 pdr tx_ms_per_packet air_bytes_per_packet dupes_per100'))}
    <p>변동 차단에서 Fast는 최근 실패에 대한 감점을 생략한다. 역방향 ACK 소실과 정방향 성공이 동시에 발생할 수 있어 전달 기회를 더 쓰는 정책은 중복도 늘릴 수 있다. 개별 원인의 기여도는 이번 집계에서 분리하지 않았다.</p>
    <div class="note">세 방향 차단 조건 평균에서 MC-2는 Fast보다 정시 전달률이 0.43%p 낮았다. 대신 송신시간을 주입당 0.77 ms, 중복을 주입 100개당 7.65개 줄였다. 다중 흐름에서 실제 혼잡 개선으로 이어지는지는 별도 시험이 필요하다.</div>""")

    page('11  /  ENERGY','정시 전달당 무선 에너지와 유휴 전력',f"""
    <p class="lead">주 시험에서 MC-1은 정시 전달당 8.98 J, Adaptive는 9.12 J를 사용했다. 한 실행에서 무선 장치가 소비한 총에너지 차이는 1 mJ 미만이다.</p>
    {img('energy')}
    <p class="cap">그림 8　위는 준비 시간을 포함한 총 무선 에너지, 아래는 모든 장치가 유휴 상태로 머문 경우의 계산값을 뺀 에너지다. 각 합계를 같은 표본의 정시 전달 수로 나눴다. 두 그래프의 단위가 다르다.</p>
    {table(['주 시험','실행당 J','유휴 초과 mJ','J/도착','J/정시','초과 mJ/정시'],
        [[NAME[p],f'{hard.at[p,"joules"]:.5f}']+[f'{hard.at[p,k]:.3f}' for k in ['above_idle_mj','j_delivered','j_timely','increment_mj_timely']]
        for p in ['adaptive','fast','q1','q2','mode']])}
    <p>3 V에서 송신 380 mA, 수신 313 mA, 유휴 및 CCA 273 mA를 가정했다. 유휴 기준은 24 × 3.5 s × 3 V × 0.273 A = 68.796 J다. 전체 에너지의 대부분을 유휴 성분이 차지하므로 정시 전달당 총비용은 정시 도착 수에 민감하다.</p>
    <div class="note">ns-3 무선 모델은 비행 추진계, 기체의 탑재 중량, 센서와 CPU 추론 전력을 포함하지 않는다. 이 표로 비행시간 증가나 배터리 수명 개선을 추정할 수 없다.</div>""")

    page('12  /  INDEPENDENT FOLLOW-UP','새 지형 256개에서 한 번 더 검증했다',f"""
    <p class="lead">1회 방송 정책의 효과가 반복되는지 확인했다. 같은 타이머를 적용한 MC-1 Short와 Light Short 간 차이는 <b>+0.69%p</b>였다. 기본 타이머에서 MC-1 대 Light의 차이는 +0.49%p로 줄었다.</p>
    {img('confirmation')}
    <p class="cap">그림 9　새 지형에서의 채널별 DDR과 세 방향 차단 조건 평균의 다섯 대조. 각 구간은 양측 99%이며, 다섯 비교의 가족 신뢰수준은 95%다. 주 시험의 지형과 결과는 합치지 않았다.</p>
    <h2>중계 경쟁 대기시간을 조절한 이유</h2>
    <p>전진량·경로 광고·노드 순번으로 정한 중계 대기시간을 W μs라고 하면 Short는 120 + ⌊(W − 120) / 4⌋ μs를 쓴다. 120 μs의 기본값은 보존했다. 복구를 시도한 패킷이 기한을 넘기는 문제를 줄이는 설정이며 두 정책 모두 동일한 한 줄을 변경했다. 가중치는 동결했다.</p>
    <p>MC-1 Short가 정시에 전달한 패킷은 6,039개, Light Short는 5,975개다. 지형 단위로는 41승·12패·203동률이다. MC-1 Short와 기본 MC-1의 차이는 +0.22%p로 구간에 0이 포함됐다.</p>
    <div class="note">이 검증은 주 시험 결과를 본 뒤 설계했다. 효과를 확인한 대조는 같은 짧은 타이머에서의 학습 유무다. 타이머 단축 자체의 이득과 기존 Adaptive 대비 우위는 확정할 수 없다.</div>""")
    page('13  /  DECISION','강한 고정 차단에서 개선해야 할 부분',f"""
    <p class="lead">추가 검증에서 <b>고정 25% 차단</b>의 MC-1 Short는 Adaptive보다 0.88%p, Light Short보다 0.55%p 낮았다. 변동 차단의 이득이 전체 평균을 끌어올렸다.</p>
    <h2>추가 검증의 채널별 8 ms 전달률</h2>
    {table(['DDR₈ %',*CH.values()],series(cf,'adaptive light fast q1 rapid short'))}
    <h2>대조 정책에 따른 효과 크기</h2>
    {table(['MC-1 Short 차이 %p','대 Adaptive','대 Fast','대 Light Short'],
        [[lab]+[diff(ref,ch) for ref in ['adaptive','fast','rapid']] for ch,lab in [('asymmetric','차단 3종 평균'),*CH.items()]])}
    <p class="cap">위 표의 대괄호는 사후 분석에 쓴 개별 95% 구간이다. Light Short 대비 차단 3종의 계획된 보정 구간은 12쪽의 [+0.12, +1.27]%p다. 감쇠 조건은 거리 상한까지 바뀌어 별도 해석한다.</p>
    <h2>추가 검증의 비용과 최종 전달률</h2>
    {table(['차단 3종','DDR₈ %','PDR %','p95 ms','송신 ms/개','중복/100','J/정시'],
           rows(follow,'adaptive light fast q1 rapid short','ddr8 pdr p95_ms tx_ms_per_packet dupes_per100 j_timely'))}
    <p>Fast와 비교하면 MC-1 Short의 정시 전달률은 0.13%p, 최종 전달률은 0.86%p 낮다. 송신시간은 8.96%, 중복은 30.37% 적다. 단일 흐름에서 정시 전달 수를 최대로 두면 Fast가 앞선다.</p>
    <div class="note"><b>권장안</b>　전송량 제약이 있으면 MC-1 Short를 다음 비교의 기준으로 둔다. 고정 차단에서 실패가 반복되는 이웃을 더 오래 기억할지, 빠르게 변하는 링크에서 기록을 빨리 만료할지 추정하는 정책이 다음 검증 대상이다. 이번에는 채널 종류를 알려 주는 전환 규칙을 사용하지 않았다.</div>""")

    page('14  /  AUDIT & SOURCES','재현 절차와 적용 범위',f"""
    <h2>검증한 구현</h2>
    <p>Ubuntu 26.04의 ns-3.46과 g++ 15.2에서 Wi-Fi 송수신 자료를 수집했다. Windows의 Python 3.13과 PyTorch 2.15 CPU로 학습하고 C++에 가중치를 내보냈다. ns-3에서 각 중계기가 추론하고 실제 시뮬레이션의 MAC 결과를 다음 결정에 반영한다.</p>
    <div class="step"><b>01　표본 보전</b><p>기존 EchoNS3와 신규 분할 간 지형 키가 겹치지 않음을 확인했다. 각 시험은 지형·채널·정책의 완전한 조합을 요구한다. 누락, 중복, 비정상 ACK 카운트가 있으면 분석을 중단한다.</p></div>
    <div class="step"><b>02　훈련 검산</b><p>두 회차에서 10건씩 복제 유무를 바꿔 원래 경로의 결과를 대조했다. 학습 상태 전체에서 실제 선택 행동의 도착 시간을 원본과 대조했다. 보관한 자료로 다시 훈련해 두 모델 파일과 학습 이력의 바이트 일치를 확인했다.</p></div>
    <div class="step"><b>03　추론 및 평가 검산</b><p>시드 5개 × 상태 24개의 C++ 추론을 독립 행렬 계산과 비교했다. 주 시험의 첫 두 지형에서 14개 방식 × 5개 채널의 140개 실행 결과가 재현됐다. 원자료와 지형 키, 가중치, 코드의 해시를 제공한다.</p></div>
    <h2>해석의 경계</h2>
    <p>새 지형은 기존과 같은 합성 생성기에서 가져왔다. 짧은 단일 흐름이며 목적지 상태의 초기 취득 비용과 임베디드 추론 지연을 실측하지 않았다. 100 μs 고정 처리 지연 가정, 위치 오차, 다중 흐름 혼잡과 다른 이동 생성기에서 다시 검증해야 한다. 이 실험은 통신 시뮬레이션이며 실기체 비행, 기상, 지형 장애물과 안전 운용을 검증하지 않았다.</p>
    <h2>방법 및 지표의 근거</h2>
    <p class="ref">{link('https://arxiv.org/abs/0805.2027','Rollout Sampling Approximate Policy Iteration (2008)')}　행동별 시뮬레이션으로 정책을 개선하는 접근을 참고했다. 이 구현은 반환값의 상대 차이를 직접 회귀한다.</p>
    <p class="ref">{link('https://www.mdpi.com/2504-446X/10/2/145','Drones 10(2), 145 (2026)')}　이동 조건을 바꿔 PDR, 지연, 처리량, 통신 부하를 함께 살피는 평가를 참고했다. 논문의 수치를 이 실험의 순위에 합치지 않았다.</p>
    <p class="ref">{link('https://www2.nsnam.org/docs/models/html/wifi-design.html','ns-3 Wi-Fi Design')} 및 {link('https://www2.nsnam.org/docs/models/html/energy.html','Energy Framework')}　전송과 ACK 추적, Wi-Fi 무선 장치 상태에 따른 에너지 모델을 참고했다. 실제 사용한 값은 4쪽과 11쪽에 명시했다.</p>
    <div class="note">저장소의 review/EchoRL/README.md에서 평가 계획과 표·원자료를 찾을 수 있다. implementations/echo_rl/reproduce.sh에 전체 순서, tests/echo_rl에 검증 코드를 담았다.</div>""")

def render():
    build()
    html=Path('implementations/echo_ns3/layout.html').read_text(encoding='utf8')
    html=html.replace('Echo-CDF Rescue | 비대칭 FANET의 ns-3 평가','Echo-RL | 비대칭 FANET의 ns-3 강화학습')
    html=html.replace('</style>', '''section:nth-child(1) img{max-height:83mm;object-fit:contain}
        section:nth-child(13) td,section:nth-child(13) th{padding-top:2px;padding-bottom:2px}
        section:nth-child(13) h2{margin:9px 0 4px}
        section:nth-child(13) table{font-size:9.15pt;margin:5px 0 7px}
        section:nth-child(13) .note{margin-top:8px}
        .box{display:flex;gap:8px;margin:14px 0}
        .box div{flex:1;background:#eef4f6;padding:11px 12px;font-size:9.8pt}
        .box b{font:700 19pt Arial;display:block;margin:3px 0}
        </style>''')
    blocks=[]
    for i,x in enumerate(pages,1):
        foot=f'<footer><span>FANET　 /　 ECHO-RL　　 ·　　 NS-3.46</span><b>{i:02d}　/　{len(pages)}</b></footer>'
        blocks.append(x.replace('</section>',foot+'</section>'))
    html=html.replace('{{body}}','\n'.join(blocks))
    path=OUT/'report.html'
    path.write_bytes(html.encode('utf8'))
    dest=Path('output/pdf/EchoRL-NS3.pdf')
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
