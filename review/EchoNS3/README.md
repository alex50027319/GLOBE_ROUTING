# Echo-CDF Rescue와 Adaptive의 ns-3 비대칭 링크 평가

[한글 PDF 13쪽](../../output/pdf/EchoCDF-NS3.pdf) · [오프라인 HTML](report.html) · [그림 8종 PNG/SVG](figures/) · [C++ 코드와 분석기](../../implementations/echo_ns3/) · [실험 계획](PLAN.md)

**통신 반경이 불확실할 때는 Adaptive를 추천한다.** 상호 수신 증거, 로컬 MAC 피드백, 분기당 한 번의 복구 방송으로 방향 차단을 처리한다. 멀리서 수신한 HELLO가 있으면 허용 거리를 넓히고 조기 방송을 보류한다. 비행 궤적을 고정한 단일 흐름의 FANET 패킷 전달 실험이다.

## 주 실험

ns-3.46 Wi-Fi 802.11a에서 새 지형 384개에 5가지 채널과 11개 방법을 적용했다. 21,120회 × 12개 주입, 추가 Wide 384회다. 아래 수치는 주입 후 8 ms 내 최초 도착 비율이다. 각 방법과 채널마다 4,608개를 주입했다. 고정 25%에서 정시 도착 수는 2,456개에서 2,919개로 463개 증가했다.

| 방향 차단 | Expanded | Mutual | Redirect | Rescue | Rescue − Redirect와 보정 구간 |
|---|---:|---:|---:|---:|---:|
| 없음 | 82.05% | 81.58% | 82.05% | 82.60% | +0.54%p [−0.33, +1.65] |
| 고정 10% | 62.61% | 72.01% | 71.94% | 75.59% | +3.65%p [+1.49, +6.05] |
| 고정 25% | 37.11% | 55.51% | 53.30% | 63.35% | +10.05%p [+6.73, +13.48] |
| 400 ms마다 변경 25% | 39.02% | 37.63% | 40.93% | 58.53% | +17.60%p [+13.93, +21.42] |

![비대칭 링크에서 기한 내 전달률](figures/delivery.png)

- 8층 지형별 대응 재표집 10,000회와 Bonferroni 보정을 적용했다. 무차단에서는 −1%p 비열등성 기준을 충족했고 우월성은 확인되지 않았다. 나머지 세 주 대조는 하한이 0을 넘었다. 반올림 전 값에서 차이를 계산한다.
- 고정 25%에서 PDR 56.08 → 64.71%, 성공 지연 p95 7.96 → 6.97 ms, 무선 에너지 10.77 → 9.06 J/정시 도착이다. 24대의 3.5초 무선 총소모는 68.8851 → 68.8585 J에 그쳤다. 대기전력이 크고 정시 전달당 비용 감소는 주로 성공 수 증가에서 왔다.
- 변동 25%에서 PDR 40.93 → 63.24%인 동시에 성공 지연 p95 4.75 → 8.79 ms, 100개당 중복 24.15 → 37.26, 주입당 송신시간 5.59 → 8.04 ms다. 이력 보정을 끄면 정시 전달률 61.78%와 100개당 중복 53.47개다.
- 같은 신경망 가중치를 쓴 Guard에서 방송을 켜면 고정 25%에서 +5.25%p다. 신경망 항만 뺀 simple과의 차이는 +0.24%p [−0.04, +0.74]다. 기존 앙상블의 독립적인 이득은 미확립이다. 각 비교는 탐색적이다.
- AODV와 OLSR은 ns-3 네이티브 IPv4/UDP, 전용 계열은 직접 L2로 구현했다. 전용 계열에는 송신원의 초기 목적지 위치·속도 한 건과 MAC 목록이 주어진다. 위치 획득은 비용에서 제외했다. 2.5초 준비, 1초 측정으로 짧아서 최초 경로 탐색 비용의 영향이 크다. 다른 논문의 숫자를 이 표에 합산하지 않았다.

## 독립 후속 실험

주 평가의 추가 감쇠 조건에서는 150 m 상한을 해제하고 방향 25%에 10 dB만 추가했다. 225 m까지 후보를 쓰는 Wide가 92.62%, Rescue가 82.38%여서 Adaptive를 만들었다. 최신 캐시에서 최근 1초 동안 155 m 밖의 HELLO를 하나라도 수신한 노드만 후보를 225 m로 넓히고 조기 방송을 보류한다. 위치는 메시지에 있는 송신 위치와 실제 수신 순간의 자기 위치로 계산한다.

![새 지형의 범위 조정 실험](figures/adaptive.png)

- 새 지형 192개 × 5조건 × 6방법 = 5,760회. 추가 감쇠에서 Rescue 80.69%, Wide 91.36%, Adaptive 94.66%다. Adaptive와 Wide의 차이는 +3.30%p [0.74, 6.03]다. 100개당 중복은 각각 Rescue 45.79개, Wide 0.43개, Adaptive 8.64개다. 주 실험과 다른 표본이다.
- 150 m 상한이 있는 네 조건은 Rescue와 Adaptive의 패킷별 도착 시간, 전송 수, 중복, 총에너지가 일치했다. 신경망을 뺀 Light는 4개 조건에서 Adaptive와 정시 전달률이 같았고 변동 시 0.48%p 낮았다. 실제 기체 에너지나 운용 성능은 검증하지 않았다.
- 주 실험과 후속 실험을 합쳐 27,264회, 327,168개 주입이다. 개발과 재실행은 제외했다. 일반·병목과 생성기·속도를 균등 가중한다. 단절 지형을 제외하지 않았다.

## 원자료와 지표

| 자료 | 설명 |
|---|---|
| [주 실험](test.csv.gz) · [지형](test_keys.csv) · [추가 범위 대조](wide.csv.gz) | seed, channel, policy 조합당 1행. d0~d11은 최초 도착 지연(ns), 0은 미전달, h0~h11은 도착 홉 수이고 표준 스택 성공은 −1이다. |
| [지표](metrics.csv) · [95% 구간](intervals.csv) · [세부 조건](cells.csv) · [일반·병목](populations.csv) | 정시 전달률 차이는 %p. j_timely_pct는 정시 1건당 J의 상대 변화율(%). win_keys와 loss_keys는 8 ms 정시 도착 개수가 더 많거나 적은 지형 수다. |
| [후속](extra.csv.gz) · [키](extra_keys.csv) · [표](extra_metrics.csv) · [구간](extra_intervals.csv) | Adaptive에서 각 대조군을 뺐다. 주 대조 구간과 구별되는 개별 95% 탐색적 구간이다. |
| [개발](dev.csv.gz) · [키](dev_keys.csv) · [표](development.csv) | 개발 지형 32개의 최종 코드 재생본이다. 프로토타입을 평가한 지형이다. |
| [주 평가 파일 해시](base_manifest.json) · [확장 후 파일 해시](manifest.json) | 주 평가 코드 커밋 fb7fa47. 확장판에서 개발 1,760회 CSV가 바이트 단위로 일치했다. 빌드 경로와 라이브러리에 따라 실행 파일 해시는 달라질 수 있다. |

네이티브 스택에서는 전용 프로토콜의 이벤트 열을 사용하지 않는다. 통계표에는 해당 항목을 비워 둔다. data_frames는 PHY에서 512 B 이상인 MAC 데이터 프레임 수다. air_bytes는 PHY 송신 추적상 프레임 바이트 합이며 프리앰블 시간을 포함한 송신시간 합계는 tx_s다. joules는 전 네트워크 3.5초, last_j는 마지막 1초의 무선 에너지다. 대기 기준 초과분은 68.796 J를 빼서 계산했다. E2E 지연 미정은 결측으로 둔다. goodput_kbps는 마지막 1초의 중복 제외 유효 처리량이다.

## 재현

저장소 루트에서 실행한다. 원자료 분석은 Python 3.13, NumPy 2.3.5, pandas 2.3.3을 사용했다. [기존 파이썬 환경](../../implementations/echo_cdf/requirements.txt)을 재사용할 수 있다. 그림과 한글 PDF 재생은 Matplotlib, PyMuPDF, Playwright와 Chrome 또는 Chromium 및 맑은 고딕을 쓴다. 학습 GPU는 필요하지 않다. 기존 EchoEnergy의 5개 모델 해시를 확인한 뒤 C++에서 직접 추론한다.

```bash
python -B -m unittest discover -s tests/echo_ns3 -v
python -B -m implementations.echo_ns3.analyze
python -B -m implementations.echo_ns3.figures
python -B -m implementations.echo_ns3.report
```

시뮬레이터의 기준 환경은 Ubuntu 26.04 amd64, g++ 15.2.0, libns3-dev 3.46-2, libgsl-dev, pkg-config다. Windows에서 이동 데이터를 만들고 WSL에서 ns-3 C++을 실행했다. Linux의 동일 환경에 Python 분석 의존성까지 있으면 아래 스크립트로 임시 폴더에서 전체 시뮬레이션과 보관본 대조를 실행할 수 있다. 현재 보고서의 서술은 보관한 결과에 맞춰 썼다. 실험 설정을 수정하면 고정된 문장도 다시 검토해야 한다.

```bash
JOBS=8 bash implementations/echo_ns3/reproduce.sh
```

단일 예제는 다음과 같다. 각 실행의 표준 출력 열은 [run.py](../../implementations/echo_ns3/run.py)의 COLUMNS와 같다.

```bash
work=$(mktemp -d)
python -B -m implementations.echo_ns3.prepare test 1 "$work"
g++ -O2 -std=c++20 implementations/echo_ns3/experiment.cc -o "$work/ns" \
  -lns3-{aodv,olsr,internet,wifi,propagation,mobility,energy,network,core}
"$work/ns" "$work/100000" p25 adaptive "$work/weights"
python3 tests/echo_ns3/smoke.py "$work/ns" "$work/weights"
```

채널 인자는 clean, p10, p25, switch, soft다. JavaScript 없는 오프라인 HTML은 그림을 내장한다. 참고 논문과 ns-3 공식 문서는 보고서 마지막 쪽에 연결했다.
