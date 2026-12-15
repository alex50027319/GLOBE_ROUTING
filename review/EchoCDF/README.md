# Echo-CDF 1 B · 단일 목적지 UAV 패킷 라우팅

[14쪽 한글 보고서 PDF](../../output/pdf/EchoCDF.pdf) · [오프라인 보고서](report.html) · [조건별 대시보드](explorer.html) · [그래프 PNG와 편집용 SVG](figures/) · [실행 지시서](PROMPT.md) · [코드](../../implementations/echo_cdf/)

HTML 파일을 내려받아 브라우저에서 열면 외부 서버 없이 동작한다. 대시보드에서 환경·지형·생성기·속도·데이터 손실·HELLO 손실·기한과 기준 정책을 선택할 수 있다.

## 결정과 근거

기존 Stop only와 Stop + risk는 [기존 Colab 실행](../Onward_Comparison/a100/RESULTS.md)의 12,800개 반복 관측에서 정시 도착이 각각 9,580건으로 같았다. 위험 필터는 추가로 1건을 살리고 1건을 잃었다. 필터를 빼고 Stop only를 주 대조로 고정했다. 과거 두 구현은 재현용으로 보존했다.

신규 주 모델은 **Echo-CDF 1 B** 하나다. 기본 HELLO의 3 B 이웃 수신 기록과 1 B의 목적지 방향 정보를 이용한다. 규칙 정책을 따를 때 후보별 남은 도착시간의 분포를 학습하고, 현재 기한에 맞춰 규칙의 선택을 수정한다. 배포 시에는 시드 하나의 모델만 사용한다. 표는 5개 시드를 각각 실행해 평균한 결과다.

| 정책 | 기본 DDR | 기본 PDR | 성공 지연 p95 | 정시 1건당 송신량 | 스트레스 DDR |
|---|---:|---:|---:|---:|---:|
| Echo-CDF 1 B | 78.058% | 81.322% | 32 ms | 8,729 B | 58.697% |
| Echo rule 1 B | 77.867% | 81.188% | 32 ms | 8,748 B | 58.578% |
| Echo-CDF 0 B | 76.091% | 79.778% | 35 ms | 8,912 B | 57.991% |
| Fixed 1 B | 75.422% | 79.438% | 35 ms | 9,149 B | 57.203% |
| Stop only | 74.523% | 79.344% | 37 ms | 9,202 B | 57.203% |
| Stop + risk | 74.516% | 79.359% | 37 ms | 9,203 B | 57.188% |

![기본 시험과 스트레스 시험의 DDR과 PDR](figures/delivery.png)

- **주 대조**　Stop 대비 DDR 차이는 기본 +3.534%p [2.620, 4.502], 스트레스 +1.494%p [0.499, 2.617]다. 두 시험 각각 12개 대조에 Bonferroni 보정을 적용한 가족 95% 구간이다. 25 ms의 기본 시험에서 65.75%가 71.10%로 올랐다.
- **정보와 학습**　Local → Echo rule 0 B → Echo rule 1 B → Echo-CDF 1 B 순서로 기본 DDR은 +1.109, +2.305, +0.191%p 변했다. 이 순차 차이는 고정한 구현의 기술 통계다. 같은 1 B 규칙 대비 마지막 차이의 보정 구간은 [−0.024, 0.438]%p로 학습 자체의 우위는 확정되지 않았다. 한 번만 개입하는 CDF once 대비 차이도 +0.0016%p로 작다.
- **배포 판단**　주 모델은 시험 전 고른 설정을 유지한다. 비용 제약이 크면 같은 1 B 규칙도 실기 후보로 비교할 가치가 있다. 기본 이득의 76%가 병목 A에 집중됐다. 스트레스에서는 규칙 경로 첫 분기의 평균 예측이 63.18%, 관측이 52.29%였다. 실제 비행 및 이질적 네트워크에서의 우위를 주장하지 않는다.

## 모델과 조건

- 각 노드는 이미 수신한 HELLO와 타임스탬프를 이용한다. 상호 수신 이력과 예측 수명 50 ms를 만족하면 3비트 홉 수와 5비트 후속 노드를 광고한다. 0은 미상이다. 자신에게 되돌아오는 광고와 방문 노드로 이어지는 조언을 쓰지 않는다. 여러 목적지에 같은 크기로 적용할 수 있다는 보장은 없다.
- 84차원 후보·집합 특징을 64·48 은닉층과 22개 범주로 변환한다. 5 ms 단위 도착시간 20개, 늦은 도착 1개와 실패 1개를 예측한다. 각 후보를 한 번씩 강제 선택한 뒤 규칙으로 완주하는 Monte Carlo 정책 개선이다. 배포 중에는 추가 시뮬레이션을 수행하지 않는다. 후보 수 k, 노드 수 N, 가중치 수 P일 때 후보별 특징과 MLP 비용은 합계 O(kN + kP)이며 공통 정렬 O(k log k)가 추가된다. 분산 근사이므로 최적 경로 및 무순환을 보장하지 않는다.
- 24대, 단일 패킷 512 B, 150 m 반경, 3회까지 전송, 역추적 1회, TTL 16이다. 모든 시험에서 기한 25·35·50·100 ms를 동일 가중한다. 실제 연산 지연·경합·다중 흐름·기체 에너지는 시뮬레이터가 모델링하지 않는다. 제어량은 1초 동안의 신뢰성 있는 위치 서비스 1,368 B와 비컨 송신량을 포함한다. 0 B는 기본 제어량 위에 더한 바이트가 없다는 뜻이다.
- 학습 지형 3,200개는 기존 비교기와 공유한다. 신규 0 B와 1 B는 48,667개와 48,108개의 후보 결과를 사용했다. HELLO 손실은 학습 키에 따라 10% 또는 25%다. 과거 학습기는 10%를 사용했다. Stop은 5분할을 이용한 단일 모델이며, RDQN·GAT·Evo와 CDF는 각각 42, 77, 123, 314, 2718 시드를 썼다. 실제 모델별 경험 수와 관측이 달라 전체 성능 차이를 학습 구조에만 귀속할 수 없다.
- 800개 검증 지형에서 첫 탐색 후 같은 지형으로 계수 범위를 넓혔다. [최초 결과](development_first.csv)와 [확장 결과](development.csv)를 보존했다. 0 B는 계수 0.35와 개입 문턱 0.035, 1 B는 계수 0.35와 문턱 없음으로 고정했다. [선택 기록](selection.json)의 음수는 문턱 사용을 표시한다. 기본 1,600개 및 스트레스 800개 지형은 동일 생성기 계열의 새 키다. 과거 시험, 학습, 검증, 기본, 스트레스 간 키 중복은 없다.
- [원자료](test.csv.gz) 281,600행과 [스트레스](shift.csv.gz) 140,800행에서 deadline=0은 기한과 무관한 경로를 나타낸다. 네 기한으로 재채점한다. 전달 실패는 DDR·PDR의 분모에 포함하며 지연 통계에서는 제외한다. 지형별로 시드·기한·HELLO 조건을 평균하고 16개 층 내 대응 복원추출을 10,000번 했다. 신뢰구간은 고정된 시드 평균의 지형 변동만 반영한다. PDR과 바이트 차이는 개별 구간이다.
- 기존 RDQN과 GAT 가중치는 Colab A100에서 학습했다. Evo는 지역 Q표, Stop은 교차 적합 앙상블이다. [기존 실행 해시](../Onward_Comparison/a100/runtime.json)와 원자료를 함께 보관했다. 새 CDF 훈련과 13개 정책 추론은 Windows CPU에서 했다. [이전 결과 재생](agreement.json) 3,328건 중 3,327건은 경로까지 일치했다. [한 건의 GAT 경로 차이](replay_diff.csv)는 양쪽 모두 실패였고 원인은 미확정이다.
- [Evo-QGeo](https://www.mdpi.com/2504-446X/10/2/150)와 RDQN-HERP는 [저장소 변형판](../../implementations/lite_globe/baselines/README.md)이고 GAT는 구조 대조다. 기존 Evo 실험의 [Q 계수 민감도](../Onward_Comparison/a100/evo_diagnostic_summary.csv)가 컸다. [TLQ-Geo](https://link.springer.com/article/10.1007/s44443-026-01229-w)의 PDR·지연·오버헤드 지표, [기한과 자원 비용](https://arxiv.org/abs/2603.04353), [휴리스틱과 학습의 결합](https://arxiv.org/abs/2609.03590), [가치 분류](https://proceedings.mlr.press/v235/farebrother24a.html)를 참고했다. 비교 범위와 7개 원문 링크는 보고서 13쪽에 있다.

## 실행

저장소 루트에서 Python 3.13을 사용했다. [검증 환경](../../implementations/echo_cdf/requirements.txt)의 주요 패키지를 설치한다. 기존 모델의 단일 경로 재생과 통계 분석은 NumPy와 pandas로 가능하다. 그래프는 Matplotlib, PDF 재생성에는 Chrome 또는 Playwright Chromium 및 한글 글꼴이 필요하다.

```bash
python -m pip install -r implementations/echo_cdf/requirements.txt
python -B -m implementations.echo_cdf --index 1584 --deadline 25 --seed 42
python -B -m implementations.echo_cdf --index 2376 --deadline 25 --seed 42
python -B -m unittest discover -s tests/echo_cdf -q
python -B -m unittest discover -s tests/onward -q
python -B -m unittest discover -s tests/onward_compare -q
```

다음 명령은 저장된 선택을 유지하고 새 디렉터리에서 모델을 다시 학습하거나 추론한다. Windows PowerShell과 POSIX 셸에서 같은 Python 명령을 쓴다. 속도 재현을 위해 BLAS·OpenMP 스레드 수는 각각 1로 지정했다. 5개 프로세스가 부담되면 --jobs 1을 사용한다.

```bash
python -B -m implementations.echo_cdf.train --out tmp/echo-rerun --jobs 5
python -B -m implementations.echo_cdf.experiment dev --out tmp/echo-rerun --jobs 5
python -B -m implementations.echo_cdf.experiment test --out tmp/echo-rerun --jobs 5
python -B -m implementations.echo_cdf.experiment shift --out tmp/echo-rerun --jobs 5
```

다음 명령은 보관본의 원자료로 표·그래프·보고서를 갱신한다. 보관된 모델로 전체 시험을 다시 실행하려면 별도 체크아웃에서 위 명령 중 test와 shift에 --out review/EchoCDF를 사용한다. audit는 과거 경로 차이, 시간 측정, 예측 신뢰도를 재생성한다. 측정 시간은 환경에 따라 달라진다. experiment replay는 완전 일치용 엄격 검사이므로 공개된 GAT 차이도 실패로 보고한다. 결과가 달라진 경우 보고서의 해석과 수치도 검토해야 한다.

```bash
python -B -m implementations.echo_cdf.analyze
python -B -m implementations.echo_cdf.audit
python -B -m implementations.echo_cdf.figures
python -B -m implementations.echo_cdf.dashboard
python -B -m implementations.echo_cdf.report
```

[전체 수치](metrics.csv) · [기한별](deadline.csv) · [조건별](cells.csv) · [시드별](seeds.csv) · [대응 구간](bootstrap.csv) · [공통 성공](paired.csv) · [개별 송신](example_attempts.csv) · [학습 이력](models/training.json) · [시간 측정](timing.csv) · [확률 보정](calibration.csv)
