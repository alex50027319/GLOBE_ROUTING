# Echo-CDF 1 B 튜닝과 통신 에너지 비교

[한글 보고서 14쪽](../../output/pdf/EchoCDF-Energy.pdf) · [오프라인 HTML](report.html) · [그림 9종 PNG 및 편집용 SVG](figures/) · [학습·실험 코드](../../implementations/echo_energy/) · [주 실험 계획](PLAN.md) · [후속 실험 계획](FOLLOWUP.md)

## 결론

기존 1 B 정책을 보존하고 수신 캐시와 후보 처리 방식을 바꾼 뒤 도착시간 분포를 다시 학습했다. 전송 전에는 실제로 받은 HELLO의 최대 2초 기록과 추정 거리만 사용한다. 상호 수신이 미확인된 이웃도 후보로 쓸 수 있도록 했다. 이 변화는 대칭 채널에서 효과가 크지만 방향별 차단이 지속되면 손실을 키울 수 있다.

| 새 지형에서 다시 추론한 결과 | 기본 기존 | 기본 튜닝 | 스트레스 기존 | 스트레스 튜닝 |
|---|---:|---:|---:|---:|
| DDR | 77.43% | 83.33% | 59.55% | 73.65% |
| PDR | 80.29% | 85.77% | 66.17% | 79.18% |
| 도착 지연 p95 | 31 ms | 30 ms | 44 ms | 37 ms |
| 주입 1건당 통신비 | 126.17 mJ | 125.51 mJ | 128.86 mJ | 127.80 mJ |
| 전달 1건당 통신비 | 157.15 mJ | 146.34 mJ | 194.74 mJ | 161.40 mJ |
| 정시 도착 1건당 통신비 | 162.95 mJ | 150.62 mJ | 216.39 mJ | 173.51 mJ |

![기존 모델, 새 모델, 상호 수신 조건, 수동 규칙 비교](figures/ablation.png)

- 기존 후보 집합과 비교한 정시 전달률 차이는 기본 +5.90%p, 스트레스 +14.10%p다. 기존 모델에 새 후보 처리를 그대로 적용하면 새 모델의 차이는 각각 −0.022%p와 +0.281%p로 줄었다. 두 개별 95% 구간 모두 0을 포함한다. 후보 선정의 효과가 컸다.
- 같은 후보를 쓰는 10개 방법 중 튜닝 모델의 정시 1건당 통신비가 가장 낮았다. 기존 1 B 모델도 후보를 공유하면 기본 DDR이 83.35%였다. 같은 조건의 학습기 간 격차는 작고, 학습 경험 수와 입력이 방법별로 달라 구조만의 우위는 입증되지 않았다.
- 통신 에너지는 [Drones 2026 식 14~19](https://www.mdpi.com/2504-446X/10/5/336)의 계수를 사용했다. 모든 시도의 송신과 반경 안의 수신, ACK, HELLO 방송·청취, 고정 위치 서비스 비용을 반영했다. 대기·기체 추진·CPU·실제 MAC은 제외했다. 기준 부하는 초당 1개 패킷이며 1초 비용 창을 적용했다. 비행시간과 배터리 수명은 미측정이다.
- [RLFR](https://doi.org/10.1109/TCOMM.2024.3409561)과 [TLQ-Geo](https://link.springer.com/article/10.1007/s44443-026-01229-w) 등 원문 수치는 [외부 자료](literature.csv)에 정리했다. 위 표와 직접 합산하지 않았다. 같은 시뮬레이터의 Evo-QGeo·RDQN-HERP는 저장소 변형판이고 GAT-GRU-DDQN은 구조 대조다. 원본 모델·기존 실험 파일은 [이전 연구](../EchoCDF/README.md)에 남겼다.
- 주 시험에서 약점을 발견한 뒤 [별도 지형의 재시도 분산](followup_summary.csv)을 추가했다. 10% 고정 방향 차단에서 같은 튜닝 모델 대비 DDR이 기본 +8.49%p, 스트레스 +7.21%p였다. 차단이 없을 때는 각각 −0.13%p, −0.50%p였다. 기본 25% 차단에서는 상호 수신 전용이 더 나았다. 고정 차단 확률은 진단용 실험 파라미터이며 정책은 모르고 동작한다.

## 재현

저장소 루트에서 Python 3.13과 [기존 CPU 분석 환경](../../implementations/echo_cdf/requirements.txt)을 사용한다. 보고서 렌더링은 Chrome 또는 Playwright Chromium과 한글 글꼴을 사용한다. 단일 패킷 검증은 별도 GPU나 인증이 필요 없다.

```bash
python -B -m implementations.echo_energy --index 35 --deadline 25 --seed 42
python -B -m unittest discover -s tests/echo_energy -q
python -B -m unittest discover -s tests/echo_cdf -q
python -B -m unittest discover -s tests/onward -q
python -B -m unittest discover -s tests/onward_compare -q
```

전 과정을 실행하면 이 디렉터리의 실험 파일이 갱신된다. 보관된 결과와 비교하려면 별도 체크아웃을 쓴다. 아래 순서에서 학습을 생략하면 배포한 모델을 사용한다. 원자료만 다시 집계하려면 analyze와 followup_stats부터 실행한다. OMP_NUM_THREADS, MKL_NUM_THREADS, OPENBLAS_NUM_THREADS는 각각 1을 사용했다.

```bash
python -B -m implementations.echo_energy.tune --jobs 5
python -B -m implementations.echo_energy.evaluate --jobs 5
python -B -m implementations.echo_energy.evaluate --jobs 5 --directed
python -B -m implementations.echo_energy.recover --jobs 5
python -B -m implementations.echo_energy.analyze
python -B -m implementations.echo_energy.followup_stats
python -B -m implementations.echo_energy.figures
python -B -m implementations.echo_energy.report
```

후보가 k개이고 노드 N개, 신경망 가중치 P개일 때 후보·집합 특징과 점수 계산은 O(kN + kP), 공통 정렬은 O(k log k)다. 상수 개수의 재시도는 이 차수를 유지한다. 전역 최적성 보장은 없다. 설정 선택 기록은 [캐시](cache_dev.csv), [순위 점수](score_dev.csv), [모델·코드 해시](selection.json), [훈련 이력](models/training.json)에서 확인할 수 있다. 열화 조건을 포함해 학습했고 키는 이전 학습·시험 및 새 검증·시험과 분리했다. 실제 미학습 이동 가족에 대한 전이 실험은 아니다.

## 결과 파일과 단위

| 파일 | 구성 |
|---|---|
| [주 시험](trials.csv.gz) · [방향 차단](directed.csv.gz) | 700,800행과 326,400행. deadline=0인 기한 독립 정책은 4개 기한으로 재채점 |
| [후속 시험](followup.csv.gz) · [구간](followup_intervals.csv) | 독립 지형 1,600개의 768,000행과 개별 95% 대응 구간 |
| [비교표](metrics.csv) · [주 대조](intervals.csv) | original, expanded, mutual의 조건별 값. 4개 주 대조만 가족 95% 구간 표시 |
| [조건](cells.csv) · [기한](deadlines.csv) · [속도](speed.csv) · [시드](seeds.csv) | 각 조건의 DDR, PDR, 홉·지연 및 통신 에너지 |
| [방향성 대조](asymmetry.csv) · [비용 민감도](cost_sensitivity.csv) | 전체 시험에서 동일한 부분집합을 재생한 결과와 송신 출력·제어비 분할 가정 |
| [파일 해시](manifest.json) | 주 시험 원자료 및 주요 결과의 SHA-256 |

air_mj는 데이터와 ACK의 통신 에너지, control_mj는 HELLO와 위치 서비스, total_mj는 두 값의 합이다. constant_mj는 150 m 고정 출력에서 데이터와 ACK의 비용이다. radio_per_delivery와 radio_per_ontime은 각각 주입한 네트워크 전체 통신 에너지를 최종 및 기한 내 도착 수로 나눈 mJ 단위 값이다. delay_ms와 p95_ms는 성공한 패킷의 지연이다. 지연 미정은 결측으로 남긴다. 10,000회 재표집 때 지형의 반복 조건과 시드를 함께 묶었다.
