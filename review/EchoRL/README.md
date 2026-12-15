# Echo-RL · ns-3 비대칭 UAV 패킷 전달 정책 재학습

[14쪽 PDF 보고서](../../output/pdf/EchoRL-NS3.pdf) · [오프라인 HTML](report.html) · [그래프 원본](figures/) · [실험 코드](../../implementations/echo_rl/) · [검증 코드](../../tests/echo_rl/)

**전달 기한과 송신량을 함께 고려하면 MC-1 Short를 다음 검증 후보로 권한다.** 주 시험에서 선택한 MC-2는 기존 Adaptive와의 8 ms 정시 전달률 차이가 +0.49%p였고 보정 구간은 [−0.75, +1.81]%p였다. 이후 새 지형에서 MC-1 Short는 동일 타이머와 방송 한도의 Light Short보다 64개를 더 정시에 전달했다. Fast가 정시 전달률에서는 0.13%p 앞섰다.

## 비교 결과

[주 시험 계획](PLAN.md)의 256개 지형과 [추가 검증 계획](FOLLOWUP.md)의 256개 지형은 서로 겹치지 않는다. 두 시험 사이의 절대 수치를 직접 빼지 않는다. 아래 표는 고정 10%·25%와 변동 25% 방향 차단의 평균이다. 각 시험의 정책당 9,216개 주입을 썼다.

| 시험 | 정책 | DDR 8 ms % | PDR % | p95 ms | 중복/100 | PHY 송신 ms/개 | J/정시 |
|---|---|---:|---:|---:|---:|---:|---:|
| 주 시험 | Adaptive | 62.90 | 64.88 | 7.40 | 19.24 | 5.78 | 9.12 |
| 주 시험 | Light | 62.90 | 64.92 | 7.51 | 19.14 | 5.81 | 9.12 |
| 주 시험 | Fast | 63.82 | 65.83 | 7.51 | 24.24 | 6.40 | 8.99 |
| 주 시험 | MC-1 | 63.93 | 65.79 | 7.49 | 17.40 | 5.82 | 8.98 |
| 주 시험 | MC-2 | 63.39 | 65.84 | 7.59 | 16.59 | 5.63 | 9.05 |
| 추가 검증 | Adaptive | 65.02 | 67.39 | 7.51 | 19.27 | 5.94 | 8.83 |
| 추가 검증 | Fast | 65.66 | 68.23 | 7.55 | 25.15 | 6.59 | 8.74 |
| 추가 검증 | MC-1 | 65.31 | 67.56 | 7.45 | 17.86 | 5.96 | 8.79 |
| 추가 검증 | Light Short | 64.83 | 66.93 | 7.51 | 18.44 | 5.94 | 8.85 |
| 추가 검증 | MC-1 Short | 65.53 | 67.37 | 7.15 | 17.51 | 6.00 | 8.76 |

![추가 지형에서의 정책 비교와 보정 구간](figures/confirmation.png)

- 주 시험은 14개 정책 × 5개 채널 × 256개 지형이다. MC-1과 Light 차이는 +1.031%p [+0.304, +1.823]였다. MC-2와 같은 방송 한도의 Rule-2 차이는 +0.119%p [−1.167, +1.443]였다. [정책 전체](asymmetric.csv)와 [대응 구간](paired_hard.csv)을 참조한다.
- 추가 검증은 6개 정책 × 5개 채널 × 256개 지형이다. MC-1 대 Light는 +0.488%p [−0.098, +1.074]였다. MC-1 Short 대 Light Short는 +0.694%p [+0.119, +1.270]였다. MC-1 Short 대 MC-1은 +0.217%p [−0.282, +0.760]였다. [정책 전체](confirm_asymmetric.csv)와 [대응 구간](confirm_intervals.csv)을 참조한다.
- 위 구간은 지형을 단위로 8층 대응 bootstrap 10,000회, 각 시험 내 DDR 대조 4개와 5개에 대해 각각 Bonferroni 가족 신뢰수준 95%를 썼다. [후속 탐색](confirm_exploratory.csv)은 개별 95%다. MC-1 Short의 Light Short 대비 변동 25% 차단 이득은 +2.25%p, 고정 25% 차단 손실은 −0.55%p다. 고정 차단의 실패 기억을 개선할 필요가 있다.
- 각 패킷은 최초 수신만 전달로 집계한다. p95는 수신 성공에 조건부다. J/정시는 준비 구간을 포함한 3.5초, 24개 장치의 무선 에너지 총합을 정시 전달 수로 나눈 값이다. 비행·CPU 비용은 제외했다. AODV와 OLSR은 IPv4/UDP·ARP를 쓰며 전용 L2 방식과 초기 위치 및 주소 정보가 다르다. 단일 흐름이며 외부 논문 성능값이나 실비행 측정값은 포함하지 않았다.

## 학습 및 파일 해석

기존 Echo-CDF 인코더 5개의 입력을 144개로 확장하고 세 행동의 Monte Carlo 반환값을 추정하도록 모든 층을 재학습했다. 학습 시 원래 ns-3 이벤트와 난수 상태를 복제하고 한 행동만 바꿔 분기한 뒤 같은 정책으로 계속 전달한다. 평가와 추론에서는 추가 분기를 만들지 않는다. 사용한 모델과 실제 인자는 [selected.json](selected.json)에 있다.

| CSV 식별자 | 보고서 표기 | 가중치 | 분기별 방송 한도 | 여유값 | 타이머 |
|---|---|---|---:|---:|---|
| q1 | MC-1 | models/q1.dat | 1 | 0.10 | 기본 |
| q2 | MC-2 | models/q1.dat | 2 | 0.04 | 기본 |
| mode / rank | Mode only / Relay only | models/q1.dat | 2 | 0.04 | 기본 |
| short | MC-1 Short | models/q1.dat | 1 | 0.10 | 가변분 1/4 |
| rapid | Light Short | 규칙 | 1 | 해당 없음 | 가변분 1/4 |

가중치 파일의 숫자는 학습 회차이고 정책의 숫자는 방송 한도다. 2차 학습 파일 models/q2.dat도 저장했으며 [검증 점수](selection.csv)에 따라 1차 모델을 선택했다.

- [학습 통계](rollouts.csv)와 [학습 이력 1차](models/train1.json) 및 [2차](models/train2.json)를 제공한다. round1.bin.gz와 round2.bin.gz는 little-endian float32 160개씩이다. 열 0~2는 지형 시드·채널 순번·방송 한도, 3~146은 특징, 147~155는 기본·대안·방송별 지연(ms)·시도·중복, 156~159는 패킷 순번·결정 인덱스·실제 행동·행동 마스크다. 지연 −1은 선택 불가, 0은 미도착이다.
- round1/round2는 훈련, valid1/valid2/controls는 검증, reference/learned는 주 시험, confirm/short는 추가 검증이다. 각 CSV.GZ의 d0~d11은 최초 도착까지의 나노초이고 0은 미전달이다. 각 지형 키 표에는 3차원 궤적 SHA-256을 넣었다.
- [채널별 지표](metrics.csv), [지형·속도별 지표](cells.csv), [추가 검증 채널별 지표](confirm_metrics.csv), [실험 코드와 데이터 해시](manifest.json)를 제공한다. manifest의 실행 파일 해시는 이번 실행 환경의 기록이다.

## 재현

저장소 루트에서 실행한다. 아래 스크립트는 EchoRL의 집계 파일을 다시 쓰므로 변경 사항이 없는 별도 체크아웃에서 실행하면 원본과 비교하기 쉽다. 실제 훈련 및 분석 환경은 Windows Python 3.13.7, PyTorch 2.15.0 CPU, NumPy 2.3.5, pandas 2.3.3, Matplotlib 3.11.2다. 시뮬레이션은 WSL Ubuntu 26.04의 ns-3 3.46-2와 g++ 15.2.0으로 실행했다.

### 보관 자료 검산

```bash
python -B -m unittest discover -s tests/echo_rl -v
python -B -m implementations.echo_rl.analyze
python -B -m implementations.echo_rl.figures
```

PDF와 HTML은 Playwright, Chrome 또는 Chromium, PyMuPDF와 맑은 고딕이 있는 Windows에서 아래 명령으로 생성했다. 본문은 이 실험 결과에 맞춰 작성되어 있다.

```bash
python -B -m implementations.echo_rl.report
```

### 저장한 ns-3 학습 자료로 재훈련

```bash
python -B -m implementations.echo_rl.fit 1
python -B -m implementations.echo_rl.fit 2
python -B -m unittest discover -s tests/echo_rl -v
```

동일 Windows CPU 환경의 별도 디렉터리에서 두 회차 모델과 학습 이력이 바이트 단위로 일치했다. 연산 라이브러리와 플랫폼에 따라 부동소수점 차이가 생길 수 있다.

### Linux에서 ns-3 실행

Linux x86-64, POSIX fork, C++20, pkg-config, libns3-dev 3.46, libgsl-dev 및 위 Python 의존성을 사용한다. 전체 순서는 [reproduce.sh](../../implementations/echo_rl/reproduce.sh)에 있다. 기본 실행은 훈련 자료 수집, 학습, 검증, 선택, 두 평가, 집계와 그림 생성을 수행한다. FROZEN=1은 보관된 두 가중치로 검증 및 평가부터 실행한다. 아래 두 명령 중 한 가지를 선택한다.

```bash
JOBS=8 bash implementations/echo_rl/reproduce.sh
FROZEN=1 JOBS=8 bash implementations/echo_rl/reproduce.sh
```

원본 실험은 위 단계를 WSL과 Windows로 나누어 실행했다. 단일 Linux 환경에서 전체 스크립트를 처음부터 끝까지 재실행한 기록은 없다. 동결한 선택 기록과 모델 해시가 달라지면 select_model.py가 중단한다. 환경에 따른 변경은 원본과 별도 실험으로 관리한다. 평가 결과가 이미 있는 실행 디렉터리 D에서는 아래와 같이 원본 140개와 후속 60개 시뮬레이션, 두 회차의 학습 분기를 검산한다.

```bash
python3 -B tests/echo_rl/replay.py "$D"
```

## 참고 문헌

[Rollout Sampling Approximate Policy Iteration](https://arxiv.org/abs/0805.2027)의 시뮬레이션 기반 정책 개선과 [Drones 2026, 10(2), 145](https://www.mdpi.com/2504-446X/10/2/145)의 이동·성능 지표를 참고했다. 무선 모델의 근거는 [ns-3 Wi-Fi](https://www2.nsnam.org/docs/models/html/wifi-design.html)와 [Energy Framework](https://www2.nsnam.org/docs/models/html/energy.html)다.
