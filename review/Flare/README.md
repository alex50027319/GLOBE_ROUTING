# AsymHop 실험 기록

2026년 12월 15일. 내부 계획과 경로의 Flare는 개발 당시 명칭이다. 논문과 보고서에서는 AsymHop으로 통일했다. 연구의 대상은 주어진 이동 궤적에서의 통신 패킷 전달이다.

* [국문 보고서](../../output/pdf/AsymHop-NS3.pdf)와 [3개 투고 형식](../../output/AsymHop)을 함께 제공한다. 각 원고는 동일 연구의 대체 투고본이다. 저자 최종 검토와 교신 정보, 기여도, 연구비, 이해상충이 미확정이다. 실제 투고나 비행은 수행하지 않았다.
* [고정 방향 차단 비교](comparison.html)와 [문헌 설정별 비교](transfer.html)는 내려받아 브라우저에서 열면 지표와 실험군을 바꿀 수 있다. [그림 원본](figures)은 PDF, SVG, PNG로 제공한다.
* [알고리즘과 실행 코드](../../implementations/flare) 및 [테스트](../../tests/flare)를 참조한다. 논문은 [IEEE Access](https://ieeeaccess.ieee.org/authors/preparing-your-article/), [Drones](https://www.mdpi.com/journal/drones/instructions), [Sensors](https://www.mdpi.com/journal/sensors/instructions) 형식으로 각각 작성했다. ZIP 최상위의 main.tex를 pdfLaTeX으로 컴파일한다.

## 핵심 판정

| 비교 | AsymHop | 기준 | 차이 |
| --- | ---: | ---: | ---: |
| 고정 10% 차단, DDR8 대 Fast | 78.060% | 76.615% | +1.445%p |
| 고정 25% 차단, DDR8 대 Fast | 65.169% | 61.576% | +3.594%p |
| 고정 평균, DDR8 대 Fast-R | 71.615% | 70.866% | +0.749%p |
| 17개 문헌 설정, PDR 대 Evo-A-R | 97.341% | 96.835% | +0.506%p |
| 17개 문헌 설정, DDR8 대 Evo-A-R | 95.388% | 90.757% | +4.631%p |

Fast는 원래 저장소의 지연 분포 기반 정책이다. Fast-3는 방송 한도만 바꾼 대조군이며 Fast-R은 새 수신자 경쟁과 복구를 더했다. 모두 내부 구현이다. 고정 차단의 Fast-R 대조는 95% 구간에 0을 포함한다. Fast 대비 패킷당 총 송신시간은 11.2% 증가했다. SwitchGLOBE는 원본 체크포인트가 없어 5개 시드의 라벨과 예측 계수로 복구했다. 과거 원본 집계는 historical.csv에 별도로 보존했다. SG-Now는 진단 목적으로만 현재 그래프를 읽는다.

## 원자료와 판정 규칙

1. [PLAN.md](PLAN.md), selected.json, development.csv에 내부 계획과 선택 결과를 보존했다. 외부 사전등록은 없다. train, dev, test 키는 640, 128, 640개다. train2와 train3의 압축 바이너리는 160개 little-endian float32 단위다. 순서대로 지형 시드, 채널, 방송 한도, 입력 144개, 행동별 지연·시도·중복 3개씩, 패킷 순번, 개입 위치, 선택 행동, 마스크다. 불가능한 행동의 지연은 음수이며 미도착 지연은 0이다.
2. reference, short, proposed, switch, matched, native, literature의 압축 CSV는 총 36,480행이다. d0부터 d11은 나노초 단위 첫 도착 지연이다. 미도착은 0으로 저장하고 정시 성공은 0보다 크고 8,000,000 이하인 경우만 센다. 12개 패킷 전체가 분모다. [paired.csv](paired.csv)의 primary 두 줄만 주 대조다. 8층 지형 단위 20,000회 재표집과 2개 대조에 대한 Bonferroni 보정을 적용했다. 나머지 구간은 탐색적이다. matched와 literature는 시험 결과 확인 뒤 추가했다.
3. profiles.csv.gz에는 외부 설정 2개에 대한 10개 정책 × 10회가, sweep.csv.gz에는 추가 설정 16개에 대한 8개 정책 × 10회가 들어 있다. 이 1,480회에는 222,000개를 주입했다. [transfer.csv](transfer.csv)는 기본값, [sweep.csv](sweep.csv)는 중복 없는 17개 조건, [sweep_mean.csv](sweep_mean.csv)는 동일 비중 평균이다. 같은 반복 번호의 모든 설정을 묶어 20,000회 재표집했다. 17개 설정의 8개 정책은 204,000개 주입으로, 위 222,000개의 부분집합이다. 정책 코드는 mc가 AsymHop, fr이 Fast-R, evo가 Evo-A, evor이 Evo-A-R이다. 단기 실험에서는 AsymHop 코드가 learn이다.
4. [Evo-QGeo](https://doi.org/10.3390/drones10020150) 표 1의 40대, 800 m 정육면체, 반경 350 m, 최고 20 m/s를 중심으로 네 요인을 한 번에 하나씩 바꿨다. 802.11b, 120초, 25 B, 250 bit/s, 3초 HELLO, 10회 반복을 맞췄다. 384 kHz 대역폭, 저자 코드, 시드와 HIL은 재현하지 못했다. PHY 1 Mb/s, 무정지 RWP, 최저 1 m/s, 방향별 100 ms 페이딩과 패킷 주입 시 목적지 갱신은 구현 선택이다. Evo-A는 논문의 수식과 비콘에 기초한 변형판이다. 원문의 정확한 우회 영역, Q 교환, 수신율 창, 학습 계수와 탐색 정책은 일치하지 않는다. Geo는 GPSR의 전진 원리만 참고했다. R은 각 대조군에 새 복구를 덧붙인 조건이다. 원문의 ETX나 하드웨어 성능을 추정하지 않았다.
5. [QEHLR](https://doi.org/10.3390/drones7070459) 표 6은 무선·이동 조건을 참고했다. 25대, 500 m 정육면체, 802.11g, 이상적 속도 제어기, Friis, 13.9 m/s, 5초 초기화를 사용했다. 버전은 ns-3.33에서 3.46으로 달라졌다. 120초간 512 B를 0.8초마다 보내며 지리 탐색 반경은 870 m다. 자체 방식은 링크 계층에 28 B를 더하며 AODV와 OLSR은 UDP/IP를 사용한다. QEHLR 정책은 구현하지 않았다. AsymHop은 1,500개 모두 직접 전송해 학습 판단이 0회다.
6. 원문 설정의 event_uj는 원문의 HELLO 송수신과 데이터 송수신 단가를 사용한 실행당 별도 추정치다. joules는 ns-3 무선장치의 전체 상태 에너지다. 양쪽 모두 추진 및 CPU 전력은 제외한다.

## 재검산

저장소 루트에서 실행한다. 기본 검사는 파일을 바꾸지 않는다. 재집계와 전체 재실행은 결과를 다시 쓰므로 별도 체크아웃을 권장한다.

```bash
python -B -m unittest discover -s tests/flare -v
python -B -m implementations.flare.analyze
python -B -m implementations.flare.profile_stats
python -B -m implementations.flare.figures
python -B -m implementations.flare.chart
python -B -m implementations.flare.transfer_plot
python -B -m implementations.flare.report
```

ns-3.46-2와 g++ C++20은 WSL에서 사용했다. PyTorch CPU 학습과 집계는 Windows Python 3.13에서 수행했다. 집계에는 numpy, pandas, torch, matplotlib가 필요하다. 국문 보고서는 Playwright Chromium 또는 Chrome, PyMuPDF와 한글 폰트가 필요하다. 저장된 원자료를 다시 읽어 새 가중치와 시뮬레이터 16회 결과의 일치를 확인했다.

리눅스용 통합 명령은 단계별로 실행한 명령에서 구성했다. 이 래퍼 전체를 별도의 리눅스 환경에서 처음부터 끝까지 다시 돌린 것은 아니다. 동결 선택 해시가 달라지면 다른 모델을 같은 시험 결과로 취급하지 않도록 중단한다. 버전·연산 환경에 따른 부동소수점 차이를 먼저 확인한다.

```bash
JOBS=6 bash implementations/flare/reproduce.sh
REFIT=1 JOBS=6 bash implementations/flare/reproduce.sh
```
