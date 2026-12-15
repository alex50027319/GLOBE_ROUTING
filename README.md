# SwitchGLOBE

**Echo-CDF 통신 에너지 튜닝**　[기법·재현 절차](review/EchoEnergy/README.md) · [성능 및 에너지 보고서 PDF](output/pdf/EchoCDF-Energy.pdf) · [공통 시뮬레이터 결과](review/EchoEnergy/metrics.csv)

**2026-12-15 후속 연구**　[Echo-CDF 설계와 재현 명령](review/EchoCDF/README.md) · [13개 정책 비교 보고서 PDF](output/pdf/EchoCDF.pdf) · [조건별 결과](review/EchoCDF/cells.csv)

기존 SwitchGLOBE는 그대로 유지했다. 후속 연구는 단일 목적지 3D 패킷 시뮬레이터에서 1 B 거리 벡터와 기한별 도착 확률을 평가한다.

SwitchGLOBE는 동적 FANET에서 사용하는 **Global-to-Local policy distillation +
predictive risk switching** 라우팅 알고리즘이다. 연구 개발 당시 Phase 12로 불렸던
정책을 최종 알고리즘으로 고정하고, Phase 번호 대신 재현 가능한 학습 계보와 최종
실행 진입점을 중심으로 프로젝트를 정리했다.

Global Teacher는 전체 그래프를 관측하며 PPO로 학습된다. 배포 정책은 전역 그래프를
사용하지 않고 1-hop 관측만 사용한다. Teacher 지식은 Geo-Residual Student와
Predictive Student에 offline knowledge distillation으로 전달되며, SwitchGLOBE는 현재
후보의 margin·link lifetime·onward lifetime 위험에 따라 두 Student를 선택한다.

## 프로젝트 구조

```text
.
├── implementations/lite_globe/
│   ├── env/                    # FANET 환경, 이동성, 링크와 관측
│   ├── models/                 # PPO Teacher, local Students, SwitchGLOBE
│   ├── algorithms/             # PPO, KD, 선택적 local fine-tuning
│   ├── data/                   # Teacher rollout과 grouped split
│   ├── scenarios/              # 학습·보정·OOD·routing-hole 시나리오
│   ├── evaluation/             # PDR, delay, energy, 통계와 표/그림
│   ├── baselines/              # GPSR 및 외부 학습형 routing baseline
│   ├── experiments/            # 필요한 학습 계보(7, 8, 11, 12)
│   ├── config/                 # 계보별 설정과 switchglobe.yaml
│   ├── colab/switchglobe.ipynb
│   ├── run_switchglobe.py      # 최종 알고리즘 진입점
│   └── run_external_comparison.py # 외부 baseline 비교 진입점
├── scripts/
│   ├── train_switchglobe_pipeline.py
│   ├── package_switchglobe_colab.py
│   └── package_external_comparison_colab.py
├── tests/lite_globe/           # 보존된 구현에 대응하는 테스트
├── docs/
│   ├── method_history.md       # Phase 1~12 개발 계보와 채택/제외 결정
│   ├── paper_method_summary.md # 코드와 수식의 대응 관계
│   └── simulation_protocol.md  # 외부 비교·ablation 지표와 통계 계약
├── submission/ad_hoc_networks_overleaf/ # SwitchGLOBE 논문 초안
└── README_SWITCHGLOBE_COLAB.md
```

## 설치와 검증

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lite-globe.txt
python -m pip install -e .
pytest tests/lite_globe
```

## 처음부터 학습

```bash
python scripts/train_switchglobe_pipeline.py --device cpu --smoke --resume
python scripts/train_switchglobe_pipeline.py --device auto --resume
```

재현 계보는 PPO/KD foundation(역사적 Phase 7), Geo-Residual Student(Phase 8),
Predictive Student(Phase 11), SwitchGLOBE calibration/evaluation(Phase 12) 순서다.

## 기존 checkpoint로 최종 단계만 실행

```bash
python -m implementations.lite_globe.run_switchglobe \
  --device auto \
  --resume \
  --phase8-checkpoint-dir artifacts/switchglobe/training/geo_residual/checkpoints \
  --phase11-checkpoint-dir artifacts/switchglobe/training/predictive/checkpoints \
  --output-dir artifacts/switchglobe/final
```

Phase 12/11/8이라는 내부 이름은 기존 checkpoint와 연구 계보를 검증하기 위해 일부
모듈에 남겨 두었다. 공개 알고리즘명, 최종 checkpoint, 결과 표·그림에서는
`SwitchGLOBE`를 사용한다.

## 외부 baseline 비교

최종 SwitchGLOBE checkpoint와 AODV, OLSR, Greedy Geographic,
Evo-QGeo (Adapted), RDQN-HERP (Adapted), GAT-GRU-DDQN을 동일
seed·scenario에서 비교한다. IQMR과 DRAMA-inspired Graph-DQN은 optional legacy다.

```bash
python -m implementations.lite_globe.run_external_comparison \
  --device auto \
  --resume \
  --switchglobe-checkpoint-dir artifacts/switchglobe/final/checkpoints \
  --output-dir artifacts/external_comparison
```

Colab bundle과 실행법은 `README_BASELINES_COLAB.md`를 따른다. baseline suite는
SwitchGLOBE 학습 계보와 분리되며 제안기법의 weight를 변경하지 않는다.

## 연구 무결성

- smoke 결과와 full 결과를 합치지 않는다.
- 5개 training seed와 동일한 paired evaluation seed를 확인한다.
- 원고의 수치는 raw CSV, manifest, 집계 통계가 일치할 때만 반영한다.
- Phase 13/P+는 최종 알고리즘에서 제외되었으며 이 브랜치의 주장을 뒷받침하지 않는다.
