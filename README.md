# 수리부속 최적 재고관리 (캡스톤)

군용 항공기 수리부속의 **부품 × 기지별 재고 정책**(주문주기, 주문량, 재주문점·목표재고·안전재고)을 정합니다.
부품을 고정주문비용 × 수요 변동(CV²)으로 네 그룹으로 나누고, 그룹마다 다른 재고 모델을 적용합니다.
설계 기준은 [CLAUDE.md](CLAUDE.md)입니다. 지금 쓰지 않는 파일(처음 만든 KNN 분류기, 5~7단계 실험, 이전 흐름도)은 [X/](X/README.md)에 보관했습니다.

> 발표 자료는 바로 아래 **발표용 요약**과 맨 끝의 **프로젝트 진행 이력**을 바탕으로 만들면 됩니다. 수치는 모두 2026-11-26 새 K 데이터 기준이며, 웹 검증 기록 `results/web_runs/20261202_103251`과 같습니다(비교 기준 ② 표준 모델 통일 포함).

## 발표용 요약 (슬라이드 순서)

### 1. 문제와 목표
- **대상**: 군용 항공기 수리부속 300종 × 기지 6곳 = **1,800개 재고 시리즈**
- **문제**: 부품마다 수요 패턴과 주문비용이 다른데, 모든 부품에 같은 규칙(예: 4주치 발주)을 쓰면 어떤 부품은 재고가 남고 어떤 부품은 품절이 납니다.
- **아웃풋 3종**: 주문주기(주), 주문량(개), 재고량(재주문점 s · 목표재고 S · 안전재고)
- **가설**: 부품을 특성별로 나눠 각자 맞는 재고 모델을 쓰면 목표 충족률을 지키면서 단일 모델보다 총비용이 줄어든다.

### 2. 데이터
| 데이터 | 규모 | 쓰임 |
|---|---|---|
| 부품 표 `parts_master_ordering_cost.csv` | 300종: 단가, 리드타임, 중요도 A/B/C, 고정주문비용 K | 분류(K), 비용(단가), 목표 충족률(등급) |
| 소비 이력 `supply_chain_history.csv` | 주별 소비량 280,800행 (2022-01 ~ 2024-12, 156주) | 수요 평균·변동, 시뮬레이션 |
| 발주 기록 `purchase_orders.csv` | 29,666건 | 실측 리드타임 |

- **시간 기준 분할**: 학습 2022~2023(104주), 시험 2024(52주). 학습에서 정한 값은 시험에서 다시 맞추지 않습니다(누수 금지).
- **고정주문비용 K** (11/26 교체): C등급 157종은 0, A·B등급 143종은 5.19~190.33(중앙값 37.18)

### 3. 방법: 2개 축으로 4그룹 → 그룹별 모델
```
          CV² 높음 (들쭉날쭉)          CV² 낮음 (꾸준)
K 높음 │ 나 (Q1) 170개 → sS          │ 라 (Q4) 688개 → EOQ
K 낮음 │ 가 (Q2) 263개 → SafetyBase  │ 다 (Q3) 679개 → BaseStock
```
- **X축 고정주문비용 K**: ε = 0.05 × 양수 K 중앙값 = 1.86 초과면 높음
- **Y축 수요 변동 CV²**: 수요 > 0인 주의 (표준편차/평균)², 0.49 이상이면 높음(Syntetos 기준)

| 그룹 | 특성 | 모델 | 고른 이유 |
|---|---|---|---|
| 가 | 주문비 0, 변동 큼 | SafetyBaseStock | 주문비가 없으니 매주 보충. 안전재고는 품절비·보관비 비율로 정함 |
| 나 | 주문비 있음, 변동 큼 | (s,S) | 재고가 s 이하일 때만 S까지 채워 주문 횟수를 줄임 |
| 다 | 주문비 0, 꾸준 | BaseStock | 매주 S까지 채움. S = 과거 누적수요의 분위수 |
| 라 | 주문비 있음, 꾸준 | EOQ | 수요가 안정적이라 경제적 주문량(stockpyl)이 잘 맞음 |

- **안전재고 결정**: 학습 104주 시뮬레이션으로 중요도별 목표 충족률(A 90% · B 85% · C 80%)을 겨우 만족하는 최소 손잡이를 이분탐색합니다.
- **수요 여유 10%**: 최종 계획은 학습 수요 × 1.1로 세웁니다(다음 해 수요 변화 대비).

### 4. 비용 구조 (근거는 '비용 파라미터 설정 근거')
**총비용 = 보관비 + 주문비 + 품절비**
- 보관비: 연 15% × 단가 (자본비용 4.5% + 저장 1% + 진부화 10%, GAO·예타 근거)
- 주문비: 주문 1건마다 부품별 고정주문비용 K
- 품절비: 목표 서비스수준 α에서 역산, b = α/(1−α) × 주당 보관비 (A 9배 · B 5.67배 · C 4배)

### 5. 검증 방법
- 학습으로 정한 계획을 **2024년 52주 실제 수요**에 그대로 적용하는 주간 시뮬레이션
- 비교 기준 두 개(같은 수요·리드타임·비용식)
  - ① **작년 그대로**(`LastYearCopy`): 2023년 같은 주 사용량을 예측으로 복사, 안전재고 없음
  - ② **표준 모델 통일**(전부 EOQ): 교과서 표준 모델인 EOQ를 모든 부품에 적용. 나의 방식과 **같은 조건**(수요 여유 10%, 같은 안전재고 맞추기 규칙)이라 "모델만 다른" 비교
- 공정성을 위해 다른 단일 모델 세 개(전부 sS, 전부 SafetyBaseStock, 전부 BaseStock)도 같은 조건으로 함께 보고

### 6. 핵심 결과 (2024 시험, 1,800 시리즈)
| 방식 | 총비용 | 목표 달성 | 평균 충족률 | 나의 방식은 이 방식보다 |
|---|---|---|---|---|
| **나의 방식 (그룹별 모델)** | **690만** | **73.8%** | **89.1%** | |
| ① 작년 그대로 | 954만 | 17.9% | 63.0% | **총비용 27.6% 낮고, 충족률 26.2%p 높음** |
| **② 표준 모델 통일 (전부 EOQ)** | 695만 | 70.6% | 88.0% | **총비용 0.7% 낮고, 충족률 1.1%p 높음** |

(총비용은 1,800개 합계끼리, 충족률은 평균끼리 비교. "%p"는 충족률 차이이고, 부품 개수 비율이 아닙니다.)

단일 모델 네 개 전체 (같은 조건, 수요 여유 10%)

| 단일 모델 | 총비용 | 목표 달성 | 평균 충족률 | 같은 가용률로 맞췄을 때 나의 방식 |
|---|---|---|---|---|
| **전부 EOQ (표준)** | 695만 | 70.6% | 88.0% | **1.4~2.2% 쌈** |
| 전부 sS | 671만 | 69.4% | 87.8% | 0.9~2.4% 비쌈 |
| 전부 SafetyBaseStock | 731만 | 73.8% | 89.1% | 5.2~5.7% 쌈 |
| 전부 BaseStock | 773만 | 78.5% | 90.5% | 8.8~9.6% 쌈 |

### 7. 결론 (발표 메시지)
1. **예측을 복사하는 방식보다 확실히 낫습니다**: 총비용 27.6% 절감, 목표 달성 17.9% → 73.8%
2. **표준 모델(EOQ)로 통일한 경우보다 비용도 싸고 서비스도 좋습니다**: 같은 조건에서 총비용 0.7% 절감, 목표 달성 70.6% → 73.8%, 충족률 88.0% → 89.1%. 같은 가용률로 맞춰도 1.4~2.2% 쌉니다. 그룹별로는 가 3.6% · 나 4.0% 절감이고, 다는 2.3% 더 듭니다(라는 같은 EOQ).
3. **단, 모든 단일 모델을 이기지는 못합니다**: 네 개 중 세 개(EOQ, SafetyBaseStock, BaseStock)보다는 같은 가용률에서 싸지만, 전부 sS는 0.9~2.4% 더 쌉니다. 차이는 주로 라 그룹(EOQ vs sS)에서 나옵니다.
4. **결론은 주문비 크기에 민감합니다**: 새 K(5~190)는 이전 고정주문비용(165~894)보다 주문비가 작아서, 주문 방식을 바꿔 아낄 수 있는 몫도 작아졌습니다.
5. **가용률은 모델 종류보다 안전재고(수요 여유, 목표 수준)가 좌우합니다**: 여유 0% → 20%에서 목표 달성 61.4% → 83.2%

### 8. 한계와 향후 과제
- 고정주문비용 축이 중요도 등급과 사실상 같습니다(K = 0 ↔ C등급).
- CV²는 학습 → 시험 상관이 0.32로 불안정하고, 32%의 시리즈가 그룹이 바뀝니다.
- 품절비가 단가에 비례합니다. 항공기 가동 관점의 품절비(METRIC 방식)가 향후 과제입니다.
- 과거 재고·발주 기록이 소비와 맞지 않아 실제 현행 실적과는 비교하지 못했습니다.
- 목표 서비스수준과 수요 여유는 설계값이며, 민감도 분석으로 뒷받침합니다.
- 목표 서비스수준(A 90 · B 85 · C 80%)은 과거 데이터의 실제 충족률(약 99%, 재고 10~15주치)보다 낮습니다. 또 이 값 하나가 튜닝 목표와 품절비를 동시에 정해서, 목표를 낮추면 비용이 양쪽에서 함께 줄어듭니다('3-1', '3-2' 참고).

### 9. 발표에 쓸 그림 (모두 새 K 데이터 기준)
| 그림 | 내용 |
|---|---|
| `results/inventory/1_classify/foc_cv2_raw.png` | 고정주문비용 × CV² 원래 값 산점도 |
| `results/inventory/1_classify/foc_cv2_separated.png` | 4그룹 분리 그림 |
| `results/inventory/3_plan/group_scatter.png` | 그룹별 계획 산점도 |
| `results/inventory/3_plan/group_cost_fill.png` | 그룹별 비용·충족률 |
| `results/inventory/3_plan/compare_single.png` | 그룹별 vs 단일 모델 비용–가용률 곡선 |
| `results/inventory/4_baseline/type_policy_costs.png` | 타입별 후보 정책 비용 비교 |
| 웹 화면 (`uvicorn web_app:app`) | 데모: 시험 데이터 분류, 검증 결과(방식별 비교 표·그룹별 그래프·개선 효과 표) |

## 처음 받는 사람용 (동기 공유)
데이터(`data/`)와 계산 결과(`results/`)가 저장소에 함께 들어 있어서, **받자마자 결과를 보거나 웹 화면을 띄울 수 있습니다.** 다시 계산할 필요는 없습니다.

```bash
git clone https://github.com/changhoon3/-.git spare-parts-inventory   # 저장소 이름이 '-'라서 받을 폴더 이름을 지정
cd spare-parts-inventory
pip install -r requirements.txt            # Python 3.10 이상
python -m uvicorn web_app:app --host 127.0.0.1 --port 8000   # 웹 화면 → http://127.0.0.1:8000
```

- **먼저 읽을 곳**: 이 README 위쪽의 **발표용 요약**(1~9번)과 맨 끝의 **프로젝트 진행 이력**
- **결과 표·그림**: `results/inventory/3_plan/`(부품·기지별 계획 `plan.csv`, 그룹별 요약, 비교 그림), `results/inventory/5_sensitivity/`
- **웹 화면**: ② 시험 처리 → **[검증 실행]**을 누르면 방식별 비교 표·그래프·개선 효과 표가 나옵니다.
- **처음부터 다시 계산**하려면 아래 '빠른 시작'의 `retrain --full`부터 실행합니다(몇 분 걸림). Windows에서는 먼저 `PYTHONIOENCODING=utf-8`을 지정하세요.
- `X/` 폴더는 지금 쓰지 않는 옛 코드·실험 보관함입니다.

## 빠른 시작
```bash
pip install -r requirements.txt
python main.py split-data                 # 처음 한 번: data/raw → 학습/시험 파일 (이미 했으면 생략)
python main.py retrain --full             # 1·2·3단계 + 4단계(후보 정책 비교)
python main.py plan-inventory --compare-single --no-show   # 그룹별 vs 단일 모델 비교 그림
python main.py sensitivity                # 보관비율 × 목표 서비스수준 민감도 (약 2.5분)
uvicorn web_app:app --host 127.0.0.1 --port 8000           # 웹 화면 → http://127.0.0.1:8000
python -m pytest                          # 테스트 (tests/만, X/는 제외)
```

> **Windows 콘솔(cp949)에서 실행할 때**: 출력에 `−` 같은 기호가 있어 `build-params`가 `UnicodeEncodeError`로 멈출 수 있습니다. 실행 전에 출력 인코딩을 UTF-8로 지정하세요.
> PowerShell `$env:PYTHONIOENCODING="utf-8"` · Git Bash `export PYTHONIOENCODING=utf-8`

| 모드 | 하는 일 | 결과물 |
|---|---|---|
| `split-data` | [데이터] `data/raw` → 학습/시험 base 파일 + `data/master` + manifest | `data/train/`, `data/test/`, `data/manifest.json` |
| `data list\|add\|remove\|activate` | [데이터] 학습/시험 파일 목록·추가·삭제·시험 파일 바꾸기 | `data/`, `data/trash/` |
| `classify-demand` | [1단계] (part_id, site_id)별 고정주문비용 × CV² 수요 분류 | `results/inventory/1_classify/` |
| `build-params` | [2단계] 학습기간 파라미터 추정 + 발주비용 S 보정 | `results/inventory/2_params/` |
| `select-models` | [4단계] 손잡이 이분탐색 튜닝 + 타입별 모델 비교 | `results/inventory/4_baseline/` |
| `plan-inventory` | [3단계] 사분면 → 그룹(가~라) → 그룹별 모델로 최종 재고 계획. `--compare-single`이면 단일 모델과 비교만 | `results/inventory/3_plan/` |
| `sensitivity` | [민감도] 연 보관비율 {0.10, 0.15, 0.20, 0.25} × 목표 서비스수준 {0.80, 0.85, 0.90, 0.95, 0.99} 조합별 그룹 비용·서비스수준 | `results/inventory/5_sensitivity/sensitivity.csv` |
| `retrain [--full]` | [데이터] 재학습: classify-demand → build-params → plan-inventory (`--full`이면 + select-models) | `results/inventory/`, `results/archive/` |

```bash
python main.py plan-inventory --overwrite --no-show                    # 계획 다시 만들기 (기본: 수요 여유 10%, 부품별 FOC)
python main.py plan-inventory --relabel-only --no-show                 # 그룹 이름만 바꿨을 때
python main.py plan-inventory --demand-margin 0 --out-dir results/inventory/3_plan_margin0 --overwrite --no-show
python main.py data add --role test history_2025.csv && python main.py data activate history_2025
```
모든 옵션은 `python main.py <모드> -h`로 확인할 수 있습니다.

## 파일별 역할과 실행 흐름

### 한눈에 보는 흐름
```
data/raw (원본)
   │  python main.py split-data          ← inventory/datasets.py
   ▼
data/train, data/test, data/master, manifest.json
   │  python main.py retrain --full      ← main.py가 아래 단계를 차례로 실행 (inventory/retrain.py)
   ├─ 1단계 classify-demand  → results/inventory/1_classify/   부품·기지를 4그룹으로 나눔
   ├─ 2단계 build-params     → results/inventory/2_params/     수요 평균·변동·리드타임 계산
   ├─ 3단계 plan-inventory   → results/inventory/3_plan/       그룹별 모델로 최종 주문 계획
   └─ 4단계 select-models    → results/inventory/4_baseline/   후보 정책 모델 비교 (비교용)
   ▼
uvicorn web_app:app  → 브라우저 화면 (결과 파일을 읽어 보여 주고, 검증을 실행)
```
4단계는 3단계와 독립이고, 웹 검증은 4단계 결과를 쓰지 않습니다. 비교 기준은 두 개입니다: ① "작년 그대로"(`LastYearCopy`), ② "표준 모델 통일"(전부 EOQ, 손잡이는 3단계 `standard_model_knobs.csv`).

### 루트 파일
| 파일 | 하는 일 |
|---|---|
| `config.py` | 모든 설정값. 아래 '무엇을 바꾸려면'에서 가장 많이 고치는 곳 |
| `main.py` | 명령어 입구. `python main.py <모드>` → `run_...` 함수 실행 → 결과 저장·출력. 계산은 `inventory/` 함수를 부름 |
| `web_app.py` | 웹 서버. 주소(`/api/...`)마다 `inventory/web_views.py`·`web_validate.py`·`datasets.py`를 불러 결과를 돌려줌. 다시 학습하기는 백그라운드로 `retrain` 실행 |
| `parts_master_ordering_cost.csv` | 부품 300개 표 원본 (`split-data`가 `data/master/`로 복사) |
| `pytest.ini` | `python -m pytest`가 `tests/`만 검사 (`X/` 제외) |

| `config.py` 상수 | 뜻 | 지금 값 |
|---|---|---|
| `INV_GROUPS` ★ | 그룹 이름·코드·색·설명·**그룹별 모델** | 가 SafetyBaseStock · 나 sS · 다 BaseStock · 라 EOQ |
| `INV_TARGET_FILL` | 중요도별 목표 충족률 (안전재고 튜닝 목표이자 품절비 배수 입력) | A 0.90 · B 0.85 · C 0.80 |
| `INV_DEMAND_MARGIN` | 수요 여유 | 0.10 |
| `INV_HOLDING_RATE` | 연 보관비율 h (구성: `INV_HOLDING_COMPONENTS`) | 0.15 — '비용 파라미터 설정 근거' 참고 |
| `INV_ORDER_COST_MODE` | 발주비용 방식 | `foc` (부품별 고정주문비용) |
| `INV_CV2_THRESHOLD`, `INV_FOC_ZERO_RATIO` | 그룹을 나누는 기준선 | 0.49, 0.05 |
| `INV_K_RANGE`, `INV_P_RANGE`, `INV_KNOB_TOL` | 손잡이 탐색 범위·정밀도 | k [0, 4], p [0.5, 0.999] |
| `INV_SSBS_PENALTY_UNIT`, `INV_SSBS_USE_LT_VARIABILITY`, `INV_SSBS_MIN_WEEKS` | 가 그룹 SafetyBaseStock 옵션: 품절비 단위, 리드타임 변동 반영, 안전재고 0 처리 기준 | `per_unit_period`, False, 8주 |
| `INV_COMPARE_MARGINS`, `INV_COMPARE_SINGLE_MODELS`, `INV_STANDARD_MODEL` | 단일 모델 비교 실험 설정, 대표 비교 모델 | 여유 0~20%, EOQ·sS·SafetyBaseStock·BaseStock, 대표 EOQ |

### 데이터 준비 — `inventory/datasets.py`
- `split-data`: `data/raw`를 날짜로 학습(2022~2023)·시험(2024)으로 나눠 `data/train`·`data/test`에 저장, 부품 표를 `data/master`로 복사
- `manifest.json`: 학습·시험 파일 목록, 지금 쓰는 시험 파일, 다시 학습 필요 여부
- 파일 추가·삭제(`data/trash`로 이동)·시험 파일 바꾸기 (`data add/remove/activate`, 웹 ①)
- 다시 학습 중 잠금, 그리고 모든 단계가 데이터를 읽는 로더(`load_training_history`, `load_test_history`, `load_training_po`)

### 학습 파이프라인 (실행 순서)
**1단계 `classify-demand` — 부품을 4그룹으로 나누기**
```
main.run_classify_demand
 → datasets: 학습·시험 주별 수요 / demand.load_parts: 부품 표 (FOC 포함)
 → demand.classify: 시리즈마다 CV², 기준값(ε, 0.49) → classifier.py의 foc_cv2 → Q1~Q4, 그림 좌표(sep_x, sep_y)
 → plots.py: 분류 그림 2장
```
결과: `demand_classes.csv`(시리즈별 그룹), `classify_meta.json`(기준값 — 시험 데이터도 이 값으로 나눔), 그림

**2단계 `build-params` — 재고 계산에 쓸 숫자** (`params.py`)
- 시리즈별 주 평균 수요 μ, 표준편차 σ, 리드타임 L(주), 실측 리드타임 변동 σ_L
- 결과: `params.csv`, `demand_weeks.csv`(학습 기간 주별 수요표), `lt_samples.json`
- 수요 여유 함수 `inflate_for_fit`(μ·σ 등을 1.1배)도 여기에 있음

**3단계 `plan-inventory` — 최종 주문 계획 (핵심)**
```
main.run_plan_inventory
 → planner.build_rows: 1·2단계 결과를 시리즈별 입력으로 묶음
 → planner.plan_series (시리즈마다)
     ① groups.py            그룹 → 모델 (config.INV_GROUPS)
     ② select.tune_knob     학습 기간 시뮬레이션으로 목표 충족률을 맞추는 최소 손잡이(k 또는 p) 이분탐색
     ③ params.inflate_for_fit  수요 여유 10% 적용
     ④ models/<모델>.py     재주문점 s, 목표재고 S, 주문량 Q
     ⑤ simulate.py          2024 시험 수요로 1년 시뮬레이션 → 충족률, 비용
 → planner.plan_all: 병렬 계산 + 그룹별 요약 → plots.py: 그룹 그림
```
결과: `plan.csv`(1,800개 시리즈별 주문주기·주문량·s·S·안전재고·비용·충족률), `group_summary.csv`, `models.json`, 그림.
`--compare-single`은 같은 계산을 "전부 sS"·"전부 SafetyBaseStock"으로도 돌려 비용–가용률 곡선(`compare_single.png`)을 그리고(`planner.compare_single`),
`--relabel-only`는 숫자는 두고 그룹 이름·색만 다시 반영합니다.

**4단계 `select-models` — 후보 정책 모델 비교** (`select.tune_all`)
- 후보 정책(EOQ_ROP, sS, BaseStock, RS_Newsvendor)의 손잡이를 학습 기간으로 맞추고 타입별로 비교
- 결과: `tuned_knobs.csv`, `winners.csv`, `type_policy_summary.csv`

**다시 학습 — `inventory/retrain.py`**: 잠금 → 이전 결과를 `results/archive/`에 보관 → 단계 실행 → manifest에 학습 완료 기록. CLI `retrain`과 웹 버튼이 같은 함수를 씁니다.

### 계산 엔진 (여러 단계가 같이 씀)
| 파일 | 하는 일 |
|---|---|
| `inventory/cost_model.py` | 비용 함수: 주당 보관비, 품절비 배수 α/(1−α), 주당 품절비, `weekly_cost`(보관비·주문비·품절비를 따로 반환) |
| `inventory/sensitivity.py` | 민감도 분석: 보관비율 × 목표 서비스수준 조합마다 3단계 계획을 다시 계산 |
| `inventory/simulate.py` | 주간 재고 시뮬레이터. 매주 ① 도착분 입고 → ② 수요 출고(모자라면 backorder) → ③ 점검 후 정책이 주문량 결정 → ④ 비용 — 시험 검증에서는 매주 `cost_model.weekly_cost`로 보관비·주문비·품절비를 따로 더함. 결과 = 충족률, 주기 서비스수준, 수요를 다 못 채운 주 수, 보관·주문·품절비, 주문 횟수. `simulate_test`는 학습으로 정한 정책을 시험 수요에 그대로 돌림 |
| `inventory/models/` | 3단계 모델. 파일마다 `META`(이름·쉬운 설명·식, 웹에 표시), `compute()`(s·S·Q 공식), 정책 클래스(시뮬레이터가 매주 부르는 `decide()`) |
| ├ `safety_base_stock.py` | 가 — 매주 목표 재고 S = 평균 수요 + 안전재고까지 채움. 안전재고 계수 z는 품절비·보관비 비율로 계산 (튜닝 없음) |
| ├ `ss.py` | 나 — 재고가 s 이하면 S까지 채움 |
| ├ `base_stock.py` | 다 — 매주 S까지 채움 (S = 과거 누적수요의 p 분위수) |
| ├ `eoq.py` | 라 — 재고가 s 이하면 EOQ만큼 주문. Q는 `vendor/stockpyl_eoq.py`(stockpyl 원본, 수정 금지)로 계산 |
| └ `base.py` | 공통 식(EOQ, 재주문점, 분위수)과 정책 기본 틀 |
| `inventory/policies.py` | 4단계 비교 정책(EOQ_ROP, RS_Newsvendor), 비교 기준 `LastYearCopy`(작년 그대로) + "정책 이름 → 클래스" 표 |
| `inventory/select.py` | 손잡이 이분탐색 `tune_knob` (3단계·4단계 공용), 4단계 모델 비교 |
| `inventory/groups.py` | 그룹 이름·색·모델을 `INV_GROUPS`에서 꺼내 주고 규칙 검사 (코드에는 그룹 이름을 직접 쓰지 않음) |
| `inventory/classifier.py` | 분류 함수 레지스트리 (`@register("foc_cv2")`) |
| `inventory/demand.py` | 주별 이력·부품 표 읽기, 그룹 분류, 시험 데이터 분류 확인(`classify_test`) |
| `inventory/plots.py` | 모든 그림과 한글 폰트 설정 |

### 웹 화면
```
브라우저 web/index.html
  ├ content.js   화면 문구 전부 (제목, 설명, 문장 틀)
  ├ app.js       버튼·표·업로드 동작. fetch로 /api/... 호출 → 받은 값을 표·문장으로 표시
  ├ charts.js    Chart.js 그림 (시험 산점도, 그룹별 비용 막대, 주별 재고 그래프)
  └ style.css    모양
        │ fetch
        ▼
web_app.py (계산 없음)
  ├ /api/datasets, 업로드·삭제·활성화                → datasets.py
  ├ /api/retrain, /api/jobs                           → retrain.py (백그라운드)
  ├ /api/overview, /api/test/*, /api/template          → web_views.py (결과 파일을 화면용으로 가공)
  └ /api/validate, /api/runs                          → web_validate.py (활성 시험 파일로 검증)
```
| 화면 구획 | API → Python | 내용 |
|---|---|---|
| ① 데이터 관리 | `/api/datasets` 등 → `datasets.py` | 파일 표, 올리기·삭제, 시험 파일 선택, 다시 학습하기 |
| ②-1~3 시험 처리 | `/api/test/*` → `web_views.py` + `demand.classify_test` | 시험 데이터를 학습 기준선으로 나눈 결과, 바뀐 그룹 수, 그룹 → 모델 |
| ②-4 검증 | `/api/validate` → `web_validate.py` → `simulate.simulate_test` | 3단계 계획을 활성 시험 파일에 적용, 작년 그대로·전부 EOQ와 비교. `results/web_runs/`에 저장 |

### 무엇을 바꾸려면 어디를 고치나
| 하고 싶은 것 | 고칠 곳 | 반영 방법 |
|---|---|---|
| 그룹의 모델 바꾸기 (예: 라 → sS) | `config.INV_GROUPS`의 `model` | `plan-inventory --overwrite` |
| 그룹 이름·색·설명 | `config.INV_GROUPS` | `plan-inventory --relabel-only` + 서버 재시작 |
| 목표 충족률 (예: A 100%) | `config.INV_TARGET_FILL` | `retrain --full` |
| 수요 여유 | `config.INV_DEMAND_MARGIN` | `plan-inventory --overwrite` |
| 그룹 나누는 기준 | `config.INV_CV2_THRESHOLD`, `INV_FOC_ZERO_RATIO` | `retrain --full` |
| 모델 공식 | `inventory/models/<모델>.py`의 `compute()`와 정책 클래스 | `plan-inventory --overwrite` + 테스트 |
| 새 모델 추가 | `models/`에 파일 추가 + `models/__init__.py`에 등록 | `INV_GROUPS`에 연결 |
| 시뮬레이션 규칙 (주간 순서) | `inventory/simulate.py` | 모든 단계에 영향 → `retrain --full` |
| 보관비율·품절비 기준 | `config.INV_HOLDING_COMPONENTS`, `INV_HOLDING_RATE`, `INV_TARGET_FILL` (근거는 README '비용 파라미터 설정 근거') / 식은 `inventory/cost_model.py` | `retrain --full` |
| 화면 문구 | `web/content.js` | 새로고침 |
| 화면 배치·동작 | `web/index.html`, `app.js`, `charts.js`, `style.css` | 새로고침 |
| 화면에 새 숫자 표시 | `web_views.py`(계산) → `web_app.py`(주소) → `app.js`(표시) | 서버 재시작 |

**테스트 `tests/`**: 파일 이름이 모듈과 짝입니다 (`test_models.py` = 모델 식, `test_planner.py` = 3단계, `test_web.py` = 웹 API, `test_datasets.py` = 데이터 관리 …). 고친 뒤 `python -m pytest`.

### 폴더
```
inventory/            파이프라인 코드 (위 표)
inventory/models/     3단계 모델 + vendor/stockpyl_eoq.py
web/                  화면 (vendor/chart.umd.min.js = Chart.js 4.4.1 로컬 사본)
tests/                pytest
data/                 raw(원본, 읽기 전용), master, train, test, trash, manifest.json
results/inventory/    1_classify, 2_params, 3_plan, 4_baseline, 5_sensitivity
results/web_runs/     웹 검증 기록
results/archive/      재학습 전 결과 보관 (최근 3개)
X/                    지금 쓰지 않는 파일 보관함 (X/README.md)
```

## 분석 요약 (현재 결과 기준)

### 목표
군용 항공기 수리부속의 **부품 × 기지별 재고 정책**을 정합니다. 아웃풋은 세 가지입니다.
- 주문주기(주)
- 주문량(개)
- 재고량: 재주문점 s, 목표재고 S, 안전재고

### 사용한 데이터

| 파일 | 내용 | 쓰임 |
|---|---|---|
| `parts_master_ordering_cost.csv` (루트) | 부품 300개: 단가, 리드타임(일), 중요도 A/B/C, 고정주문비용(FOC) 등 | 분류(FOC), 비용(단가), 목표 충족률(등급), 리드타임 |
| `supply_chain_history.csv` → `data/train/base_history_train.csv` + `data/test/base_history_test.csv` | 부품 × 기지 × 주별 소비량 280,800행 | 수요 패턴, 정책 튜닝, 시뮬레이션 수요 |
| `purchase_orders.csv` → `data/train/base_po_train.csv` + `data/test/base_po_test.csv` | 발주 29,666건 | 실측 리드타임 변동, 공통 발주비용 358.67 보정 |

- **부품 표 (2026-11-26 교체)**: 고정주문비용을 새로 산출한 K 값으로 바꿨습니다(원래 파일 `parts_master_with_K (1).csv`).
  - 컬럼: 기존 9개 + `annual_demand`, `avg_order_qty`, `holding_cost_H`, `fixed_ordering_cost`. 마지막 컬럼은 원래 이름이 `fixed_order_cost_K`였고, 코드를 바꾸지 않으려고 이름만 바꿨습니다. 추가된 세 컬럼은 파이프라인이 쓰지 않습니다.
  - FOC: 157개 부품은 0(전부 C등급), 143개는 **5.19~190.33**(중앙값 37.18, 전부 A·B등급). 이전 값은 164.96~894.34였습니다.
- **분석 단위**: 부품 300 × 기지 6 = **1,800 시리즈**, 주 단위 156주
- **쓰지 않은 것**: 과거 재고량(`on_hand_qty`)은 소비·입고와 맞지 않아 쓰지 않았습니다.

### 학습 / 시험 분할 (시간 기준)
부품을 나누지 않고, **같은 시리즈의 과거와 미래를 날짜로** 나눴습니다. 부품 파일은 300개 모두 양쪽에 그대로 씁니다.

| 구분 | 기간 | 주 수 | 행 수 | 비율 |
|---|---|---|---|---|
| 학습 | 2022-01-03 ~ 2023-12-25 | 104 | 187,200 | 66.7% |
| 시험 | 2024-01-01 ~ 2024-12-23 | 52 | 93,600 | 33.3% |

- 학습기간에서 추정·튜닝·선정한 값은 시험기간에 다시 맞추지 않습니다(누수 금지).
- 실측 리드타임도 2023년 안에 입고된 발주(18,758건)만 씁니다.

### 분석 흐름
1. **분류** (`classify-demand`, 학습기간): 시리즈마다 두 기준으로 4개 그룹에 나눕니다.
   - X축: FOC가 ε 이하인가(ε = 0.05 × 양수 FOC 중앙값 37.18 = 1.86)
   - Y축: 학습기간 CV²가 0.49 이상인가
2. **파라미터** (`build-params`, 학습기간): μ, σ, 리드타임 L·σ_L을 구합니다. 발주비용은 부품별 고정주문비용을 쓰고, 공통 발주비용 S = 358.67(현재 발주 건수 유지 기준)은 `calibrated` 모드에서만 씁니다.
3. **정책 설정** (학습 104주 시뮬레이션): 각 모델의 안전 손잡이를 이분탐색으로 정합니다. 기준은 중요도별 목표 충족률(A 0.90, B 0.85, C 0.80)을 겨우 만족하는 최소값입니다. 가 그룹(SafetyBaseStock)만 손잡이를 튜닝하지 않고 품절비·보관비 비율 CR = p/(p+h)로 정합니다.
   최종 계획은 **수요 여유 10%**를 둡니다: 손잡이는 실제 학습 수요로 정하고, 재주문점·목표 재고·주문량은 학습 수요 × 1.1로 계산합니다.
4. **시험 평가** (2024년 52주 시뮬레이션): 정한 정책을 그대로 적용해 **보관비 + 주문비 + 품절비**, 충족률, 주기 서비스수준, 목표 달성 여부를 기록합니다. 비교 기준은 **작년 그대로**(`LastYearCopy`)입니다: 학습기간 마지막 52주(2023년) 사용량을 같은 주차의 2024년 수요 예측으로 그대로 복사하고, 안전재고 없이 매주 앞으로 L'주 동안 쓸 만큼 채워 주문합니다. 같은 수요·리드타임·주문비·비용식으로 계산합니다.
5. **결과**: 시리즈별 계획(`plan.csv`), 그룹별 요약, 그룹별 vs 단일 모델 비교, 웹 화면 검증을 냅니다.

### 단계별 결과

**1단계 분류** — 학습기간 시리즈 수

| 그룹 | 사분면 | FOC | CV² | 학습 | 시험 |
|---|---|---|---|---|---|
| 가 | Q2 | 낮음(0) | 높음 | 263 | 252 |
| 나 | Q1 | 높음 | 높음 | 170 | 171 |
| 다 | Q3 | 낮음(0) | 낮음 | 679 | 690 |
| 라 | Q4 | 높음 | 낮음 | 688 | 687 |

- **안정성**: 학습 → 시험에서 같은 그룹을 유지한 시리즈는 67.9%입니다. FOC는 고정값이라, 그룹이 바뀌는 건 CV² 축(가↔다, 나↔라) 방향뿐입니다.
- **주의**: FOC = 0인 157개 부품은 전부 C등급이고, FOC > 0인 143개는 전부 A·B등급입니다. 그래서 X축은 사실상 중요도 등급과 같습니다.
- 새 K 데이터에서도 0/양수로 나뉘는 부품이 이전과 똑같아서, 그룹 배정(위 표)은 바뀌지 않았습니다. 바뀐 것은 나·라 그룹의 주문비 크기입니다.

**4단계 후보 정책 비교** (`select-models`, 학습 104주. 후보 4종이 모두 목표를 만족한 시리즈에서 평균 총비용이 가장 낮은 정책)

| 타입 | 선정 | 시리즈별 승리 비율 | 가설 |
|---|---|---|---|
| HighFOC_HighVar (나) | sS | 57.1% | sS (같음) |
| LowFOC_HighVar (가) | sS | 36.1% | BaseStock (다름) |
| LowFOC_LowVar (다) | sS | 30.3% | RS_Newsvendor (다름) |
| HighFOC_LowVar (라) | sS | 51.6% | EOQ_ROP (다름) |

- 학습기간에서는 네 타입 모두 sS가 가장 쌌습니다. 3단계 결과에서 "전부 sS"가 그룹별보다 싼 것과 같은 방향입니다. 3단계 그룹별 모델은 `config.INV_GROUPS`에 고정한 설계값이고, 이 비교는 참고용입니다.

**3단계: 그룹별 고정 모델로 최종 계획** (`plan-inventory`, 발주비용 = 부품별 FOC, 수요 여유 10%, h = 0.15, 목표 A 0.90 · B 0.85 · C 0.80, 품절비 포함)

| 그룹 | 모델 | 시리즈 | 보관비 | 주문비 | 품절비 | 총비용 | 충족률 | 주기 서비스수준 | 목표 달성 |
|---|---|---|---|---|---|---|---|---|---|
| 가 | SafetyBaseStock | 263 | 405,118 | 0 | 105,221 | 510,339 | 89.0% | 91.3% | 81.0% |
| 나 | sS | 170 | 989,060 | 112,981 | 177,500 | 1,279,541 | 92.6% | 93.8% | 77.1% |
| 다 | BaseStock | 679 | 748,952 | 0 | 204,076 | 953,029 | 88.2% | 90.8% | 76.4% |
| 라 | EOQ | 688 | 2,692,353 | 545,343 | 923,441 | 4,161,137 | 89.2% | 92.1% | 67.6% |
| **합계** | | 1,800 | 4,835,483 | 658,325 | 1,410,238 | **6,904,046** | 89.1% | 91.6% | 73.8% |

(2024 시험 52주 합계, 원. 충족률 = 즉시 충족 수량 ÷ 총수요, 주기 서비스수준 = 품절이 없었던 주 비율, 목표 달성 = 충족률이 중요도별 목표 이상인 시리즈 비율)

**비교 기준 두 개와 비교** (같은 수요·리드타임·주문비·비용식. ① 수요 여유 없음, ② 나의 방식과 같은 여유 10%)

| 방식 | 목표 달성 | 평균 충족률 | 보관비 | 주문비 | 품절비 | 총비용 | 나의 방식 절감률 |
|---|---|---|---|---|---|---|---|
| **나의 방식 (그룹별 모델)** | **73.8%** | **89.1%** | 4,835,483 | 658,325 | 1,410,238 | **6,904,046** | |
| ① 작년 그대로 (`LastYearCopy`) | 17.9% | 63.0% | 2,116,072 | 1,101,660 | 6,323,127 | 9,540,859 | **27.6%** |
| ② 표준 모델 통일 (전부 EOQ) | 70.6% | 88.0% | 4,803,321 | 698,821 | 1,452,676 | 6,954,818 | **0.7%** |

한 줄 요약 (웹 화면의 개선 효과 표 위 문장과 같음)
- ① 작년 수요를 그대로 쓴 경우보다 총비용은 27.6% 낮고, 평균 충족률은 26.2%p 높습니다.
- ② 표준 모델(EOQ)로 통일한 경우보다 총비용은 0.7% 낮고, 평균 충족률은 1.1%p 높습니다.

- **① 작년 그대로**: 작년 같은 주 사용량을 예측으로 복사하면 재고를 적게 들어 보관비는 싸지만, 수요가 조금만 달라도 품절이 나서 품절비가 큽니다. 그룹별 절감은 가 18.9% · 나 21.3% · 다 16.0% · **라 32.4%**. 시리즈별로는 1,800개 중 1,728개에서 충족률이 오르고 1,221개에서 비용이 줄었습니다.
- **② 표준 모델 통일**: 교과서 표준 모델 EOQ를 모든 부품에 나의 방식과 같은 조건으로 적용한 경우입니다. 그룹별 절감은 가 3.6% · 나 4.0% · 다 −2.3% · 라 0%(같은 EOQ)입니다. 시리즈별로는 충족률이 619개 오름 · 1,046개 같음 · 135개 내림, 비용이 509개 줄음 · 693개 같음 · 598개 늘음입니다. "같음"은 대부분 라 그룹(688개, 같은 모델)이고, 비용이 늘어난 598개 중 462개는 다 그룹(BaseStock이 재고를 더 들어 충족률은 한 개도 내리지 않음)입니다.
- **중요도별**: A 목표 달성 66.3%(충족률 90.6%, 주기 서비스수준 94.6%), B 71.1%(89.5%, 91.3%), C 77.7%(88.4%, 90.9%). 품절비는 A 539,609원 · B 561,332원 · C 309,297원입니다.
- **학습기간 미달**: 121개(전부 가 그룹). 가 그룹은 손잡이를 튜닝하지 않고 CR로 정하므로(정규분포 가정의 주기 서비스수준 목표), 학습기간 충족률이 목표에 못 미치는 시리즈가 많습니다. 2024 시험에서는 가 그룹 목표 달성이 81.0%로 이전 SQ(78.7%)보다 높고 비용은 더 낮습니다(510,339원 vs 529,547원).

### 핵심 결과: 그룹별 모델 vs 단일 모델 (보관비 + 주문비 + 품절비)
`python main.py plan-inventory --compare-single`로 그룹별 모델과 전 부품 단일 모델을 **같은 조건**(같은 수요·리드타임·부품별 발주비용·손잡이 튜닝 규칙·비용 파라미터, 2024 시험)에서 수요 여유 0~20%마다 계산했습니다.

![비용–가용률 곡선](results/inventory/3_plan/compare_single.png)

대표 비교 대상은 **전부 EOQ**(교과서 표준 모델로 통일한 경우, `config.INV_STANDARD_MODEL`)이고, 공정성을 위해 다른 단일 모델 세 개도 같은 조건으로 함께 계산했습니다.

| 수요 여유 | 그룹별 (총비용 / 목표 달성 / 평균 충족) | **전부 EOQ (표준)** | 전부 sS | 전부 SafetyBaseStock | 전부 BaseStock |
|---|---|---|---|---|---|
| 0% | 676만 / 61.4% / 84.6% | 685만 / 62.2% / 84.8% | 660만 / 61.4% / 84.7% | 717만 / 59.4% / 84.1% | 745만 / 61.1% / 84.6% |
| 5% | 680만 / 66.7% / 87.0% | 686만 / 64.4% / 85.8% | 662만 / 63.7% / 85.7% | 719만 / 65.8% / 86.8% | 756만 / 71.7% / 88.6% |
| **10% (현재)** | **690만 / 73.8% / 89.1%** | 695만 / 70.6% / 88.0% | 671만 / 69.4% / 87.8% | 731만 / 73.8% / 89.1% | 773만 / 78.5% / 90.5% |
| 15% | 706만 / 78.9% / 90.9% | 709만 / 76.0% / 89.9% | 685만 / 75.4% / 89.7% | 748만 / 79.5% / 91.1% | 796만 / 82.9% / 92.3% |
| 20% | 728만 / 83.2% / 92.6% | 732만 / 81.7% / 91.8% | 706만 / 81.1% / 91.5% | 773만 / 84.2% / 92.7% | 823만 / 85.9% / 93.7% |

(10% 기준 비용 분해 — 그룹별: 보관 484만 · 주문 66만 · 품절 141만 / 전부 EOQ: 보관 480만 · 주문 70만 · 품절 145만 / 전부 sS: 보관 474만 · 주문 50만 · 품절 147만 / 전부 SafetyBaseStock: 보관 462만 · 주문 144만 · 품절 124만 / 전부 BaseStock: 보관 517만 · 주문 144만 · 품절 112만)

**같은 가용률로 맞춰 보간한 비교** (`compare_equal_service.csv`, + = 그룹별이 쌈)

| 단일 모델 | 그룹별 절감률 |
|---|---|
| **전부 EOQ (표준)** | **+1.4 ~ +2.2%** |
| 전부 SafetyBaseStock | +5.2 ~ +5.7% |
| 전부 BaseStock | +8.8 ~ +9.6% |
| 전부 sS | −0.9 ~ −2.4% |

- **표준 모델(전부 EOQ)보다 모든 여유에서 쌉니다**(0.4~1.3%). 여유 5% 이상에서는 목표 달성과 충족률도 그룹별이 높습니다(여유 0%에서는 목표 달성이 0.8%p 낮음). 같은 가용률로 맞추면 1.4~2.2% 쌉니다.
- **전부 sS는 같은 여유에서 약 2.8% 쌉니다.** 그룹별은 목표 달성이 2~4%p, 평균 충족률이 약 1%p 높지만 주문비(라 그룹 EOQ)가 더 듭니다. 같은 가용률로 맞춰도 sS가 0.9~2.4% 쌉니다.
- **매주 주문하는 모델(SafetyBaseStock, BaseStock)로 통일하면** 주문비가 있는 A·B 부품(나·라)의 주문비가 144만 원이 되어 5~10% 비쌉니다. 주문비가 0인 그룹에만 이 모델을 쓰는 이유입니다.
- 웹 검증 화면의 비교 기준 ② "표준 모델 통일 (전부 EOQ)"은 같은 계산입니다(3단계가 저장한 `standard_model_knobs.csv`의 손잡이 사용, 총비용 6,954,818원으로 일치).

### 결론
1. **작년 수요를 그대로 쓰는 방식보다 확실히 쌉니다.** 미래 수요를 정확히 맞히기는 어려워서, 작년 사용량을 복사해 주문하면 충족률이 63.0%에 그치고 품절비가 커집니다. 수요의 평균과 변동을 반영한 그룹별 모델은 품절비를 포함한 총비용이 27.6% 낮고 목표 달성은 17.9% → 73.8%입니다.
2. **표준 모델(EOQ)로 통일한 경우보다는 비용도 싸고 서비스도 좋지만, 모든 단일 모델을 이기지는 못합니다.** 같은 가용률 기준으로 전부 EOQ보다 1.4~2.2%, 전부 SafetyBaseStock보다 5.2~5.7%, 전부 BaseStock보다 8.8~9.6% 쌉니다. 반면 전부 sS는 같은 여유에서 약 2.8% 싸고, 같은 가용률로 맞춰도 0.9~2.4% 쌉니다. 그룹별은 같은 비용대에서 가용률이 조금 높은 쪽입니다. 이전 비용 기준(h = 0.20, 품절비 없음)에서는 그룹별이 같은 가용률에서 1~2% 쌌으므로, 결론은 비용 파라미터에 민감합니다.
3. **가용률은 모델 종류보다 안전재고(수요 여유·목표 서비스수준)가 정합니다.** 목표를 A 0.90 · B 0.85 · C 0.80으로 낮춘 지금은 품절비 단가가 작아서, 여유를 늘릴수록 총비용이 조금씩 늘어납니다(여유 0% 676만 → 20% 728만). 여유는 비용이 아니라 목표 달성 비율(61.4% → 83.2%)을 보고 정하는 값입니다.
4. **분류의 한계**: 고정주문비용 축은 중요도와 같고(C ↔ 비용 0), CV² 축은 학습 → 2024 상관이 0.32로 불안정합니다(32%가 기준선을 넘나듦). 그룹 간 수요 특성 차이가 작아 모델을 달리해도 비용 차이가 작습니다.

### 한계와 주의
- **비용은 시뮬레이션 비용입니다.** 같은 조건에서 방식끼리 비교하는 상대 지표이고, 시험기간을 연 단위로 환산했습니다. 비용 파라미터의 근거와 한계는 아래 '비용 파라미터 설정 근거'에 있습니다.
- **시험 시뮬레이션은 2024년 초 각 정책의 최대 재고에서 시작합니다.** 실제 초기 재고는 반영하지 않았습니다.
- **리드타임은 기본이 고정값**(ceil(일/7))입니다. 실측 샘플을 쓰는 옵션(`--lt-mode sampled`)이 있습니다.
- **수요 여유 10%는 업무 기준으로 정한 값입니다.** 2024 결과를 보고 고른 값이 아닙니다.
- **라 그룹 모델은 2024 결과를 보면서 바꿨습니다.** 근거로는 2024를 보기 전의 2022 → 2023 확인 결과(SQ 계열이 12.5% 저렴)를 씁니다.

## 비용 파라미터 설정 근거
총비용에 들어가는 수치와 그 근거·출처입니다. 값은 `config.py`, 계산 식은 `inventory/cost_model.py`에 있고, 코드 주석의 [S#] 번호가 아래 출처 목록과 같습니다.

### 1. 총비용 구조
**총비용 = 보관비 + 주문비 + 품절비** (시험 기간 매주 `cost_model.weekly_cost`로 따로 계산해 더함, 단위: 원)

| 비용 | 단위 | 계산식 |
|---|---|---|
| 보관비 | 원/주 | h × max(순재고, 0), h = 연 보관비율 × 단가 / 52 |
| 주문비 | 원/건 | 주문한 주마다 발주 1건 비용(부품별 `fixed_ordering_cost`, 기존 로직 그대로) |
| 품절비 | 원/(개·주) | b × max(−순재고, 0), b = α/(1−α) × h |

- 순재고 = 주말 보유재고 − 미충족(backorder) 수량.
- **미충족 수요는 backorder(이월) 방식**입니다(`config.INV_UNMET_DEMAND`). 못 채운 수량은 다음 주로 넘어가 다음 입고분에서 먼저 채우고, **미충족이 남아 있는 주마다 품절비를 계속 부과**합니다(품절이 길수록 비용이 커짐).
- 품절비는 시험 검증에서만 계산합니다. 안전재고 계수 튜닝과 4단계 비교는 지금처럼 목표 충족률로 정하므로, 품절비를 넣어도 계획(재주문점·목표 재고·주문량)은 바뀌지 않습니다.
- 모델 안에서 품절비를 쓰는 모델은 가 그룹의 SafetyBaseStock뿐입니다. 안전재고 계수를 CR = p/(p+h)로 정하는데, p = α/(1−α)·h이므로 CR = α(목표)가 됩니다. 나머지(sS·BaseStock·EOQ)는 목표 충족률로 튜닝하고, 품절비는 검증 총비용에만 들어갑니다.

### 2. 보관비
| 구성 | 값 | 근거 | 출처 |
|---|---|---|---|
| 자본비용 | 4.5% | 국가 예산이 재고에 묶이는 기회비용. 예타 사회적 할인율 사용 | [S2] |
| 저장비 | 1% | 미 국방부가 고정해 쓴 저장비율 | [S1] |
| 진부화 | 10% | 기종 도태·설계 변경·수요 소멸·저장수명 만료로 재고를 못 쓰게 될 위험. 항공 부품은 도태 영향이 커서 GAO 공군 범위 4~10%의 상단 선택 | [S1][S3] |

- 합계 15.5%를 **15%로 반올림**한 설계값을 씁니다(`INV_HOLDING_RATE = 0.15`). 주당 보관비 = 0.15 × 단가 / 52 ≈ 단가의 0.29%.
- 비교값
  - GAO 1992 회계연도 각 군 보관비율: 공군 11~17%, 해군 21~23%, 육군 15~18%, DLA 12~19% [S1]
  - DLA 1996: 9.3~16.3% [S4]
  - 미 해군 수리가능품: 21% [S5]
- 진부화율 정의: 연간 불용 처분액 ÷ 평균 재고액. **공군 실제 불용 실적을 구하면 그 값으로 바꿔야 합니다.**
- 보관비율을 0.20 → 0.15로 바꾸면서 EOQ 주문량과 공통 발주비용 보정값(`INV_S_ORDER` 478.23 → 358.67)도 함께 바뀌었습니다.

### 3. 품절비
- 군 수리부속은 판매가가 없어서 품절비를 직접 금액으로 정하기 어렵습니다. 그래서 **목표 서비스수준에서 거꾸로 계산**했습니다.
  - 미 해군도 품절비를 직접 정할 수 없어서 보급률 목표 85%에서 역산했습니다 [S5].
  - 학계에서도 서비스수준 제약이 품절비를 대신한다고 봅니다 [S6][S7].
- 공식: **배수 = α/(1−α), 품절비 b = 배수 × 주당 보관비** (Base stock 최적 조건 α = b/(b+h)를 b에 대해 푼 값 [S5][S6][S7])

| 목표 서비스수준 α | 80% | 85% | 90% | 95% | 99% |
|---|---|---|---|---|---|
| 배수 | 4 | 5.7 | 9 | 19 | 99 |

- **이 프로젝트의 등급별 목표**(`INV_TARGET_FILL`, 사용자 결정): **A 90% · B 85% · C 80% → 배수 A 9 · B 5.67 · C 4**. 처음 A 99 · B 95 · C 90%에서 한 단계씩 낮췄고, 품절비 배수도 새 목표를 따릅니다. 같은 값을 안전재고 계수 튜닝 목표로도 써서 앞뒤가 맞습니다. 중요도 정보가 없으면 80%(`INV_DEFAULT_SERVICE_LEVEL`, C와 같게).
- 등급별 목표의 근거
  - 85%: 미 해군 보급률 목표 [S5] — 우리 B 목표와 같고, A는 이보다 높게, C는 낮게 잡았습니다.
  - 85/90%: 간헐 수요 연구의 실험 범위(85/90/95/99%) 안 [S8]. 80%(C)는 그 범위보다 낮은 설계값입니다.
  - 중요도별로 차등: 품목 중요도를 반영하라는 GAO 지적 [S9]
- **배수가 커 보여도 금액은 작습니다.** 주간 보관비가 단가의 약 0.29%라서, 품절 1개·1주 비용은 C(4배) 단가의 약 1.2%, B(5.67배) 약 1.6%, A(9배) 약 2.6%입니다.
- **계산 예시** (단가 100만 원 부품)

| 항목 | 값 |
|---|---|
| 주당 보관비 h | 0.15 × 1,000,000 / 52 ≈ **2,884.62원** |
| 품절비 b, C (α = 0.80, 4배) | ≈ 11,538.46원/(개·주) |
| 품절비 b, B (α = 0.85, 5.67배) | ≈ 16,346.15원/(개·주) |
| 품절비 b, A (α = 0.90, 9배) | ≈ 25,961.54원/(개·주) |
| 예: B 부품 3개가 2주 동안 미충족 | 3 × 2 × 16,346.15 ≈ 98,076.92원 |

### 3-1. 목표 서비스수준: 정한 값과 쓰이는 곳
`config.INV_TARGET_FILL = {"A": 0.90, "B": 0.85, "C": 0.80}` 한 곳에서 정합니다. 등급 정보가 없으면 `INV_DEFAULT_SERVICE_LEVEL = 0.80`을 씁니다.
- **지표**: 충족률(fill rate) = 재고에서 즉시 채운 수량 ÷ 전체 수요
- **반영 시점**: 2단계(`params.py`)에서 부품 등급에 따라 시리즈마다 `target_fill` 열로 붙고, 이후 단계는 이 열을 씁니다.
- **변경 이력**: 처음 A 0.99 · B 0.95 · C 0.90 → 2026-11-04 사용자 결정으로 한 단계씩 낮춤

이 값 하나가 네 가지 역할을 합니다.

| # | 역할 | 코드 | 내용 |
|---|---|---|---|
| 1 | 안전재고 손잡이 튜닝 목표 | `select.tune_knob`, `planner.plan_series` | 학습 104주 시뮬레이션에서 충족률이 목표를 겨우 넘는 최소 손잡이(k, p)를 이분탐색. 나·다·라 그룹과 4단계 후보 비교 |
| 2 | 가 그룹 안전재고 계수 | `SafetyBaseStock.fixed_knob` | 튜닝 없이 CR = p/(p+h). p = α/(1−α)·h라서 CR = α. 가 그룹은 전부 C등급 → z = Φ⁻¹(0.80) = 0.84 |
| 3 | 품절비 단가 | `cost_model.shortage_cost_per_week` | b = α/(1−α) × 주당 보관비 (A 9배 · B 5.67배 · C 4배). 검증 총비용의 품절비 |
| 4 | 목표 달성 판정 | `simulate.py`, `web_validate.py` | 2024 시험 충족률 ≥ 목표이면 달성. "목표 달성 73.8%"가 이 비율 |

- 민감도 분석은 등급 구분 없이 전체에 0.80~0.99를 넣어 네 역할을 한꺼번에 바꿔 봅니다. 웹 화면은 표시용으로만 받아 갑니다.
- **주의: 값 하나가 "얼마나 채울지"와 "못 채우면 얼마나 손해인지"를 동시에 정합니다.** 목표를 낮추면 안전재고가 줄어 보관비가 줄고, 품절 1개당 비용도 함께 작아져 품절비가 덜 늘어납니다. 그래서 총비용이 양쪽에서 함께 줄어듭니다. 11/4 이후 총비용 감소에는 이 효과도 섞여 있습니다.

### 3-2. 과거 데이터로 본 실제 서비스수준
소비 이력(`supply_chain_history.csv`)의 주별 `backorder_qty`(미충족 수량)와 `on_hand_qty`(보유 재고)로 2022~2024년에 실제로 달성한 서비스수준을 계산했습니다(1,800 시리즈 × 156주).

| 등급 | 충족률 (1 − 새로 생긴 미충족 ÷ 소비) | 주기 서비스수준 (미충족 0인 주 비율) | 평균 재고 (몇 주치) | 현재 목표 |
|---|---|---|---|---|
| A | **99.6%** | 99.7% | 14.9주 | 90% |
| B | **99.5%** | 99.4% | 11.4주 | 85% |
| C | **99.0%** | 98.9% | 10.4주 | 80% |

- 연도별로도 2022, 2023, 2024년 모두 약 99.2%로 일정합니다. 시리즈별로 보면 C등급 하위 10%도 96% 이상입니다.
- **과거 운영은 약 99% 수준**이었지만, 평균 10~15주치 재고를 들고 맞춘 값입니다. 지금 목표는 이보다 10~19%p 낮고, 나의 방식의 2024 평균 충족률(89.1%)도 과거 실적보다 낮습니다.
- **이 값은 목표치가 아니라 달성치입니다.** 목표치는 데이터에 없고, 과거 운영자가 생각한 품절비도 몰라서 비용에서 거꾸로 계산할 수도 없습니다.
- **신뢰도 주의**: `on_hand_qty`와 발주 기록은 소비와 맞지 않습니다(입고 = 소비의 67%, 26% 주에서 재고 항등식 불일치). 그래서 `backorder_qty`도 실제 운영 기록인지 확실하지 않습니다. 비교 참고용으로만 씁니다.
- 과거 실적 수준(0.99)을 목표로 삼으면 총비용은 민감도 분석 기준 약 1,373만 원입니다(현재 690만 원, 아래 표의 h = 0.15, α = 0.99).

### 4. 민감도 분석 (`python main.py sensitivity`)
연 보관비율 × 목표 서비스수준(전 등급 공통) 20개 조합마다 학습 기간으로 계획을 다시 정하고 2024로 평가했습니다(시험 결과로 조합을 고르지 않음). 전체 1,800개 합계, 원:

| h \ α | 0.80 | 0.85 | 0.90 | 0.95 | 0.99 |
|---|---|---|---|---|---|
| 0.10 | 422만 (74.2%) | 470만 (73.0%) | 531만 (72.9%) | 633만 (74.8%) | 930만 (77.3%) |
| **0.15** | 611만 (73.6%) | 680만 (73.1%) | 773만 (72.5%) | 925만 (74.6%) | 1,373만 (77.1%) |
| 0.20 | 796만 (73.8%) | 889만 (72.9%) | 1,012만 (72.6%) | 1,218만 (74.8%) | 1,799만 (77.7%) |
| 0.25 | 980만 (73.6%) | 1,095만 (72.9%) | 1,251만 (72.4%) | 1,504만 (75.1%) | 2,237만 (77.6%) |

(2026-11-26 새 K 데이터 기준. 괄호 = 목표 달성 비율. 평균 충족률은 α = 0.80 → 약 87%, 0.85 → 90%, 0.90 → 93%, 0.95 → 96%, 0.99 → 98%로 h와 거의 무관.
이 표는 전 등급에 같은 α를 쓴 결과라, 등급별 목표(A 0.90 · B 0.85 · C 0.80)를 쓰는 본 계획 690만 원과는 다릅니다.)

- 총비용은 보관비율에 거의 비례하고, 목표 서비스수준을 0.95 → 0.99로 올리면 48% 안팎 늘어납니다(품절비 배수 19 → 99 + 안전재고 증가).
- 목표 달성 비율은 72~78%로, 어떤 조합에서도 "학습에 맞춘 계획이 다음 해에 흔들리는" 정도는 비슷합니다.
- 그룹별 결과는 `results/inventory/5_sensitivity/sensitivity.csv`(조합 × 그룹 4개 + 전체)에 있습니다.

### 5. 한계와 향후 개선
- **목표 서비스수준 값은 문헌 수치가 아니라 설계값**입니다. 민감도 분석(위 표)으로 뒷받침합니다.
- **α = b/(b+h)는 Base stock에서는 정확하지만 (s,Q)/(s,S)에서는 근사**입니다. 실제 달성 서비스수준은 검증 결과(충족률·주기 서비스수준)로 보고합니다.
- **정수 재고 때문에 실제 서비스수준이 목표보다 높게 나올 수 있습니다.**
- **품절비가 단가에 비례합니다.** 하지만 항공기 입장에서는 싼 부품이 없어도 못 뜹니다. 향후 개선안: METRIC 방식(전 부품 공통 품절비 × 중요도 가중치) [S7].
- 상용 업계에서는 정지 비용을 부품값의 100~10,000배로 봅니다 [S10]. 이 방식의 품절비(단가의 2.6~28.6%/주)는 **보수적(낮은) 추정**입니다.
- GAO·DTIC 자료는 1988~1996년 미군 기준입니다. 구조와 범위의 근거로만 인용했습니다.
- [S2]의 사회적 할인율 4.5%는 2017년 기사 기준이라 **현행 예타 지침 값을 다시 확인**해야 합니다.

### 6. 출처
[S1] GAO, "Defense Inventory: Applying Commercial Purchasing Practices Should Help Reduce Supply Costs," GAO/NSIAD-93-112, 1993. https://www.gao.gov/assets/160/153566.pdf
[S2] 뉴시스, "예비타당성 조사 사회적 할인율 10년만에 인하···5.5%→4.5%," 2017.8.11. https://mobile.newsis.com/view.html?ar_id=NISX20170811_0000065386 (현행 예타 지침 값 재확인 필요)
[S3] GAO, "Defense Inventory: Opportunities Exist to Save Billions by Reducing Air Force's Unneeded Spare Parts Inventory," GAO-07-232, 2007. https://www.gao.gov/assets/gao-07-232-highlights.pdf
[S4] J. S. McKinney, "Cost of Reports of Discrepancy Update," DLA-96-P50094, DLA Operations Research Office, 1996. https://apps.dtic.mil/sti/tr/pdf/ADA310125.pdf
[S5] A. W. McMasters, "A Preliminary Evaluation of a Readiness-Based Repairable Item Inventory Model for the U.S. Navy," NPS-SM-00-006, Naval Postgraduate School, 2000. https://apps.dtic.mil/sti/pdfs/ADA379725.pdf
[S6] P. Escalona et al., "On the Shortage Control in a Continuous Review (Q, r) Inventory Policy Using αL Service-Level," RAIRO-Operations Research 55, 2021. https://www.numdam.org/item/10.1051/ro/2021125.pdf
[S7] C. C. Sherbrooke, "METRIC: A Multi-Echelon Technique for Recoverable Item Control," RAND RM-5078-PR, 1966. https://apps.dtic.mil/sti/pdfs/AD0645684.pdf
[S8] A. A. Syntetos, M. Z. Babai, E. S. Gardner, "Forecasting Intermittent Inventory Demands: Simple Parametric Methods vs. Bootstrapping," Journal of Business Research, 2015. https://www.bauer.uh.edu/gardner/docs/pdf/Forecasting%20intermittent%20demand%20R2%20(JBR)%203.pdf
[S9] GAO, "Navy Supply: Economic Order Quantity and Item Essentiality Need More Consideration," GAO/NSIAD-88-64, 1988. https://www.gao.gov/assets/nsiad-88-64.pdf
[S10] V. McLean, A. D. Reiman, "Transportation Service Level Impact on Aircraft Availability," Journal of Defense Analytics and Logistics 6(1), 2022. https://emerald.com/doi/pdf/10.1108/JDAL-10-2021-0010
[S11] A. Abbas, S. Goosheh, "Fundamentals of Operations Management," 8.4 Relevant Costs, 2024 (CC BY-NC-SA). https://ecampusontario.pressbooks.pub/fundamentalsopsmgmt/chapter/8-4-relevant-costs/

## 파이프라인 단계
분석 단위는 (part_id, site_id) 주간 시리즈 1,800개입니다. 학습 = 학습 파일 전체, 시험 = 활성 시험 파일.

### 1단계: 수요 분류 (`classify-demand`) — 고정주문비용 × CV²
분류는 `inventory/classifier.py`의 `@register("foc_cv2")`가 합니다.
- **X**: 부품의 `fixed_ordering_cost`(FOC)
  - ε = `INV_FOC_ZERO_RATIO`(0.05) × median(FOC > 0인 부품의 FOC). 중앙값은 부품 단위로 계산합니다.
  - FOC ≤ ε이면 **낮음**("0 또는 사실상 0"), FOC > ε이면 **높음**입니다.
- **Y**: 학습기간 CV² = (수요 > 0인 주의 수요량 std(ddof=0) / mean)². 0.49 **이상**이면 높음입니다.
- **라벨** (수학 사분면 번호)

  | quadrant | demand_type | FOC | CV² |
  |---|---|---|---|
  | Q1 | HighFOC_HighVar | 높음 | 높음 |
  | Q2 | LowFOC_HighVar | 낮음 | 높음 |
  | Q3 | LowFOC_LowVar | 낮음 | 낮음 |
  | Q4 | HighFOC_LowVar | 높음 | 낮음 |

- 부품 표에 없거나 FOC가 결측인 part_id가 이력에 있으면 목록을 출력하고 중단합니다.
- **분리 변환** (`demand.separate_quadrants`, 순수 함수): 기준점을 원점으로 옮기고 축 주변에 폭 m의 빈 띠를 둡니다.
  - a = |log1p(FOC) − log1p(ε)|, b = |log1p(CV²) − log1p(0.49)|
  - sep_x = (+1 if FOC 높음 else −1) × (m + a / s_a), sep_y = (+1 if CV² 높음 else −1) × (m + b / s_b)
  - m = `INV_SEP_MARGIN`(0.5)이고, s_a, s_b = 학습 시리즈 a, b의 중앙값(0이면 1)입니다.
  - 부호는 분류 규칙에서 가져옵니다. 그래서 (sign sep_x, sign sep_y)의 사분면이 라벨과 항상 같고, 모든 점에서 |sep| ≥ m입니다.
  - ε, s_a, s_b, m은 **학습기간에서만** 계산해 `classify_meta.json`에 저장하고, 시험기간에는 그 값을 그대로 적용합니다.
- **경계값과 예외**
  - CV² = 0.49(기준값과 같음)면 높은 쪽입니다.
  - 수요 > 0인 주가 0개면 `NoDemand`입니다(CV² 없음, sep·quadrant 없음).
  - 수요 > 0인 주가 1개면 식대로 분류하되(CV² = 0) `low_data=True`로 표시합니다.
- **이후 단계**: **학습기간 타입**(`demand_type`)을 씁니다. 시험기간 타입(`demand_type_test`)은 안정성 확인용입니다.

| 파일 | 내용 |
|---|---|
| `demand_classes.csv` | 시리즈별 CV2, n_demand, demand_type, mean_week, std_week, low_data, fixed_ordering_cost, foc_high, cv2_high, sep_x, sep_y, quadrant (+ `_test` 접미사로 시험기간 값), type_stable, 부품 속성 |
| `classify_meta.json` | ε와 계산 근거(ratio, 양수 FOC 중앙값, 부품 수), CV² 기준, m, s_a, s_b, 생성 시각 |
| `type_counts.csv` | 타입별 학습/시험 시리즈 수 |
| `stability_crosstab.csv` | 행 = 학습 타입, 열 = 시험 타입 |
| `foc_cv2_raw.png` | 원래 값 산점도. x축 symlog(linthresh = ε), 점선 = ε와 0.49 |
| `foc_cv2_separated.png` | 분리 변환 공간. 원점 축 실선, \|값\| < m 띠 음영, 사분면별 라벨·개수. FOC = 0 점은 그림에서만 x 지터(seed 42, 축에서 멀어지는 방향 m/4 이하)를 주고, CSV는 원래 값 |

### 2단계: 파라미터 추정 (`build-params`)
학습기간(date < 2024-01-01) 데이터만 씁니다.
- **수요**: `mu_week`, `sigma_week`(ddof=1), `D_annual` = 52 × mu_week
- **리드타임**
  - `L_weeks` = ceil(lead_time_days / 7), `L_prime` = L_weeks + 1
  - 실측 리드타임은 학습기간 PO의 (receipt_date − order_date) 일수를 주 단위로 올림한 품목별 목록입니다.
  - **입고까지 학습기간 안에 끝난 PO만** 씁니다(시험기간 정보 누수 방지, `INV_LT_RECEIPT_IN_TRAIN`).
- **리드타임 중 수요 변동**: `sigma_LTD` = √(L'·σ² + μ²·σ_L²)
- **발주비용 S**: 현재 발주 업무량을 유지하는 값으로 보정합니다.
  - 식: S = (h/2) · (Σ√(D·c) / N_cur)²
  - N_cur는 학습기간에 발주된 PO 건수의 연평균입니다.
  - h = 0.15이면 S = 358.67(h = 0.20이던 때 478.23)이고, `config.INV_S_ORDER`에 고정했습니다. 기본 설정(`--order-cost foc`)에서는 쓰지 않습니다.
  - 모드가 실행될 때마다 다시 계산해서 0.5% 넘게 다르면 경고합니다.

| 파일 | 내용 |
|---|---|
| `params.csv` | 시리즈별 mu_week, sigma_week, D_annual, unit_cost, criticality_class, target_fill, demand_type, L_weeks, L_prime, n_lt_obs, L_obs_mean, sigma_L, sigma_LTD |
| `lt_samples.json` | 품목별 실측 리드타임(주) 목록 — 시뮬레이션 샘플용 |
| `demand_weeks.csv` | 학습기간 주간 수요 행렬 (행 = 시리즈, 열 = 주) — 정책의 rolling sum 분위수용 |

### 계산 엔진: 정책과 시뮬레이터 (모드 없음, `inventory/policies.py`·`simulate.py`)
- 정책 공통 인터페이스는 `fit(params_row, train_series, knob)`, `decide(t, ip)`, `max_inventory()`입니다.
- 주간 순서는 도착(backorder 먼저) → 수요 → 점검·발주 → 주말 보유비용입니다.
- **도착 시점**: t주 수요 처리 뒤에 낸 주문은 **t+1+L주 시작**에 도착합니다. 그래서 L = 0이면 다음 주 시작에 도착하고, 보호기간이 L' = L + 1이 됩니다.
- **정수 처리**: 주문량은 정수입니다. 목표 S까지 채우는 주문은 ceil(S − IP), 초기 보유재고는 ceil(최대 재고)입니다.
- **분위수**: 경험분포 분위수는 numpy `inverted_cdf`(F(x) ≥ p인 최소값)입니다.
- **리드타임**: 기본은 고정 L입니다. `lt_samples`를 주면 시리즈별 seed(42 기반)로 주별 리드타임을 미리 뽑아, 모든 정책이 같은 샘플을 씁니다.
- **시험 시뮬레이션** `simulate.simulate_test`: 학습기간 값으로 fit한 정책을 시험 수요로만 돌립니다(재튜닝 없음). 3단계 웹 검증이 씁니다.

### 4단계 (비교용): 후보 정책 손잡이 튜닝과 모델 비교 (`select-models`)
학습기간 104주 시뮬레이션만 씁니다.
1. **손잡이 튜닝**
   - 각 시리즈 × 정책 4종에 대해 target_fill을 만족하는 **최소 손잡이**를 이분탐색합니다.
   - 범위는 k ∈ [0, 4], p ∈ [0.5, 0.999]이고, 종료 폭은 k 0.005, p 0.0005입니다.
   - 상한에서도 미달이면 상한 손잡이를 쓰고 `met=False`로 표시합니다.
2. **시리즈별 승자**: 목표를 만족한 후보 4종(EOQ_ROP, sS, BaseStock, RS_Newsvendor) 중 총비용 최소입니다.
3. **타입별 모델**: 후보 4종이 **모두** 목표를 만족한 시리즈(공통 집합)에서 평균 총비용이 가장 낮은 정책입니다. 가설 매핑과 다르면 데이터 결과를 따릅니다.
4. 이미 결과가 있으면 `--overwrite` 없이는 덮어쓰지 않습니다. `retrain --full`이 다시 만듭니다.

| 파일 | 내용 |
|---|---|
| `tuned_knobs.csv` | 시리즈 × 정책별 손잡이, met, s/S/Q/R, 시뮬레이션 지표, 아웃풋 3종 |
| `winners.csv` | 시리즈별 승자, 정책별 비용·만족 여부, 가설 정책 |
| `type_policy_summary.csv` | 타입 × 정책별 만족 비율, 공통 집합 평균 비용, 승리 비율 |
| `type_model_map.json` | 타입 → 모델, 가설 일치 여부, 근거 숫자, 실행 설정 |
| `type_policy_costs.png` | 타입별 × 정책별 평균 비용 막대 (막대 위 = 목표 만족 비율, ★ = 선정 모델) |

### 3단계: 그룹별 고정 모델로 최종 재고 계획 (`plan-inventory`)
1단계 사분면(키 Q1~Q4)을 정책 그룹으로 바꾸고, 그룹마다 정해진 모델로 시리즈별 재고 계획을 만듭니다.
그룹 ↔ 모델 연결은 `config.INV_GROUPS`에만 있고, 4단계의 후보 집합·가설 매핑과는 별개입니다.

| 키 (고정) | 변동성 (CV²) | 고정주문비용 | 기본 label | 모델 |
|---|---|---|---|---|
| Q2 | 높음 | 낮음 | 가 | `SafetyBaseStock` 안전재고 기준재고 |
| Q1 | 높음 | 높음 | 나 | `sS` (s,S) |
| Q3 | 낮음 | 낮음 | 다 | `BaseStock` 기준재고 |
| Q4 | 낮음 | 높음 | 라 | `EOQ` (주문량 = stockpyl.eoq) |

**수요 여유 10% (기본값, `config.INV_DEMAND_MARGIN = 0.10`)**
손잡이(k, p)는 학습 기간 실제 수요로 튜닝하고, 최종 계획(재주문점·목표 재고·주문량)은 학습 수요를 10% 크게 보고 세웁니다
(μ, σ, 연 수요, 리드타임 수요 표준편차, 주별 수요에 1.1을 곱함). 학습 1년치에 딱 맞춘 계획은 다음 해에 절반 가까이 목표를 놓쳐서
"수요가 10% 늘어나도 버티게" 여유를 둔 것입니다. 시험 수요는 바꾸지 않습니다. 원래대로 하려면 `--demand-margin 0`.

이전 비용 기준(h = 0.20, 품절비 없음)으로 수요 여유와 라 그룹 모델을 정할 때의 비교입니다. 현재 비용 기준 결과는 위 '분석 요약'에 있습니다.

| 2024 시험 (1,800 시리즈) | 여유 0%, 라 = P2 | 여유 10%, 라 = P2 | **여유 10%, 라 = EOQ** |
|---|---|---|---|
| 목표 달성 | 1,149개 (63.8%) | 1,338개 (74.3%) | **1,350개 (75.0%)** |
| 총비용 | 11,896,622원 | 13,334,853원 | **12,110,178원** |

**모델 규칙** (주 단위, L' = L + 1, H = h·c)
- **SafetyBaseStock** (가, `inventory/models/safety_base_stock.py`)
  1. 임계비율 CR = p / (p + h). p = 품절 1개·1주 비용, h = 보관 1개·1주 비용 (`cost_model`과 같은 값). 옵션 `INV_SSBS_PENALTY_UNIT = "per_unit"`(결품 1개당 1회)이면 CR = 1 − h·R/p
  2. z = Φ⁻¹(CR). z < 0이면 0으로 막고 `z_clamped` 표시 (음수 안전재고 금지)
  3. 보호기간 T = R + L = L' (R = 1주), 안전재고 SS = z·σ·√T. `INV_SSBS_USE_LT_VARIABILITY = True`면 σ√T 대신 σ_T = √(T·σ² + μ²·σ_L²) (σ_L = 학습기간 PO 실측)
  4. 목표 재고 S = μ·T + SS, S와 SS는 정수로 올림
  5. 매주 주문량 q = max(0, S − 재고포지션), 재고포지션 = 보유 + 주문 중 − backorder
  - σ = 0이거나 학습기간 수요 > 0인 주가 8주(`INV_SSBS_MIN_WEEKS`) 미만이면 SS = 0, `low_data` 표시 (2024 계획에서는 해당 0개, 가 그룹 수요 주 중앙값 89주)
  - 리드타임은 다른 모델과 같이 부품표 `lead_time_days`에서 L = ceil(일/7)
  - 분석적 기대비용(주당, R = 1): G(z) = φ(z) − z·(1 − Φ(z)), E[B] = σ√T·G(z), E[I] = SS + σ√T·G(z), C = K/R + h·E[I] + p·E[B]. `annual_cost_formula` = 52·C. z가 최적이면 C = K/R + (h+p)·σ√T·φ(z) (테스트로 검산)
  - 손잡이는 CR이고 **튜닝하지 않습니다**. 이 프로젝트의 품절비는 p = α/(1−α)·h라서 CR = α = 목표(가 그룹은 전부 C등급 → 0.80, z = 0.84)
- **다 그룹 BaseStock과 다른 점**

  | | 다 BaseStock | 가 SafetyBaseStock |
  |---|---|---|
  | 목표 재고 S | 학습기간 L'주 누적수요의 **경험분포 분위수** | **정규분포 식** μT + z·σ√T |
  | 안전재고 계수 | p를 학습기간 **시뮬레이션 이분탐색**으로 맞춤 (충족률 목표) | z = Φ⁻¹(p/(p+h)), **비용 비율로 바로 계산** (튜닝 없음) |
  | 맞추는 서비스 지표 | 충족률(fill rate) | 주기 서비스수준(정규 가정) |
  | 리드타임 흔들림 | 반영 안 함 | 옵션으로 σ_T에 반영 |
  | 예외 처리 | 없음 | z < 0 → 0, 데이터 부족 → SS = 0, 정수 올림 |
  | 기대비용 | 근사식 | 정규 손실함수로 기대 백오더·보유량·주당 비용 계산 |

- **sS**: 기존 로직 그대로입니다(s = μL' + k·σ√L', S = s + Q_eoq). 공식 주문량 = S − s + E[U], E[U] ≈ (σ² + μ²)/(2μ)이고, 시뮬레이션 평균은 `sim_avg_order_qty`에 따로 둡니다.
- **BaseStock**: 기존 로직 그대로입니다(S = 학습기간 L'주 누적수요의 p 분위수, 매주 S까지). 공식 주문주기는 1주, 주문량은 μ입니다.
- **EOQ** (`inventory/models/eoq.py`)
  - 주문량: stockpyl 원본 `economic_order_quantity(K, h, λ)`로 Q* = √(2Kλ/h)를 구합니다. K = 부품 FOC, h = 연 보유비용 H, λ = 연 수요 52μ. Q = max(round(Q*), 1)
  - 재주문점: s = μL' + k·σ√L'. 매주 점검해 IP ≤ s이면 IP > s가 될 때까지 Q의 배수를 주문합니다. 공식 주문주기는 Q/μ입니다.
  - 연 비용 근사(`annual_cost_formula`) = stockpyl g(Q) = Kλ/Q + hQ/2 + 안전재고 보유비
  - stockpyl 원본 사본: `inventory/models/vendor/stockpyl_eoq.py` (stockpyl 1.0.2 `eoq.py`, MIT, **수정 금지**). 원본과 같은지(wheel RECORD 해시)와 원본 문서 예제 `economic_order_quantity(8, 0.225, 1300) = (304.047, 68.411)`을 `tests/test_models.py`가 확인합니다.

**계산 방식**
- **발주비용 S_o**: `--order-cost foc`(기본, 부품별 `fixed_ordering_cost`) 또는 `calibrated`(`INV_S_ORDER`)입니다. Q2·Q3 키 그룹은 FOC가 0이라 EOQ가 0이 되고, 이 경우 `q_floor_hit`으로 기록합니다.
- **손잡이(k 또는 p)**: 기존 `select.tune_knob` 이분탐색으로 학습기간 104주에서 target_fill을 만족하는 최소값을 찾습니다. 손잡이를 비용으로 정하는 모델(`fixed_knob`이 있는 SafetyBaseStock)은 이분탐색을 건너뜁니다. 그 뒤 최종 정책은 수요 여유(`--demand-margin`, 기본 0.10)만큼 키운 학습 수요로 fit합니다.
- **시험기간(2024년 52주)**: 그 값으로 fit한 그대로 시뮬레이션합니다(재튜닝 없음). 리드타임은 `--lt-mode`를 따릅니다.
- **비용 열**(`holding_cost`, `ordering_cost`, `total_cost`)은 시험기간 시뮬레이션을 연 단위로 환산한 값입니다. 공식 근사값은 `annual_cost_formula`에 있습니다.
- **NoDemand 시리즈**는 그룹·모델 없이 `excluded_reason`만 기록하고 계획에서 뺍니다.

| 파일 | 내용 |
|---|---|
| `plan.csv`, `plan.json` | 시리즈별 계획 (같은 내용, JSON에는 meta 포함). part_id, site_id, quadrant, policy_group, policy_group_code, policy_group_name, model, order_cost_source, order_cost, knob, met_train, review_type, order_cycle_weeks, sim_order_interval_weeks, order_qty, reorder_point_s, order_up_to_S, safety_stock, avg_inventory, max_inventory, holding_cost, ordering_cost, total_cost, fill_rate_train, fill_rate_test, met_test, q_floor_hit (+ 보조 열) |
| `group_summary.csv`, `group_summary.json` | 그룹별(INV_GROUPS 순서) 시리즈 수, 모델, 평균·합계 비용, 평균 fill rate(학습·시험), 목표 달성 비율, 학습 미달 수, Q 하한 수 |
| `models.json` | `list_models()` — 모델 카드용 META (이름, 설명, LaTeX 식, 입력, 손잡이) |
| `group_scatter.png` | 1단계 분리 변환 공간에 그룹 색, 사분면마다 그룹 이름·모델 이름·개수 |
| `group_cost_fill.png` | 그룹별 총비용(연) 막대 + 시험기간 평균 fill rate 점 |
| `compare_single.csv`, `compare_single.png` | `--compare-single`: 수요 여유(`INV_COMPARE_MARGINS`)별 그룹별·단일 모델(`INV_COMPARE_SINGLE_MODELS`)의 총비용, 목표 달성 비율, 평균 충족률과 비용–가용률 곡선 |
| `compare_equal_service.csv` | 그룹별 각 점과 같은 가용률에서 단일 모델 비용(선형 보간, 범위 밖은 빈칸)과 절감률 |

CSV는 utf-8-sig(엑셀에서 한글이 안 깨짐), JSON은 UTF-8(`ensure_ascii=False`)로 저장합니다.
그림은 Malgun Gothic → AppleGothic → NanumGothic 순서로 한글 폰트를 찾고, 하나도 없으면 그룹 code로 표시합니다.

**모델 폴더 `inventory/models/`** (파일 이름 = 모델 id 소문자)

| 파일 | 내용 |
|---|---|
| `__init__.py` | `MODEL_REGISTRY`, `POLICY_CLASSES`, `get_model(name)`, `list_models()` |
| `base.py` | Policy 기반 클래스, (s, nQ) 공통 규칙, 공통 식(EOQ, σ_LTD, 분위수, 안전재고), `json_safe` |
| `safety_base_stock.py`, `ss.py`, `base_stock.py`, `eoq.py` | 모델마다 `META`(이름·쉬운 설명·식·입력·손잡이), `compute(p, knob)`(닫힌 식, 순수 함수), Policy 클래스(`fit`/`decide`/`max_inventory`) |
| `vendor/stockpyl_eoq.py` | stockpyl 1.0.2 `eoq.py` 원본 그대로 (numpy·math만 사용, 수정 금지). `vendor/LICENSE_stockpyl.txt` |

`inventory/policies.py`에는 4단계 비교용 정책(`EOQ_ROP`, `RS_Newsvendor`), 비교 기준 `LastYearCopy`, 이름 → 클래스 표(`POLICIES`)가 있습니다.

**서비스 계층 `inventory/planner.py`** (print·파일 쓰기 없음)
- `plan_series(row, overrides=None)`: 한 시리즈의 계획입니다. overrides로 `target_fill`, `h`, `order_cost`(숫자 / "foc" / "calibrated"), `model`, `demand_margin`을 바꿔 볼 수 있습니다.
- `plan_all(rows, overrides=None, workers=1, meta=None)`: `{"meta", "items", "group_summary"}`를 돌려줍니다. meta에 그 시점의 INV_GROUPS가 들어갑니다.
- `compare_single(rows, margins, models)`, `equal_service_cost(curves)`: 그룹별 vs 단일 모델 비용–가용률 비교 (`--compare-single`).

## 데이터 관리
재고 파이프라인(1·2·4·3단계)은 원본(`data/raw`)을 직접 읽지 않습니다. 모든 읽기는 `inventory/datasets.py`를 거칩니다.
- **학습기간** = `data/train/`의 학습 파일 전체
- **시험기간** = 활성 시험 파일 하나
- `--split-date`는 `split-data`에만 있습니다.

### 폴더 구조
```
data/raw/          원본. 읽기 전용 백업 (코드가 수정·삭제하지 않음)
data/master/       부품 속성 (parts_master_ordering_cost.csv). 시간과 무관한 기준 정보
data/train/        학습 파일 (history·PO)
data/test/         시험 파일 (history)
data/trash/        삭제한 파일 보관 (복구용)
data/manifest.json 파일 목록과 상태 (코드만 수정)
data/.lock         재학습 중 잠금 (있으면 추가·삭제·활성화 거부)
```

manifest의 파일 항목은 다음과 같습니다.
- `id`, `role`(train/test), `kind`(history/po, 컬럼으로 자동 판별), `filename`, `protected`, `added_at`, `rows`, `date_min`, `date_max`, `n_parts`, `n_sites`, `sha256`

상태값은 다음과 같습니다.

| 상태 | 의미 |
|---|---|
| `active_test` | 지금 쓰는 시험 파일 (기본 `base_history_test`) |
| `training_version` | 학습 파일들의 (id, sha256) 해시 |
| `last_trained_version` | 마지막으로 학습을 끝낸 버전 |
| `needs_retrain` | 위 두 버전이 다르면 true |

### 기본 분리: `python main.py split-data [--overwrite]`
- 기준일은 2024-01-01입니다(`--split-date`로 변경).
- `supply_chain_history.csv`는 date 기준으로 `base_history_train`(이전)과 `base_history_test`(이후)로 나눕니다.
- `purchase_orders.csv`는 order_date 기준으로 `base_po_train`과 `base_po_test`로 나눕니다.
- 루트의 `parts_master_ordering_cost.csv`는 `data/master/`로 복사합니다. 원본은 루트에 남습니다.
- base 파일은 `protected: true`입니다. 이미 있으면 `--overwrite` 없이는 거부하고, 나눈 파일의 행 수 합계가 원본과 같은지 확인합니다.
- `quality_incidents.csv`처럼 파이프라인이 안 쓰는 파일은 그대로 둡니다.

| 파일 | 역할 | 행 수 | 기간 |
|---|---|---|---|
| `base_history_train` | 학습 | 187,200 | 2022-01-03 ~ 2023-12-25 (104주) |
| `base_history_test` | 시험 | 93,600 | 2024-01-01 ~ 2024-12-23 (52주) |
| `base_po_train` | 학습 | 19,864 | 발주일 2022-01-03 ~ 2023-12-25 |
| `base_po_test` | 시험 (참고용) | 9,802 | 발주일 2024-01-01 ~ 2024-12-23 |

**학습기간의 끝** `train_end()` = 학습 history의 마지막 주(월요일) + 6일, 기본은 2023-12-31입니다. 2단계의 실측 리드타임 규칙 "입고까지 학습기간 안에 끝난 PO만"은 receipt_date ≤ train_end()로 적용합니다(마지막 주 12/26~31 입고 162건 포함).

### 파일 추가: `python main.py data add --role train|test 파일.csv`
- **형식**: `.csv`만, 최대 20MB입니다.
- **인코딩**: utf-8 → utf-8-sig → cp949 순서로 읽고, utf-8-sig로 다시 저장합니다. 파일명이 겹치면 `_2`, `_3`을 붙입니다.
- **필수 컬럼**: history는 `date, site_id, part_id, consumption_qty`, PO는 `part_id, order_date, receipt_date`입니다. 빠지면 거부합니다.
- **제외하고 저장하는 행** (개수를 표시함)
  - 날짜 오류(월요일이 아닌 history 날짜 포함)
  - 수요량 음수·비수치
  - 입고 < 발주
  - 파일 안 중복 키
  - **data/master에 없는 part_id**: "부품 정보가 없어요 — data/master에 먼저 추가하세요"라는 목록이 나옵니다.

| 학습 파일 | 시험 파일 |
|---|---|
| 기존 학습 파일과 (날짜, part_id, site_id)가 겹치면 **거부** (같은 수요가 두 번 더해지는 것 방지). PO는 po_id 중복 거부 | history만 허용 |
| 활성 시험 파일 기간과 겹치면 경고 | 학습기간과 겹치면 경고 (결과가 실제보다 좋게 나올 수 있음) |
| 일부 시리즈가 빈 주는 수요 0으로 계산된다고 경고 | 학습에 없는 시리즈는 시험 계산에서 빠짐, 학습 시리즈 중 없는 것은 시험 지표가 빔 |
| 추가되면 `needs_retrain = true` | 4주 미만이면 거부, 4~12주면 경고, **자동 활성화하지 않음** |

### 삭제와 시험 파일 바꾸기
- **삭제**: `python main.py data remove <id>`
  - 실제로 지우지 않고 `data/trash/<시각>_<파일명>`으로 옮깁니다.
  - protected(base) 파일은 지울 수 없습니다.
  - 활성 시험 파일을 지우면 `base_history_test`로 되돌립니다.
  - 학습 파일을 지우면 `needs_retrain = true`가 됩니다.
- **시험 파일 바꾸기**: `python main.py data activate <id>`
  - 학습 버전은 그대로라 재학습은 필요 없습니다.
  - 시험 평가만 `python main.py plan-inventory --overwrite --no-show`로 다시 하면 됩니다.

### 재학습: `python main.py retrain [--full]`
- **순서**: classify-demand → build-params → plan-inventory. `--full`이면 그 뒤에 select-models(4단계)까지 실행합니다.
- **이전 결과 보관**: 덮어쓰기 전에 `results/inventory/{1_classify, 2_params, 3_plan}`을 `results/archive/<이전 training_version>/`으로 복사합니다. 최근 3개만 보관합니다.
- **잠금**: 실행 중에는 `data/.lock`이 있어 파일 추가·삭제·활성화가 거부됩니다.
- **완료 후 기록**
  - `last_trained_version`을 갱신합니다.
  - 각 결과 폴더에 `training_info.json`(학습 버전, 학습 파일, 학습·시험 기간)을 남깁니다.
  - 1단계 `classify_meta.json`과 3단계 `plan.json` meta에도 같은 정보를 넣습니다.
- **발주비용 S 보정**: 보정값이 `config.INV_S_ORDER`와 0.5% 넘게 다르면 경고만 하고 config는 바꾸지 않습니다.
- **진행 표시**: `inventory/retrain.py`의 `retrain(steps, progress=…)`는 진행 콜백(단계 이름, 진행률, 메시지)을 받습니다. 웹 진행 표시에 쓸 수 있습니다.

### 시험 데이터 분류 확인: `inventory.demand.classify_test(file_id=None)`
- 시험 데이터 CV²에 **학습 meta(ε, CV² 기준, s_a, s_b)를 그대로** 적용해 시험 그룹과 sep_x, sep_y를 계산합니다(재계산 없음).
- 학습 그룹 × 시험 그룹 교차표와 그룹 변경 여부를 돌려줍니다.
- 적용 모델은 항상 **학습 그룹 기준**입니다. 시험 데이터를 보고 모델을 고르면 답을 미리 보는 셈이라, 시험 그룹은 분류가 유지되는지 확인하는 용도로만 씁니다.

### 복구 방법
- **지운 파일 되살리기**: `data/trash/<시각>_<파일명>`을 다른 곳으로 옮긴 뒤 `python main.py data add --role …`로 다시 추가합니다. 점검을 다시 거칩니다.
- **base 파일이 망가졌을 때**: `python main.py split-data --overwrite`로 `data/raw`에서 다시 만듭니다.
- **이전 결과가 필요할 때**: `results/archive/<버전>/`에서 복사합니다.
- **재학습이 비정상 종료됐을 때**: `data/.lock`을 지운 뒤 다시 실행합니다.

### 주의사항
- 학습 파일끼리 (날짜, part_id, site_id)가 겹치면 안 됩니다. 기간을 늘리려면 **새 기간만** 담은 파일을 추가하세요.
- 부품 정보(단가, 리드타임, 등급, FOC)는 `data/master`에만 둡니다. 새 부품은 마스터에 먼저 추가해야 이력 행이 들어갑니다.
- 학습 파일을 바꾼 뒤에는 `data list`의 `needs_retrain`을 확인하고 `retrain`을 실행하세요.

## 웹 화면
한 페이지 화면입니다: ① 데이터 관리 → ② 시험 데이터 처리·검증.
계산은 전부 `inventory/` Python 함수가 하고, 화면(HTML + CSS + 순수 JS + Chart.js 로컬 사본)은 받은 값을 그리기만 합니다.

### 설치
```bash
pip install -r requirements.txt     # fastapi, uvicorn, python-multipart (테스트용 httpx) 포함
```
Chart.js 4.4.1은 `web/vendor/chart.umd.min.js`에 들어 있어 인터넷이 없어도 됩니다.

### 실행 순서
```bash
python main.py retrain                                  # 1) 학습 결과가 없거나 학습 데이터가 바뀌었으면 먼저
uvicorn web_app:app --host 127.0.0.1 --port 8000        # 2) 서버 켜기 (내 컴퓨터에서만 열림)
```
3) 브라우저에서 http://127.0.0.1:8000 을 엽니다. 학습 결과가 없으면 화면에 "먼저 python main.py retrain을 실행하세요"가 나옵니다.

### 화면에서 할 수 있는 일 (① 데이터 관리)
| 하고 싶은 일 | 방법 |
|---|---|
| 파일 추가 | 학습 또는 시험 표 아래 **파일 올리기** → 점검표(저장 행 수, 빠진 행, 확인할 점)가 바로 보입니다. 양식은 **양식 내려받기** |
| 파일 삭제 | 추가한 파일의 **삭제** → 확인 창. `data/trash/`로 옮겨지고 복구할 수 있습니다. 🔒 기본 파일은 지울 수 없습니다 |
| 시험 파일 바꾸기 | 시험 표의 라디오 버튼. 다시 학습할 필요는 없고 ②가 새 파일 기준으로 바뀝니다 |
| 다시 학습 | 학습 파일이 바뀌면 노란 배너 **다시 학습하기** → 단계 이름과 진행 막대가 보이고, 끝날 때까지 파일 버튼은 잠깁니다 (`retrain`과 같은 단계) |
| 검증 | ②-4 **검증 실행** → 요약 카드, 방식별 비교 표(나의 방식 · ① · ②), 그룹별 그래프(비용 막대, 충족률 검은 선, 목표 빨간 선), 부품·기지별 개선 효과 표 ①②(비용 감소율 큰 순, 표 위에 "○○보다 총비용은 몇 % 낮고, 평균 충족률은 몇 %p 높아요" 한 줄 요약), CSV 내려받기. 기록은 `results/web_runs/<시각>/`(`items.csv`, `summary.json`) |

업로드 양식(주별 사용량, history)의 필수 컬럼: `date`(월요일, YYYY-MM-DD), `site_id`, `part_id`, `consumption_qty`.
학습용 발주 기록(PO)은 `part_id`, `order_date`, `receipt_date`가 필수입니다. 규칙은 '데이터 관리'의 파일 추가와 같습니다.

### 검증이 하는 일 (`inventory/web_validate.py`)
- 활성 시험 파일의 시리즈마다 3단계 계획의 모델·손잡이를 학습 그룹 기준으로 그대로 적용합니다 (재튜닝 없음, `evaluate_inv.simulate_test` 재사용).
- 학습에 없는 부품·기지, 학습기간 수요가 없는 시리즈는 빠지고 개수·이유가 화면에 나옵니다.
- 비교 기준은 ① 작년 그대로(`LastYearCopy`, 수요 여유 없음), ② 표준 모델 통일(전부 EOQ, 3단계 `standard_model_knobs.csv` 손잡이, 나의 방식과 같은 수요 여유)을 같은 수요·리드타임·발주비용으로 돌린 결과입니다. "방식별 비교" 표에 보관비·주문비·품절비·총비용·충족률이 나란히 나오고, 부품·기지별 개선 효과 표가 ①·② 두 개 나옵니다. 3단계 결과에 `standard_model_knobs.csv`가 없으면 ②만 건너뛰고 안내합니다.
- 비용은 시험기간 동안의 합계(원)입니다. 기본 시험 파일(52주)이면 3단계 `plan.csv`의 시험 결과와 같습니다 (`tests/test_web.py`).
- 학습 데이터가 바뀌어 재학습이 필요하면 계산하지 않고 "학습 데이터가 바뀌었어요. 먼저 다시 학습해 주세요"를 돌려줍니다.

### 고치는 곳
| 바꾸고 싶은 것 | 파일 |
|---|---|
| 화면 문구 (소개글, 단계 설명, 결과 문장 틀, 버튼 글자) | `web/content.js` |
| 그룹 이름·색·설명 | `config.py`의 `INV_GROUPS` ('그룹 이름 바꾸는 법'). 서버를 다시 켜면 반영됩니다 |
| 모델의 쉬운 설명 | `inventory/models/*.py`의 `META["plain_ko"]` → `python main.py plan-inventory --relabel-only`로 `models.json` 갱신 |

### API
| 경로 | 내용 |
|---|---|
| `GET /api/overview` | 부품·기지·시리즈 수, 학습 기간·버전, 그룹(이름·색·설명·모델), models.json |
| `GET /api/datasets` | 파일 목록, 활성 시험 파일, needs_retrain, 재학습 중 여부 |
| `POST /api/datasets/train`, `/api/datasets/test` | 업로드 → 점검표 |
| `DELETE /api/datasets/{id}`, `POST /api/datasets/{id}/activate` | 삭제(휴지통), 시험 파일 선택 |
| `POST /api/retrain`, `GET /api/jobs/{job_id}` | 백그라운드 재학습(한 번에 하나), 진행 상태 |
| `GET /api/classification`, `/api/test/overview`, `/api/test/classification` | 학습 산점도 점, 시험 파일 요약, 시험 점 + 교차표 |
| `POST /api/validate`, `GET /api/runs`, `/api/runs/{run_id}/items.csv` | 검증 실행, 최근 5개, CSV |
| `GET /api/template` | 업로드 양식 CSV |

오류는 항상 `{"error": "한국어 문장"}`이고 화면 오른쪽 아래에 그대로 표시됩니다.

## 그룹 이름 바꾸는 법
1. **수정 위치**: `config.py`의 `INV_GROUPS`입니다. 파일에서 `★ 그룹 이름 수정 지점`을 검색하면 바로 찾을 수 있습니다.

   | 필드 | 의미 | 예 |
   |---|---|---|
   | `label` | 표와 그림에 쓰는 짧은 이름 | 가 |
   | `code` | 파일명·HTML id·URL용 ASCII 이름 | ga |
   | `display_name` | 최종장에서 붙일 설명형 이름 (비어 있으면 "그룹 {label}") | 고변동·저주문비용형 |
   | `model` | 모델 id (`inventory/models` 레지스트리) | SafetyBaseStock |
   | `color` | 그림·웹 화면 색 (`#RRGGBB`, 색약 대응 팔레트 권장) | #E69F00 |
   | `description` | 웹 화면 그룹 카드의 쉬운 설명 (비우면 안 됨) | 수요가 들쭉날쭉하지만, … |

2. **바꿔도 되는 것**: `label`, `code`, `display_name`, `color`, `description`
   **바꾸면 안 되는 것**: 키 `Q1`~`Q4`. `model`도 모델 자체를 바꾸려는 게 아니면 그대로 둡니다.
3. **규칙**
   - `label`과 `code`는 그룹끼리 중복될 수 없습니다.
   - `code`는 영문 소문자로 시작하고 소문자·숫자·밑줄만 씁니다(`^[a-z][a-z0-9_]*$`).
   - `display_name`이 비면 "그룹 {label}"로 표시합니다.
   - `color`는 `#`과 16진수 6자리(`^#[0-9A-Fa-f]{6}$`), `description`은 비어 있으면 안 됩니다.
   - 딕셔너리 순서가 표시 순서입니다.
   - `plan-inventory` 시작 시 `validate_groups()`가 위 규칙을 검사합니다.
4. **순서**
   ```bash
   # 1) config.py의 INV_GROUPS 수정
   python main.py plan-inventory --relabel-only     # 시뮬레이션 없이 이름 컬럼·JSON·그림만 다시 생성
   python -m pytest tests
   ```
   `--relabel-only`는 숫자 컬럼이 전후로 같은지 확인하고, 다르면 중단합니다. `--overwrite` 없이 실행할 수 있습니다.
5. **바뀌는 것과 바뀌지 않는 것**
   - **바뀌는 것**: 웹 화면(서버를 다시 켜면 바로 반영), `plan.csv`/`plan.json`과 `group_summary.csv`/`.json`의 이름 컬럼(`policy_group`, `policy_group_code`, `policy_group_name`), JSON meta의 그룹 정보, `group_scatter.png`·`group_cost_fill.png`
   - **바뀌지 않는 것**: 모든 숫자 결과, 1·2·4단계 결과
6. **예시**: `"Q2": {"label": "가", "code": "ga", "display_name": "고변동·저주문비용형", "model": "SafetyBaseStock", "color": "#E69F00", "description": "…"}`로 바꾸면 이렇게 보입니다.
   - Q2 시리즈의 `policy_group_name`이 "그룹 가"에서 "고변동·저주문비용형"으로 바뀝니다(`policy_group`은 "가" 그대로).
   - `group_scatter.png` 왼쪽 위 상자와 범례가 "고변동·저주문비용형 (n=263) / 연속점검 (s,Q) 정책"이 됩니다.
   - `group_cost_fill.png`의 첫 막대 이름도 같은 문구가 됩니다.
7. **그룹 이름이 쓰이는 코드 위치**: 모두 `inventory/groups.py` 함수를 통해서만 가져옵니다.
   - `inventory/groups.py`: 조회 함수 `group_label`, `group_code`, `group_title`, `group_model`, `group_columns`, `ordered_keys`, `validate_groups`
   - `inventory/planner.py`: 출력 컬럼 3개, `group_summary`, meta의 `groups`, `relabel`
   - `inventory/plots.py`: 그림의 라벨·범례·색
   - `web_app.py` → `/api/overview`: 웹 화면은 이름·색·설명을 전부 API로 받아 그립니다(`web/*.js`에 그룹 값 없음)
   - `main.py`: `plan-inventory` 모드(검사, 콘솔 출력, `--relabel-only`)
   - 하드코딩 검사는 `tests/test_groups.py::test_no_hardcoded_group_names_outside_config`와 `test_no_hardcoded_group_values_in_web_js`가 합니다.

## 프로젝트 진행 이력
발표의 "진행 과정" 슬라이드용 요약입니다. 수치는 각 시점의 웹 검증 기록(`results/web_runs/`, `X/web_runs/`)과 결과 보관본(`results/archive/`)에서 가져왔습니다.

| 시기 | 한 일 | 결과·결정 |
|---|---|---|
| 2026-09 초 | 주제 설정: 군용 항공기 수리부속 최적 재고관리. 아웃풋 = 주문주기·주문량·재고량 | 연구목적 메모 |
| 09-09 | 의사결정나무로 부품 분류 발표 (`inventory_classification_tree_발표자료_1.pptx`) | 분류 기준 세분화 필요 |
| 09-16 | 분류 프로토타입 (`../classfication/`): 중요도·수리 가능·유효기간 3개 피처 → A/B/C, DecisionTree와 CategoricalNB 비교 | 데이터 흐름도 작성 |
| 09-30 | KNN 4사분면 분류기 (`X/knn_old/`) | 이후 규칙 기반 분류로 교체 |
| 10-07 | 청사진 (`수리부속 최적 재고관리 청사진.pptx`) | 전체 흐름 확정 |
| 10-13 | 재고 파이프라인 첫 결과: 고정주문비용 × CV² 4그룹. 가 SQ · 나 sS · 다 BaseStock · 라 PowerOfTwoEOQ. h = 0.20, 품절비 없음 | 총비용 1,190만, 목표 달성 63.8% |
| 10-14 | 수요 여유 10% 도입 | 목표 달성 63.8% → 74.3% |
| 10-14 | 라 그룹 모델 비교: PowerOfTwoEOQ 1,333만, BaseStock 1,775만, SQ·EOQ 1,211만 | **라 = EOQ 채택** |
| 11-01 | 비용 근거 정리(교수님 피드백): 보관비율 15%, 품절비는 목표 서비스수준에서 역산 | 메모 `1. 부품을 4 type으로 분류` |
| 11-03 | 코드 정리: KNN·5~7단계 실험을 `X/`로 이동, 단계 번호 정리 | 결과 숫자 변화 없음 |
| 11-04 | 비용 기준 교체: h 0.20 → 0.15, 품절비 추가, 목표 A 0.99/B 0.95/C 0.90 → 0.90/0.85/0.80 | |
| 11-04 | 가 그룹 SQ → **SafetyBaseStock** 교체 (SQ는 주문비 0이면 Q = 1로 떨어져 의미 없음) | 가 그룹 비용 529,547 → 510,339원 |
| 11-04 | 비교 기준 ① 작년 그대로(`LastYearCopy`) 추가, ② (s,Q) 4주치 통일(`CurrentRule`, 당시 이름 '기존 방식') 복원 | |
| 11-05 | 이전 K 기준 최종 결과 | 862만, 목표 달성 77.8%, ① 대비 46.0% · ② 대비 13.9% 절감 |
| **11-26** | **고정주문비용을 새 K 값으로 교체** (164.96~894.34 → 5.19~190.33) | **690만, 목표 달성 73.8%, ① 대비 27.6% 절감, ② 대비 0.9% 더 비쌈** |
| 11-26 | 단일 모델 비교·민감도 분석 재실행, README·CLAUDE.md 갱신 | 4단계 모델 선정은 네 타입 모두 sS |
| 12-01 | 웹 화면 정리: ③ 주문 계획·④ 용어 사전 삭제 | 결과 숫자 변화 없음 |
| 12-02 | 비교 기준 ③ **표준 모델 통일(전부 EOQ)** 추가, 단일 모델 비교를 EOQ·sS·SafetyBaseStock·BaseStock 4개로 확대, 웹 요약 문장을 "총비용 몇 % · 충족률 몇 %p"로 변경 | 전부 EOQ보다 총비용 0.7% 낮고 충족률 1.1%p 높음 (같은 가용률 기준 1.4~2.2% 쌈) |
| 12-02 | 비교 기준 '(s,Q) 모델 통일 (주문량 4주치)'(옛 '기존 방식') 삭제 → 비교 기준은 ① 작년 그대로, ② 표준 모델 통일(전부 EOQ) 두 개 | 나의 방식 690만: ① 대비 총비용 27.6% 낮고 충족률 26.2%p 높음, ② 대비 0.7% 낮고 1.1%p 높음 |
| 12-03 | 깃허브 공개 저장소에 코드·데이터·결과 공유, README에 '처음 받는 사람용' 안내 추가 | 결과 숫자 변화 없음 |

**수치 변화 한눈에 보기** (2024 시험, 1,800 시리즈)

| 시점 | 설정 | 총비용 | 목표 달성 |
|---|---|---|---|
| 10-13 | h 0.20, 품절비 없음, 여유 0%, 라 = PowerOfTwoEOQ | 1,190만 | 63.8% |
| 10-14 | + 여유 10%, 라 = EOQ | 1,211만 | 75.0% |
| 11-05 | h 0.15, 품절비 포함, 목표 하향, 가 = SafetyBaseStock | 862만 | 77.8% |
| 11-26 | + 새 K 데이터 | **690만** | **73.8%** |

(10월 결과는 품절비가 없는 비용 기준이라 11월 이후 숫자와 직접 비교할 수 없습니다.)

## 정리 기록 (2026-11-03)
- **X로 옮김**: 처음 만든 KNN 4사분면 분류기(`plot`·`split`·`train`·`predict`·`evaluate` 모드와 파일), 5·6·7단계(`evaluate-inventory`·`sensitivity`·`knn-type`)와 결과, stockpyl 계산 방식(`--method stockpyl`, `stockpyl_port.py`), 3단계 변형 결과, `docs/` 흐름도, 이전 웹 검증 기록. 자세한 목록은 `X/README.md`.
- **합침**: `classifier.py` → `inventory/classifier.py`(foc_cv2만), `plotter.py`의 재고 그림 → `inventory/plots.py`, `data_loader.py` → `demand.load_parts`, `evaluate_inv.simulate_test` → `simulate.simulate_test`.
- **이름 정리**: `models/sq_continuous.py` → `models/sq.py`, `models/ss_policy.py` → `models/ss.py`.
- **단계 번호 정리**: 실행 순서대로 1 분류 → 2 파라미터 → **3 최종 계획**(옛 8단계, `8_plan` → `3_plan`) → **4 후보 정책 비교**(`4_select` → `4_baseline`). 옛 3단계(시뮬레이터)는 실행 단계가 아니라 '계산 엔진'으로 부릅니다. 결과 폴더 이름은 `config.INV_STAGE_DIRS` 한 곳에서 정합니다. 위 'X로 옮김'의 5·6·7단계는 옛 번호입니다.
- **줄인 것**: `main.py` 985 → 535줄, `config.py` 248 → 152줄, `requirements.txt`에서 scikit-learn·openpyxl 제외, `plan.csv`에서 `method`·`stockout_cost_implied` 열 제외.
- **결과 확인**: 정리 뒤 `retrain --full` 결과가 정리 전과 같습니다(1·2·4·3단계 모든 숫자 열 동일).
- 정리 전 코드는 정리 작업 중 만든 백업에서 되살릴 수 있습니다(필요하면 요청).
- **비교 기준 두 개**: ① 작년 그대로(`LastYearCopy`, 이전 기간 수요를 그대로 반영)를 주 비교 기준으로 추가했고, ② (s,Q) 4주치 통일(`CurrentRule`, 당시 이름 '기존 방식')은 한때 지웠다가 두 번째 비교 기준으로 되살렸습니다. 실제 현행 발주 기록은 소비와 맞지 않아, ②는 현행 실적이 아니라 '단일 규칙' 가정입니다.
- **가 그룹 모델 교체**: `SQ`(재고 ≤ s이면 EOQ만큼 주문)는 라 그룹 EOQ와 사실상 같은 구조이고, 가 그룹은 주문비가 0이라 Q가 1로 떨어져 독자적인 모델이 아니었습니다. 그래서 가 그룹을 `SafetyBaseStock`(비용 비율로 정한 안전재고 + 매주 보충)으로 바꾸고 `models/sq.py`는 `X/old_models/sq.py`로 옮겼습니다. 앞으로 가 그룹에 SQ를 쓰지 않습니다.

## 데이터 교체 기록 (2026-11-26)
- **고정주문비용을 새 K 값으로 교체**: 루트 `parts_master_ordering_cost.csv`를 `parts_master_with_K (1).csv` 내용으로 바꿨습니다. 마지막 컬럼 `fixed_order_cost_K`는 이름만 `fixed_ordering_cost`로 바꿨습니다. 코드는 바꾸지 않았습니다.
- 바꾼 파일을 `data/master/`에 복사하고 `retrain --full`, `plan-inventory --compare-single`, `sensitivity`, 웹 검증(`results/web_runs/20261126_084537`)을 다시 실행했습니다. 수요 원본(`data/raw`)은 그대로라서 `split-data`는 다시 하지 않았습니다.
- **바뀐 결과**: 그룹 배정은 같고 ε만 13.62 → 1.86으로 바뀌었습니다. 총비용 862만 → 690만, 목표 달성 77.8% → 73.8%. 작년 그대로 대비 절감은 46.0% → 27.6%, (s,Q) 4주치 통일 대비는 13.9% 절감 → 0.9% 더 비쌈. 4단계 모델 선정은 네 타입 모두 `sS`입니다.
- `results/archive/0ff214b6e2/1_classify`는 새 데이터 결과로 덮어써졌습니다. 같은 학습 버전으로 두 번 실행했기 때문입니다. `2_params`, `3_plan`은 이전 FOC 결과가 그대로 남아 있습니다.

## 웹 화면 정리 (2026-12-01)
- ③ 주문 계획 찾아보기와 ④ 용어 사전을 지웠습니다. 화면에는 ① 데이터 관리와 ② 시험 처리·검증만 남았습니다.
- 함께 지운 것: `/api/series`, `/api/plan/...` 주소, `web_views.series_list`·`plan_detail`, `charts.planChart`, 용어 풍선(`.term`)·탭 스타일. 부품별 계획 숫자는 `results/inventory/3_plan/plan.csv`에 그대로 있습니다.

## 비교 기준 ③ 추가 (2026-12-02)
- 단일 모델 비교의 대표를 **전부 EOQ(교과서 표준 모델로 통일)**로 정하고, 전부 sS·SafetyBaseStock·BaseStock도 같은 조건으로 함께 보고합니다(`INV_STANDARD_MODEL`, `INV_COMPARE_SINGLE_MODELS`).
- 3단계(`plan-inventory`)가 같은 조건으로 전부 EOQ 계획을 함께 계산해 손잡이를 `standard_model_knobs.csv`에 저장하고, 웹 검증이 이를 비교 기준 ③으로 씁니다(비교 표 행, 그래프 막대, 개선 효과 표 ③).
- 그룹별 모델 설정은 바꾸지 않았습니다(가 SafetyBaseStock · 나 sS · 다 BaseStock · 라 EOQ). 결과: 나의 방식 690만, 전부 EOQ 695만(0.7% 절감, 목표 달성 +3.2%p).
- **이름 바꿈**: 비교 기준 ② '기존 방식'을 쓰는 모델이 드러나게 **'(s,Q) 모델 통일 (주문량 4주치)'**로 바꿨습니다(코드 이름 `CurrentRule`은 그대로). ③ '표준 모델 통일 (전부 EOQ)'과 같은 형식입니다.
- **비교 기준 삭제 (2026-12-02)**: '(s,Q) 모델 통일 (주문량 4주치)'(`CurrentRule`, 옛 이름 '기존 방식')를 코드·화면·문서에서 지웠습니다. 비교 기준은 ① 작년 그대로, ② 표준 모델 통일(전부 EOQ, 옛 번호 ③) 두 개입니다. 위 11월 기록의 '기존 방식' 숫자는 당시 결과입니다.
