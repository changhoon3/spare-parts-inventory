# CLAUDE.md — 수리부속 최적 재고관리 (캡스톤)

이 파일은 모든 작업의 기준이다. 단계별 지시는 사용자가 한 번에 하나씩 준다.

## 목표

군용 항공기 수리부속의 품목×기지별 재고 정책을 정한다.
아웃풋 3종: **주문주기(주)**, **주문량(개)**, **재고량(재주문점 s, 목표재고 S, 안전재고)**.
흐름: 고정주문비용 × 수요 변동(CV²)으로 4타입 분류 → 학습기간 시뮬레이션으로 타입별 모델 확정 → 2024년 시뮬레이션으로 비용 검증.

## 기존 코드

README.md의 "Parts Scatter Classifier + KNN"이 이미 있다.

- 기존 모드 `plot` `split` `train` `predict` `evaluate`는 지금과 똑같이 동작해야 한다(회귀 금지).
- 새 기능은 새 모드·새 모듈로 추가한다. 분류 함수는 `classifier.py`의 `@register` 레지스트리를 쓴다.
- 새 모드를 추가하면 README의 모드 표와 예시 명령도 갱신한다.

## 데이터

재고 파이프라인은 `data/raw`를 직접 읽지 않고 `inventory/datasets.py`(manifest)를 거친다. 학습기간 = `data/train/` 학습 파일 전체, 시험기간 = 활성 시험 파일. `--split-date`는 `split-data`에만 둔다.

| 파일 (위치) | 쓰는 컬럼 |
| --- | --- |
| `data/master/parts_master_ordering_cost.csv` (`INV_PARTS_PATH`, 원본은 루트에 둔 파일을 split-data가 복사) | part_id, unit_cost, lead_time_days, criticality_class, part_family, is_repairable, supplier_risk_class, shelf_life_days, fixed_ordering_cost — 재고 파이프라인의 유일한 부품 표 |
| `data/train/*history*.csv`, `data/test/*history*.csv` (원본 `data/raw/supply_chain_history.csv`) | date(월요일, 주간), site_id, part_id, consumption_qty |
| `data/train/*po*.csv` (원본 `data/raw/purchase_orders.csv`) | po_id, part_id, order_date, receipt_date (+ supplier_id, site_id, promised_date, ordered_qty, received_qty) |
| `data/raw/quality_incidents.csv` | 선택 (지금은 안 씀) |

부품 표를 바꾼 뒤에는 루트 파일을 `data/master/`로 복사하고 `retrain --full`을 실행한다. 수요 원본이 그대로면 `split-data`는 필요 없다. Windows 콘솔에서는 `PYTHONIOENCODING=utf-8`을 지정하고 실행한다(cp949면 출력 기호 때문에 멈춤).

`data/raw`는 읽기 전용 백업이다. 루트의 `parts_master.csv`는 기존 KNN 4사분면 모드 전용이며 재고 파이프라인은 참조하지 않는다.
학습기간 끝 `train_end()` = 학습 history 마지막 주 + 6일. PO 실측 리드타임은 receipt_date ≤ train_end()만 쓴다.

알려진 사실 (결과 검증용, 다르면 원인을 찾아 보고):

- 품목 300 × 기지 6 = 1,800 시리즈, 156주(2022-01-03 ~ 2024-12-23), date는 전부 월요일
- 발주 29,666건, 전부 월요일 발주. 실측 리드타임(receipt − order)과 lead_time_days의 상관 0.998
- `on_hand_qty`와 발주 수량은 소비와 맞지 않는다(입고 = 소비의 67%, 재고 항등식이 26% 주에서 불일치). 현재 성과 지표나 초기 재고로 쓰지 않는다.
- fixed_ordering_cost: 157개 부품은 정확히 0, 143개는 5.19~190.33 (중앙값 37.18 → ε = 1.86). 0인 부품 = criticality_class C 전부, 양수 = A·B 전부.
  - 2026-11-26 새 K 값으로 교체했다. 원래 컬럼 이름 `fixed_order_cost_K`를 `fixed_ordering_cost`로 바꿔 쓴다(코드는 그대로). 이전 값은 164.96~894.34.
  - 부품 표에 annual_demand, avg_order_qty, holding_cost_H 컬럼도 있지만 파이프라인은 쓰지 않는다.

## 고정된 설계 결정 (바꿔야 하면 먼저 물어볼 것)

- 분석 단위: (part_id, site_id), 주 단위. 수요 = consumption_qty.
- 기간: 학습 = date < 2024-01-01 (104주), 시험 = 2024년 (52주). 학습에서 추정·튜닝·선정한 값은 시험에서 다시 맞추지 않는다(누수 금지).
- 수요 분류 (고정주문비용 × CV², `classifier.py`의 `foc_cv2`):
  - X = 부품 fixed_ordering_cost(FOC). ε = `INV_FOC_ZERO_RATIO`(0.05) × median(FOC > 0인 부품). FOC ≤ ε 낮음, > ε 높음.
  - Y = 학습기간 CV² = (수요 > 0인 주의 수요량 std(ddof=0) / mean)². 기준 0.49, 이상이면 높음.
  - Q1 HighFOC_HighVar(높음·높음) · Q2 LowFOC_HighVar(낮음·높음) · Q3 LowFOC_LowVar(낮음·낮음) · Q4 HighFOC_LowVar(높음·낮음)
  - 수요 > 0인 주가 0개면 NoDemand, 1개면 low_data 표시.
  - 분리 변환: sep_x = (+1 if FOC 높음 else −1) × (m + |log1p(FOC) − log1p(ε)| / s_a), sep_y = (+1 if CV² 높음 else −1) × (m + |log1p(CV²) − log1p(0.49)| / s_b), m = 0.5, s_a·s_b = 학습 시리즈 중앙값. ε·s_a·s_b·m은 학습기간 값으로만 정해 `classify_meta.json`에 저장하고 시험기간에 그대로 적용한다.
- 가설 매핑 (임시): Q1→`sS`, Q2→`BaseStock`, Q3→`RS_Newsvendor`, Q4→`EOQ_ROP`. 최종 매핑은 학습기간 시뮬레이션으로 확정한다.
- 8단계 그룹 고정 모델 (`config.INV_GROUPS`, 4단계 후보·가설 매핑과 별개): Q2→`SQ`, Q1→`sS`, Q3→`BaseStock`, Q4→`PowerOfTwoEOQ`. 발주비용은 기본 부품별 FOC(`--order-cost foc`), 손잡이는 4단계 이분탐색 재사용, 시험기간 재튜닝 없음.
  계산 방식 `--method heuristic`(기본) | `stockpyl`(stockpyl 알고리즘 이식: (s,Q) 손실함수 근사, (s,S) power approximation, BaseStock newsvendor; 손잡이 cr = p/(p+h)). PowerOfTwoEOQ는 항상 heuristic.
- 중요도 → 목표 fill rate: A 0.99, B 0.95, C 0.90
- 보유비율 h = 연 0.20 (주당 c·h/52). 발주비용 S = 전 품목 공통 상수 `INV_S_ORDER` (2단계에서 보정). 민감도 ×0.5 / ×1 / ×2.
- 점검: 매주. 리드타임 L(주) = ceil(lead_time_days / 7) 기본, 옵션으로 학습기간 PO 실측 분포에서 샘플. L' = L + 1.
- 미충족 수요는 backorder. fill rate = 재고에서 즉시 충족한 수요 / 전체 수요.
- 총비용 = Σ주 (주말 보유재고 × c × h/52) + 발주 횟수 × S
- 난수 seed = 42. 모든 방식은 같은 수요·같은 리드타임 샘플·같은 S·h로 비교한다.

## 정책 정의 (공통 인터페이스)

μ, σ = 학습기간 주간 수요 평균·표준편차, D = 52μ, Q_eoq = max(1, round(√(2DS / (h·c)))).
각 정책은 서비스 손잡이 하나(k 또는 p)를 가진다. 손잡이는 4단계에서 학습기간 시뮬레이션으로 정한다.

| 이름 | 규칙 | 손잡이 |
| --- | --- | --- |
| `EOQ_ROP` (s,nQ) | s = μL' + k·σ·√L'. IP ≤ s이면 IP > s가 될 때까지 Q_eoq의 배수 주문 | k ∈ [0, 4] |
| `sS` | s 동일, S = s + Q_eoq. IP ≤ s이면 S − IP 주문 | k |
| `BaseStock` (R=1) | S = 학습기간 L'주 누적수요(rolling sum) 경험분포의 p 분위수. 매주 S − IP 주문 | p ∈ [0.5, 0.999] |
| `RS_Newsvendor` | R = max(1, round(Q_eoq / μ)). S = (R+L)주 누적수요 경험분포의 p 분위수. R주마다 S − IP 주문 | p |
| `CurrentRule` | 현행 '4주치 발주' 근사: (s, Q = max(1, round(4μ))), s는 EOQ_ROP와 같은 식 | k |

- IP(재고포지션) = 보유 + 주문 중 − backorder
- 아웃풋 산출:
  - 주문주기(주) = Q/μ (EOQ_ROP, CurrentRule), R (RS), 시뮬레이션 평균 발주 간격 (sS, BaseStock)
  - 주문량 = Q, 또는 시뮬레이션 평균 발주량
  - 재고량 = s, S, 안전재고 = s − μL' (또는 S − 평균 L'주 수요)

## 시뮬레이션 주간 순서

1. 도착: 이번 주 도착분을 보유재고에 더하고, backorder부터 채운다.
2. 수요: 남은 보유재고로 이번 주 수요를 채우고, 못 채운 양은 backorder.
3. 점검·발주: IP를 계산해 정책이 주문량을 정한다. 주문은 L주 뒤 주 시작에 도착.
4. 비용: 주말 보유재고 × c × h/52를 더한다.

초기 상태: 보유재고 = 정책의 최대 재고(s + Q 또는 S), 주문 중 0, backorder 0.

## 코드 규칙

- 새 패키지 `inventory/`: `demand.py` `params.py` `policies.py` `simulate.py` `select.py` `evaluate_inv.py`
  `sensitivity.py` `knn_type.py` `groups.py` `planner.py` `plots.py`, 모델은 `inventory/models/` (모델마다 파일 하나: META·compute·Policy). 최상위 `model/`은 KNN 저장소라 쓰지 않는다.
- 그룹 이름(label·code·display_name)은 `config.INV_GROUPS` 밖에 하드코딩하지 않는다. 코드에서는 키(Q1~Q4)로 구분하고 이름은 `inventory/groups.py` 함수로 가져온다.
- 상수는 `config.py`에 `INV_` 접두어로
- 결과는 `results/inventory/<단계>/`에 CSV와 PNG
- 테스트는 `tests/`에 pytest
- pandas, numpy, scipy, matplotlib만. 새 의존성은 requirements.txt에 추가하고 알린다. 병렬화는 표준 라이브러리 `concurrent.futures`.
- 외부 라이브러리 알고리즘(예: stockpyl)은 설치하지 않고 `inventory/models/stockpyl_port.py`처럼 출처를 밝혀 옮겨 구현하고, 원본 문서 예제로 검증한다.
- 한글 주석·출력 가능, 식별자는 영어
- 각 단계: 짧은 설계 → 구현 → 실행 → 핵심 숫자 보고 → 멈춤. 다음 단계는 사용자가 요청할 때만 한다.
- 숫자가 '알려진 사실'과 다르면 상수를 맞추지 말고 원인을 찾아 보고한다.
