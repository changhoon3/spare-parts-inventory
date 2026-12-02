"""프로젝트 전역 설정값 (수리부속 재고관리, 설계 기준은 CLAUDE.md). CLI 인자로 덮어쓸 수 있는 기본값을 모아둔다.

재고관리 상수는 INV_ 접두어를 쓴다. 그림 공통 설정(크기·점·DPI·색)만 접두어 없이 둔다.
"""

from pathlib import Path

# 경로
BASE_DIR: Path = Path(__file__).resolve().parent
RESULTS_DIR: Path = BASE_DIR / "results"

# 분류 함수(inventory/classifier.py)가 붙이는 라벨 컬럼
LABEL_COL: str = "label"

# 그림 공통 설정
FIGSIZE: tuple[float, float] = (12, 7)
POINT_SIZE: float = 36
POINT_ALPHA: float = 0.75
THRESHOLD_LINE_COLOR: str = "#555555"
DPI: int = 150
# 수요 타입 색상 (Okabe-Ito 색각이상 친화 팔레트). 없는 라벨은 FALLBACK_COLORS를 순서대로 쓴다.
LABEL_COLORS: dict[str, str] = {
    "HighFOC_HighVar": "#D55E00",   # Q1
    "LowFOC_HighVar": "#0072B2",    # Q2
    "LowFOC_LowVar": "#009E73",     # Q3
    "HighFOC_LowVar": "#E69F00",    # Q4
}
FALLBACK_COLORS: list[str] = ["#009E73", "#0072B2", "#E69F00", "#D55E00",
                              "#CC79A7", "#56B4E9", "#F0E442", "#000000"]

# ---------------- 재고관리 (inventory/, CLAUDE.md) ----------------
# 경로
# 데이터 폴더 (README '데이터 관리'): raw = 읽기 전용 원본 백업, master = 부품 속성, train/test = 학습·시험 파일
INV_DATA_DIR: Path = BASE_DIR / "data"
INV_RAW_DIR: Path = INV_DATA_DIR / "raw"
INV_MASTER_DIR: Path = INV_DATA_DIR / "master"
INV_MANIFEST_PATH: Path = INV_DATA_DIR / "manifest.json"
# split-data 입력(원본). 파이프라인 단계는 이 경로를 직접 읽지 않고 inventory/datasets.py를 거친다.
INV_HISTORY_PATH: Path = INV_RAW_DIR / "supply_chain_history.csv"
# 부품 속성 + 고정주문비용의 단일 출처 (parts_master 컬럼 + fixed_ordering_cost)
INV_PARTS_SOURCE: Path = BASE_DIR / "parts_master_ordering_cost.csv"     # 사용자가 둔 원본 (split-data가 복사)
INV_PARTS_PATH: Path = INV_MASTER_DIR / "parts_master_ordering_cost.csv"
INV_RESULTS_DIR: Path = RESULTS_DIR / "inventory"
# 단계별 결과 폴더 이름 (results/inventory/ 아래). 실행 순서: 1 분류 → 2 파라미터 → 3 최종 계획, 4 = 지금 운영 방식 비교용
INV_STAGE_DIRS: dict[str, str] = {"classify": "1_classify", "params": "2_params", "plan": "3_plan",
                                  "baseline": "4_baseline", "sensitivity": "5_sensitivity"}
INV_ARCHIVE_DIR: Path = RESULTS_DIR / "archive"
INV_ARCHIVE_KEEP: int = 3
# 웹 화면 (web_app.py): 정적 파일 폴더, 검증 실행 결과 폴더, 화면에 보여줄 최근 기록 수
INV_WEB_DIR: Path = BASE_DIR / "web"
INV_WEB_RUNS_DIR: Path = RESULTS_DIR / "web_runs"
INV_WEB_RECENT_RUNS: int = 5
INV_WEB_TEMPLATE_NAME: str = "upload_template.csv"   # /api/template 내려받기 파일명
# 파일 추가 규칙
INV_ADD_MAX_MB: float = 20.0
INV_ADD_ENCODINGS: tuple[str, ...] = ("utf-8", "utf-8-sig", "cp949")
INV_TEST_MIN_WEEKS: int = 4      # 미만이면 거부
INV_TEST_WARN_WEEKS: int = 12    # 이 값 이하면 경고
INV_BASE_TEST_ID: str = "base_history_test"

# 분석 단위와 기간
INV_SERIES_KEYS: list[str] = ["part_id", "site_id"]
INV_DATE_COL: str = "date"
INV_DEMAND_COL: str = "consumption_qty"
INV_SPLIT_DATE: str = "2024-01-01"  # 학습 = date < 이 날짜, 시험 = 이후
INV_STD_DDOF: int = 0  # 주간 수요 std_week의 ddof (CV²와 같은 모집단 표준편차)

# 부품 표에서 결과에 붙일 속성 (CLAUDE.md 데이터 표)
INV_PART_ATTRS: list[str] = ["unit_cost", "lead_time_days", "criticality_class", "part_family",
                             "is_repairable", "supplier_risk_class", "shelf_life_days"]

# ---- 1단계: 수요 분류 (고정주문비용 × CV²) ----
# X = 부품 fixed_ordering_cost(FOC). ε = INV_FOC_ZERO_RATIO × median(FOC > 0인 부품의 FOC).
#     FOC ≤ ε -> 낮음 ('0 또는 사실상 0'), FOC > ε -> 높음.
# Y = 학습기간 CV² = (수요 > 0인 주의 수요량 std(ddof=0) / mean)². INV_CV2_THRESHOLD 이상이면 높음.
INV_FOC_COL: str = "fixed_ordering_cost"
INV_FOC_ZERO_RATIO: float = 0.05
INV_CV2_THRESHOLD: float = 0.49
INV_SEP_MARGIN: float = 0.5  # 분리 변환 공간에서 축 주변 빈 띠의 반폭 m
INV_DEMAND_TYPE_COL: str = "demand_type"
# (FOC가 높은가, CV²가 높은가) -> 타입. 순서 = 수학 사분면 Q1, Q2, Q3, Q4
INV_DEMAND_TYPES: dict[tuple[bool, bool], str] = {
    (True, True): "HighFOC_HighVar",
    (False, True): "LowFOC_HighVar",
    (False, False): "LowFOC_LowVar",
    (True, False): "HighFOC_LowVar",
}
INV_FOC_QUADRANTS: dict[tuple[bool, bool], str] = {
    (True, True): "Q1", (False, True): "Q2", (False, False): "Q3", (True, False): "Q4",
}
INV_NO_DEMAND: str = "NoDemand"  # 기간 내 수요 > 0인 주가 0개 (CV² 정의 불가)
INV_LOW_DATA_MAX: int = 1        # 수요 > 0인 주가 이 값 이하면 low_data=True (CV²를 믿기 어려움)

# ---- 2단계: 파라미터 ----
INV_PO_PATH: Path = INV_RAW_DIR / "purchase_orders.csv"
INV_SIGMA_DDOF: int = 1  # 정책용 sigma_week, sigma_L의 ddof (표본 표준편차)

# ---- 비용 파라미터 (README '비용 파라미터 설정 근거', 출처 번호 [S#]) ----
# 총비용 = 보관비 + 주문비 + 품절비. 계산 함수는 inventory/cost_model.py
INV_HOLDING_COMPONENTS: dict[str, float] = {
    "capital": 0.045,        # 자본비용: 예비타당성조사 사회적 할인율 4.5% [S2]
    "storage": 0.01,         # 저장비: 미 국방부 관행 1% [S1]
    "obsolescence": 0.10,    # 진부화: GAO 공군 범위 4~10%의 상단 [S1][S3]
}
INV_HOLDING_RATE: float = 0.15   # 연 보관비율 h: 구성 합계 15.5%를 15%로 반올림한 설계값 [S1][S2][S3]
INV_WEEKS_PER_YEAR: int = 52     # 주 단위 데이터 (주당 보관비 = h × 단가 / 52)
# 중요도별 목표 서비스수준(충족률) α — 설계값 [S5][S8][S9]. 안전재고 계수 튜닝 목표이자
# 품절비 배수 α/(1−α)의 입력 (A 9배, B 5.67배, C 4배). 사용자 결정으로 A 0.99 · B 0.95 · C 0.90에서 한 단계씩 낮춤.
INV_TARGET_FILL: dict[str, float] = {"A": 0.90, "B": 0.85, "C": 0.80}
INV_DEFAULT_SERVICE_LEVEL: float = 0.80   # 중요도 정보가 없거나 비었을 때 (가장 낮은 C와 같게)
INV_UNMET_DEMAND: str = "backorder"       # 미충족 수요 = 다음 주로 이월. 품절비는 미충족이 남아 있는 주마다 부과
# 민감도 분석 (python main.py sensitivity): 연 보관비율 × 목표 서비스수준(전 등급 공통)
INV_SENS_HOLDING_RATES: tuple[float, ...] = (0.10, 0.15, 0.20, 0.25)
INV_SENS_SERVICE_LEVELS: tuple[float, ...] = (0.80, 0.85, 0.90, 0.95, 0.99)
# 실측 리드타임 샘플에 '입고까지 학습기간 안에 끝난 PO'만 쓸지 (True = 시험기간 정보 누수 없음)
INV_LT_RECEIPT_IN_TRAIN: bool = True

# 발주비용 S (unit_cost와 같은 화폐 단위) — 현재 발주 업무량 유지 기준으로 보정
#   EOQ에서 시리즈 i의 연간 발주 횟수 N_i = D_i / Q_i = √(D_i · h · c_i / (2S))
#   전체 발주 횟수를 현행과 같게: Σ N_i = N_cur  →  √S = Σ √(D_i · c_i) · √(h/2) / N_cur
#   →  S = (h/2) · (Σ √(D_i · c_i) / N_cur)²
#   D_i = 52 × 학습기간 주평균 수요 (1,800 시리즈), c_i = unit_cost,
#   N_cur = 학습기간 연평균 PO 건수 = order_date < 2024-01-01인 19,864건 / 2년 = 9,932건/년
#   h = 0.15일 때 S = 358.67 (h = 0.20이던 때 478.23). build-params가 다시 계산해 이 값과 비교한다.
#   기본 설정(--order-cost foc)에서는 부품별 fixed_ordering_cost를 쓰고, 이 값은 calibrated 모드에서만 쓴다.
INV_S_ORDER: float = 358.67

# ---- 정책·시뮬레이션 (계산 엔진) ----
INV_SEED: int = 42
INV_K_RANGE: tuple[float, float] = (0.0, 4.0)     # EOQ_ROP / sS 손잡이 k
INV_P_RANGE: tuple[float, float] = (0.5, 0.999)   # BaseStock / RS_Newsvendor 손잡이 p
# 가설 매핑 (임시. 최종 매핑은 4단계 데이터 결과를 따름)
INV_HYPOTHESIS_POLICY: dict[str, str] = {"HighFOC_HighVar": "sS", "LowFOC_HighVar": "BaseStock",
                                         "LowFOC_LowVar": "RS_Newsvendor", "HighFOC_LowVar": "EOQ_ROP"}

# ---- 4단계 (비교용): 후보 정책 손잡이 튜닝 ----
INV_CANDIDATE_POLICIES: tuple[str, ...] = ("EOQ_ROP", "sS", "BaseStock", "RS_Newsvendor")  # 승자 후보
INV_ALL_POLICIES: tuple[str, ...] = INV_CANDIDATE_POLICIES                                # 튜닝 대상
# 이분탐색 종료 폭 (손잡이 단위)
INV_KNOB_TOL: dict[str, float] = {"k": 0.005, "p": 0.0005}
INV_KNOB_RANGES: dict[str, tuple[float, float]] = {"k": INV_K_RANGE, "p": INV_P_RANGE}
INV_LT_MODE: str = "fixed"  # "fixed" = ceil(lead_time_days/7), "sampled" = 학습기간 PO 실측 샘플
INV_POLICY_COLORS: dict[str, str] = {"EOQ_ROP": "#009E73", "sS": "#0072B2", "BaseStock": "#E69F00",
                                     "RS_Newsvendor": "#D55E00"}

# ---- 3단계: 그룹별 모델로 최종 재고 계획 (plan-inventory) ----
# ★ 그룹 이름 수정 지점 — README '그룹 이름 바꾸는 법' 참고. 키(Q1~Q4)와 model은 바꾸지 말 것.
# color: 그림·웹 화면 색 (#RRGGBB, 색약 대응 Okabe-Ito 팔레트), description: 웹 화면 그룹 카드 설명.
INV_GROUPS: dict[str, dict[str, str]] = {
    "Q2": {"label": "가", "code": "ga", "display_name": "", "model": "SafetyBaseStock", "color": "#E69F00",
           "description": "수요가 들쭉날쭉하지만, 한 번 주문할 때 드는 고정비용은 거의 없는 부품"},
    "Q1": {"label": "나", "code": "na", "display_name": "", "model": "sS", "color": "#CC79A7",
           "description": "수요가 들쭉날쭉하고, 한 번 주문할 때 드는 고정비용도 큰 부품"},
    "Q3": {"label": "다", "code": "da", "display_name": "", "model": "BaseStock", "color": "#009E73",
           "description": "수요가 꾸준하고, 주문 고정비용도 거의 없는 부품"},
    "Q4": {"label": "라", "code": "ra", "display_name": "", "model": "EOQ", "color": "#56B4E9",
           "description": "수요는 꾸준하지만, 한 번 주문할 때 드는 고정비용이 큰 부품"},
}

# 가 그룹 SafetyBaseStock (inventory/models/safety_base_stock.py): 손잡이 = 임계비율 CR, 튜닝 없음
INV_SSBS_PENALTY_UNIT: str = "per_unit_period"   # 품절비 단위: 1개·1주(cost_model과 같음) | "per_unit"(결품 1개당 1회)
INV_SSBS_USE_LT_VARIABILITY: bool = False        # True면 σ√T 대신 √(T·σ² + μ²·σ_L²) (σ_L = 학습기간 PO 실측)
INV_SSBS_MIN_WEEKS: int = 8                      # 학습기간 수요 > 0인 주가 이보다 적으면 안전재고 0 (low_data)
INV_Q_MIN: int = 1                 # EOQ의 Q 하한 (FOC = 0이면 EOQ = 0 → 이 값)
# 수요 여유(demand margin): 손잡이는 학습 실제 수요로 튜닝하고, 최종 정책은 학습 수요 × (1 + 여유)로 fit한다.
# 기본 10% (사용자 결정). 0이면 여유 없는 계획. plan-inventory --demand-margin으로 바꾼다 (μ, σ, D, σ_LTD, 학습 주간 수요에 곱함).
INV_DEMAND_MARGIN: float = 0.10
# 그룹별 모델 vs 전 부품 단일 모델 비교 (plan-inventory --compare-single): 수요 여유별 비용–가용률 곡선
INV_COMPARE_MARGINS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20)
# 단일 모델 비교: 대표 = 교과서 표준 모델 EOQ ("표준 모델로 통일"), 나머지 3개도 함께 보고한다
INV_STANDARD_MODEL: str = "EOQ"
INV_COMPARE_SINGLE_MODELS: tuple[str, ...] = ("EOQ", "sS", "SafetyBaseStock", "BaseStock")
INV_COMPARE_COLORS: dict[str, str] = {"group": "#2a78d6", "sS": "#eb6834", "SafetyBaseStock": "#1baf7a",
                                     "EOQ": "#7b3fb5", "BaseStock": "#8c8c8c"}
INV_MARGIN_SCALED_COLS: tuple[str, ...] = ("mu_week", "sigma_week", "D_annual", "sigma_LTD")
INV_ORDER_COST_MODE: str = "foc"   # "foc" = 부품별 fixed_ordering_cost, "calibrated" = INV_S_ORDER
INV_FONT_CANDIDATES: tuple[str, ...] = ("Malgun Gothic", "AppleGothic", "NanumGothic")
