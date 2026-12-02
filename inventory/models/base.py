"""재고 모델 공통 부분: 시뮬레이터용 Policy 기반 클래스, (s, nQ) 주문 규칙, 공통 식, JSON 변환 헬퍼.

모델 파일 하나 = META(화면 카드용 설명) + compute(p, knob)(닫힌 식, 순수 함수) + Policy 클래스(시뮬레이터용).
Policy 인터페이스: fit(params_row, train_series, knob) -> 인스턴스, decide(t, ip) -> 주문량, max_inventory().
공통 기호(주 단위): μ, σ = 학습기간 주간 수요 평균·표준편차, D = 52μ, L' = L + 1,
H = h·c (연 보유비용), H_w = H/52 (주 보유비용), S_o = 발주 1건 비용.
"""

import math
from dataclasses import dataclass, field
from typing import Any, ClassVar, Mapping, Optional

import numpy as np

import config


# ---------------- 공통 식 ----------------
def eoq_raw(mu: float, unit_cost: float, order_cost: float, h: float = config.INV_HOLDING_RATE) -> float:
    """반올림 전 EOQ = √(2·D·S_o / H), D = 52μ, H = h·c."""
    D = config.INV_WEEKS_PER_YEAR * mu
    return math.sqrt(2 * D * order_cost / (h * unit_cost)) if unit_cost > 0 else 0.0


def q_eoq(mu: float, unit_cost: float, S_order: float = config.INV_S_ORDER,
          h: float = config.INV_HOLDING_RATE) -> int:
    """기존 정책용 Q_eoq = max(1, round(√(2·D·S / (h·c)))), D = 52μ."""
    D = config.INV_WEEKS_PER_YEAR * mu
    return max(1, int(round(math.sqrt(2 * D * S_order / (h * unit_cost)))))


def reorder_point(mu: float, sigma: float, L_prime: int, k: float) -> float:
    """s = μL' + k·σ·√L' (기존 EOQ_ROP / sS)."""
    return mu * L_prime + k * sigma * math.sqrt(L_prime)


def sigma_ltd(sigma: float, mu: float, L_prime: float, sigma_L: float) -> float:
    """리드타임(+점검) 동안 수요의 표준편차 √(L'·σ² + μ²·σ_L²)."""
    return math.sqrt(L_prime * sigma ** 2 + mu ** 2 * sigma_L ** 2)


def rolling_sum_quantile(series: np.ndarray, window: int, p: float) -> float:
    """학습기간 주간 수요의 window주 누적합(rolling sum) 경험분포에서 p 분위수.

    경험분포의 분위수 정의(F(x) ≥ p인 최소 x, numpy 'inverted_cdf')를 쓰므로 정수 수요면 결과도 정수다.
    window가 시계열보다 길면 전체 합 하나를 쓴다.
    """
    x = np.asarray(series, float)
    window = max(1, min(int(window), len(x)))
    sums = np.convolve(x, np.ones(window), mode="valid")
    return float(np.quantile(sums, p, method="inverted_cdf"))


def mean_undershoot(mu: float, sigma: float) -> float:
    """(s, S)에서 점검 시 s 아래로 내려간 양의 평균 근사 E[U] ≈ (σ² + μ²) / (2μ)."""
    return (sigma ** 2 + mu ** 2) / (2 * mu) if mu > 0 else 0.0


# ---------------- JSON 헬퍼 ----------------
def json_safe(value: Any) -> Any:
    """json.dumps가 되는 값으로 변환: numpy 스칼라 → 파이썬, NaN/inf → None, dict/list는 재귀."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def param_dict(row: Mapping[str, Any], order_cost: float, h: float) -> dict[str, float]:
    """params 행에서 모델 compute()가 쓰는 입력 dict를 만든다."""
    return {"mu": float(row["mu_week"]), "sigma": float(row["sigma_week"]),
            "sigma_L": float(row.get("sigma_L", 0.0) or 0.0), "L": int(row["L_weeks"]),
            "L_prime": int(row["L_prime"]), "unit_cost": float(row["unit_cost"]),
            "h": float(h), "order_cost": float(order_cost)}


# ---------------- 시뮬레이터용 정책 기반 클래스 ----------------
@dataclass
class Policy:
    """정책 공통 필드. s/S/Q/R 중 해당 정책이 쓰는 값만 채운다."""
    name: ClassVar[str] = ""
    knob_name: ClassVar[str] = ""
    knob: float = 0.0
    mu: float = 0.0
    L_prime: int = 1
    s: Optional[float] = None
    S: Optional[float] = None
    Q: Optional[int] = None
    R: int = 1
    extra: dict[str, float] = field(default_factory=dict)

    @classmethod
    def fit(cls, params_row: Mapping[str, Any], train_series: np.ndarray, knob: float, *,
            S_order: float = config.INV_S_ORDER, h: float = config.INV_HOLDING_RATE) -> "Policy":
        raise NotImplementedError

    @classmethod
    def fixed_knob(cls, row: Mapping[str, Any], target: float, h: float) -> Optional[float]:
        """손잡이를 튜닝 없이 정하는 모델이면 그 값, 아니면 None (planner가 이분탐색)."""
        return None

    def decide(self, t: int, ip: float) -> int:
        raise NotImplementedError

    def max_inventory(self) -> float:
        raise NotImplementedError

    def as_dict(self) -> dict[str, Any]:
        return {"policy": self.name, self.knob_name: self.knob, "s": self.s, "S": self.S,
                "Q": self.Q, "R": self.R}


@dataclass
class ReorderPointNQ(Policy):
    """(s, nQ): IP ≤ s이면 IP > s가 될 때까지 Q의 배수를 주문. EOQ_ROP, EOQ가 공유."""
    knob_name: ClassVar[str] = "k"

    def decide(self, t: int, ip: float) -> int:
        if ip > self.s:
            return 0
        n = math.floor((self.s - ip) / self.Q) + 1   # IP + n·Q > s 를 만족하는 최소 n
        return n * self.Q

    def max_inventory(self) -> float:
        return self.s + self.Q


# ---------------- META 검사용 ----------------
META_FIELDS = ("id", "name_ko", "plain_ko", "name_en", "summary", "formula_latex", "inputs", "knob", "review_type")
