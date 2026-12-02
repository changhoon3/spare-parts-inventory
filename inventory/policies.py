"""재고 정책 (CLAUDE.md '정책 정의'). 계산 엔진의 일부.

공통 인터페이스
- fit(params_row, train_series, knob) -> 정책 인스턴스 (s, S, Q, R 확정)
- decide(t, ip) -> 이번 주 주문량 (정수, 0이면 주문 없음)
- max_inventory() -> 초기 보유재고 (s + Q 또는 S)

공통 기호: μ, σ = 학습기간 주간 수요 평균·표준편차, D = 52μ, L' = L + 1,
Q_eoq = max(1, round(√(2·D·S_order / (h·c)))).
주문량은 정수로 맞춘다: 목표 S까지 채우는 주문은 ceil(S − IP), 초기 보유재고는 ceil(최대 재고).
"""

import math
from dataclasses import dataclass
from typing import Any, ClassVar, Mapping

import numpy as np

import config
# 3단계 모델(SafetyBaseStock, sS, BaseStock, EOQ)은 inventory/models/, 여기에는 4단계 비교용 정책(EOQ_ROP, RS_Newsvendor),
# 시험 비교 기준(LastYearCopy = 작년 그대로)과 이름 → 클래스 표(POLICIES)만 둔다.
from inventory.models import POLICY_CLASSES
from inventory.models.base import Policy, ReorderPointNQ, q_eoq, reorder_point, rolling_sum_quantile
from inventory.models.base_stock import BaseStock
from inventory.models.ss import sS


@dataclass
class EOQ_ROP(ReorderPointNQ):
    name: ClassVar[str] = "EOQ_ROP"

    @classmethod
    def fit(cls, params_row, train_series, knob, *, S_order=config.INV_S_ORDER, h=config.INV_HOLDING_RATE):
        mu, sigma, Lp = params_row["mu_week"], params_row["sigma_week"], int(params_row["L_prime"])
        return cls(knob=knob, mu=mu, L_prime=Lp, s=reorder_point(mu, sigma, Lp, knob),
                   Q=q_eoq(mu, params_row["unit_cost"], S_order, h))


@dataclass
class RS_Newsvendor(Policy):
    """R = max(1, round(Q_eoq/μ)), S = (R+L)주 누적수요 경험분포의 p 분위수. R주마다(t % R == 0) S − IP 주문."""
    name: ClassVar[str] = "RS_Newsvendor"
    knob_name: ClassVar[str] = "p"

    @classmethod
    def fit(cls, params_row, train_series, knob, *, S_order=config.INV_S_ORDER, h=config.INV_HOLDING_RATE):
        mu = params_row["mu_week"]
        Q = q_eoq(mu, params_row["unit_cost"], S_order, h)
        R = max(1, int(round(Q / mu)))
        L = int(params_row["L_weeks"])
        return cls(knob=knob, mu=mu, L_prime=L + 1, Q=Q, R=R,
                   S=rolling_sum_quantile(train_series, R + L, knob))

    def decide(self, t: int, ip: float) -> int:
        return max(0, math.ceil(self.S - ip)) if t % self.R == 0 else 0

    def max_inventory(self) -> float:
        return self.S


@dataclass
class LastYearCopy(Policy):
    """비교 기준 '작년 그대로': 학습기간 마지막 52주 수요를 같은 주차의 올해 수요 예측으로 복사해 쓴다.

    안전재고 없이, t주에는 다음 L'주(t+1 ~ t+1+L) 예측 합계까지 채우도록 주문한다 (S_t − IP).
    초기 보유재고 = 첫 도착 전까지 L'주 예측 합계. 손잡이 없음(knob 무시), 수요 여유 없이 쓴다.
    """
    name: ClassVar[str] = "LastYearCopy"
    forecast: tuple = ()

    @classmethod
    def fit(cls, params_row, train_series, knob, *, S_order=config.INV_S_ORDER, h=config.INV_HOLDING_RATE):
        f = tuple(int(x) for x in np.asarray(train_series)[-config.INV_WEEKS_PER_YEAR:])
        L = int(params_row["L_weeks"])
        pol = cls(knob=0.0, mu=params_row["mu_week"], L_prime=L + 1, forecast=f)
        pol.S = float(np.mean([pol._target(t) for t in range(-1, len(f) - 1)]))   # 화면용 평균 목표
        return pol

    def _target(self, t: int) -> int:
        n = len(self.forecast)
        return sum(self.forecast[(t + 1 + i) % n] for i in range(self.L_prime)) if n else 0

    def decide(self, t: int, ip: float) -> int:
        return max(0, math.ceil(self._target(t) - ip))

    def max_inventory(self) -> float:
        return self._target(-1)


POLICIES: dict[str, type[Policy]] = {**POLICY_CLASSES,
                                     **{p.name: p for p in (EOQ_ROP, RS_Newsvendor, LastYearCopy)}}


def fit_policy(name: str, params_row: Mapping[str, Any], train_series: np.ndarray, knob: float, **kw: float) -> Policy:
    """이름으로 정책을 찾아 fit한다."""
    if name not in POLICIES:
        raise ValueError(f"알 수 없는 정책: {name} (가능: {list(POLICIES)})")
    return POLICIES[name].fit(params_row, train_series, knob, **kw)


def policy_outputs(policy: Policy, result: Any) -> dict[str, float]:
    """아웃풋 3종 (CLAUDE.md '아웃풋 산출').

    - 주문주기(주): Q/μ (EOQ_ROP, EOQ), R (RS_Newsvendor), 시뮬레이션 평균 발주 간격 (sS, BaseStock, SafetyBaseStock)
    - 주문량: Q (EOQ_ROP), 그 외는 시뮬레이션 평균 발주량
    - 재고량: s, S, 안전재고 = s − μL' (s 기반) / S − μL' (BaseStock) / S − μ(R+L) (RS_Newsvendor, 보호기간 R+L)
    """
    mu = policy.mu
    if isinstance(policy, ReorderPointNQ):
        cycle, qty = policy.Q / mu, float(policy.Q)
        safety = policy.s - mu * policy.L_prime
    elif isinstance(policy, RS_Newsvendor):
        cycle, qty = float(policy.R), result.avg_order_qty
        safety = policy.S - mu * (policy.R + policy.L_prime - 1)
    elif isinstance(policy, sS):
        cycle, qty = result.avg_order_interval_weeks, result.avg_order_qty
        safety = policy.s - mu * policy.L_prime
    else:  # BaseStock
        cycle, qty = result.avg_order_interval_weeks, result.avg_order_qty
        safety = policy.S - mu * policy.L_prime
    return {"order_cycle_weeks": cycle, "order_qty": qty, "s": policy.s, "S": policy.S, "safety_stock": safety}
