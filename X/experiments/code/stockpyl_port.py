"""stockpyl (Larry Snyder, MIT License, https://github.com/LarrySnyder/stockpyl) 알고리즘을 옮겨 구현한 모듈.

새 의존성 없이 scipy만 쓴다. 함수 이름·인자 순서는 stockpyl과 같게 두어 문서 예제로 검증할 수 있게 했다.
- loss_functions: standard_normal_loss, standard_normal_second_loss, normal_loss, normal_second_loss
- newsvendor: newsvendor_normal, newsvendor_normal_cost
- eoq: economic_order_quantity
- rq: r_q_optimal_r_for_q, r_q_loss_function_approximation (Hadley–Whitin 손실함수 근사)
- ss: s_s_power_approximation (Ehrhardt–Mosier 1984 power approximation)

이 프로젝트용으로 바꾼 점 (_ltd 버전):
- 리드타임 수요의 평균·표준편차를 직접 받는다. 리드타임 변동을 넣은 σ_LTD = √(L'σ² + μ²σ_L²)를 쓰기 위해서다.
- r_q 근사의 r 방정식은 fsolve 대신 brentq로 푼다 (같은 해, 단조함수라 더 안정적).
- s_s_power_approximation_ltd: Q는 기간(주) 수요, s는 리드타임(L'주) 수요로 계산한다 (Ehrhardt–Mosier 원 논문 방식;
  stockpyl은 리드타임 0을 가정해 한 기간 수요를 그대로 쓴다).
"""

import math

from scipy.optimize import brentq
from scipy.stats import norm

_MAX_ITER = 200


# ---------------- loss functions ----------------
def standard_normal_loss(z: float) -> tuple[float, float]:
    """표준정규 1차 손실함수 L(z) = φ(z) − z(1 − Φ(z)), L̄(z) = z + L(z)."""
    L = norm.pdf(z) - z * (1 - norm.cdf(z))
    return float(L), float(z + L)


def standard_normal_second_loss(z: float) -> tuple[float, float]:
    """표준정규 2차 손실함수 L2(z) = ½[(z² + 1)(1 − Φ(z)) − zφ(z)], L̄2(z) = ½(z² + 1) − L2(z)."""
    L2 = 0.5 * ((z ** 2 + 1) * (1 - norm.cdf(z)) - z * norm.pdf(z))
    return float(L2), float(0.5 * (z ** 2 + 1) - L2)


def normal_loss(x: float, mean: float, sd: float) -> tuple[float, float]:
    """n(x) = σ·L(z), n̄(x) = σ·L̄(z), z = (x − μ)/σ."""
    L, Lb = standard_normal_loss((x - mean) / sd)
    return sd * L, sd * Lb


def normal_second_loss(x: float, mean: float, sd: float) -> tuple[float, float]:
    """n2(x) = σ²·L2(z), n̄2(x) = σ²·L̄2(z)."""
    L2, L2b = standard_normal_second_loss((x - mean) / sd)
    return sd ** 2 * L2, sd ** 2 * L2b


# ---------------- newsvendor / EOQ ----------------
def newsvendor_normal(holding_cost: float, stockout_cost: float, demand_mean: float, demand_sd: float,
                      lead_time: float = 0) -> tuple[float, float]:
    """기준재고 S = Φ⁻¹(α; μ(L+1), σ√(L+1)), α = p/(p + h), 비용 = (h + p)·φ(Φ⁻¹(α))·σ√(L+1)."""
    ltd_mean = demand_mean * (lead_time + 1)
    ltd_sd = demand_sd * math.sqrt(lead_time + 1)
    alpha = stockout_cost / (stockout_cost + holding_cost)
    S = float(norm.ppf(alpha, ltd_mean, ltd_sd))
    cost = (holding_cost + stockout_cost) * float(norm.pdf(norm.ppf(alpha))) * ltd_sd
    return S, cost


def newsvendor_normal_cost(base_stock_level: float, holding_cost: float, stockout_cost: float,
                           demand_mean: float, demand_sd: float, lead_time: float = 0) -> float:
    """g(S) = h·n̄(S) + p·n(S) (리드타임 수요 정규)."""
    ltd_mean = demand_mean * (lead_time + 1)
    ltd_sd = demand_sd * math.sqrt(lead_time + 1)
    n, n_bar = normal_loss(base_stock_level, ltd_mean, ltd_sd)
    return holding_cost * n_bar + stockout_cost * n


def economic_order_quantity(fixed_cost: float, holding_cost: float, demand_rate: float) -> tuple[float, float]:
    """Q* = √(2Kλ/h), 비용 = √(2Khλ)."""
    Q = math.sqrt(2 * fixed_cost * demand_rate / holding_cost)
    return Q, math.sqrt(2 * fixed_cost * holding_cost * demand_rate)


# ---------------- (r, Q) ----------------
def r_q_optimal_r_for_q_ltd(order_quantity: float, holding_cost: float, stockout_cost: float,
                            ltd_mean: float, ltd_sd: float, tol: float = 1e-6) -> float:
    """주어진 Q에서 g(r) = g(r + Q)를 만족하는 최적 r (이분탐색). 리드타임 수요 평균·표준편차를 직접 받는다."""
    g = (lambda y: newsvendor_normal_cost(y, holding_cost, stockout_cost, ltd_mean, ltd_sd))
    S, _ = newsvendor_normal(holding_cost, stockout_cost, ltd_mean, ltd_sd)
    r_lo, r_hi = S - 5 * order_quantity, S
    r = (r_lo + r_hi) / 2
    for _ in range(_MAX_ITER):
        gr, grq = g(r), g(r + order_quantity)
        if abs(gr - grq) <= tol:
            break
        if gr < grq:
            r_hi = r
        else:
            r_lo = r
        r = (r_lo + r_hi) / 2
    return r


def r_q_optimal_r_for_q(order_quantity: float, holding_cost: float, stockout_cost: float,
                        demand_mean: float, demand_sd: float, lead_time: float, tol: float = 1e-6) -> float:
    """stockpyl.rq.r_q_optimal_r_for_q와 같은 인자 (λ, τ, L → 리드타임 수요 λL, τ√L)."""
    return r_q_optimal_r_for_q_ltd(order_quantity, holding_cost, stockout_cost,
                                   demand_mean * lead_time, demand_sd * math.sqrt(lead_time), tol)


def _solve_first_loss(target: float, mean: float, sd: float) -> float:
    """n(r) = target를 r에 대해 푼다 (n은 r에 대해 감소)."""
    f = (lambda z: standard_normal_loss(z)[0] - target / sd)
    lo, hi = -10.0, 10.0
    while f(lo) < 0:
        lo *= 2
    while f(hi) > 0:
        hi *= 2
    return mean + sd * brentq(f, lo, hi, xtol=1e-12)


def r_q_loss_function_approximation_ltd(holding_cost: float, stockout_cost: float, fixed_cost: float,
                                        demand_rate: float, ltd_mean: float, ltd_sd: float,
                                        tol: float = 1e-6) -> tuple[float, float]:
    """손실함수 근사 (Hadley & Whitin 1963). 반복: n(r) = hQ/(h + p), Q = √(2(Kλ + (h + p)·n2(r))/h)."""
    Q, _ = economic_order_quantity(fixed_cost, holding_cost, demand_rate)
    r, Q_prev, r_prev = 0.0, float("inf"), float("inf")
    for _ in range(_MAX_ITER):
        if abs(Q - Q_prev) <= tol and abs(r - r_prev) <= tol:
            break
        Q_prev, r_prev = Q, r
        r = _solve_first_loss(holding_cost * Q / (holding_cost + stockout_cost), ltd_mean, ltd_sd)
        loss2, _ = normal_second_loss(r, ltd_mean, ltd_sd)
        Q = math.sqrt(2 * (fixed_cost * demand_rate + (holding_cost + stockout_cost) * loss2) / holding_cost)
    return r, Q


def r_q_loss_function_approximation(holding_cost: float, stockout_cost: float, fixed_cost: float,
                                    demand_mean: float, demand_sd: float, lead_time: float,
                                    tol: float = 1e-6) -> tuple[float, float]:
    """stockpyl.rq.r_q_loss_function_approximation과 같은 인자."""
    return r_q_loss_function_approximation_ltd(holding_cost, stockout_cost, fixed_cost, demand_mean,
                                               demand_mean * lead_time, demand_sd * math.sqrt(lead_time), tol)


# ---------------- (s, S) ----------------
def power_approximation_q(holding_cost: float, fixed_cost: float, demand_mean: float, demand_sd: float) -> float:
    """Ehrhardt–Mosier Q_p = 1.30·μ^0.494·(K/h)^0.506·(1 + (σ/μ)²)^0.116 (기간 수요)."""
    return 1.30 * demand_mean ** 0.494 * (fixed_cost / holding_cost) ** 0.506 \
        * (1 + (demand_sd / demand_mean) ** 2) ** 0.116


def s_s_power_approximation_ltd(holding_cost: float, stockout_cost: float, fixed_cost: float,
                                demand_mean: float, demand_sd: float,
                                ltd_mean: float, ltd_sd: float) -> tuple[float, float]:
    """power approximation. Q_p는 기간 수요, z·s는 리드타임 수요로 계산한다.

    z = √(Q_p/σ_L · h/p),  s = 0.973·μ_L + σ_L·(0.183/z + 1.063 − 2.192·z),  S = s + Q_p.
    """
    Q = power_approximation_q(holding_cost, fixed_cost, demand_mean, demand_sd)
    z = math.sqrt((Q / ltd_sd) * (holding_cost / stockout_cost))
    s = 0.973 * ltd_mean + ltd_sd * ((0.183 / z) + 1.063 - 2.192 * z)
    return s, s + Q


def s_s_power_approximation(holding_cost: float, stockout_cost: float, fixed_cost: float,
                            demand_mean: float, demand_sd: float) -> tuple[float, float]:
    """stockpyl.ss.s_s_power_approximation과 같은 인자 (리드타임 0: 리드타임 수요 = 한 기간 수요)."""
    return s_s_power_approximation_ltd(holding_cost, stockout_cost, fixed_cost, demand_mean, demand_sd,
                                       demand_mean, demand_sd)


# ---------------- 손잡이 변환 ----------------
def stockout_cost_from_ratio(holding_cost: float, critical_ratio: float) -> float:
    """임계비율 cr = p/(p + h) → 결품비용 p = h·cr/(1 − cr)."""
    return holding_cost * critical_ratio / (1 - critical_ratio)
