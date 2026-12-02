"""주간 재고 시뮬레이터 (CLAUDE.md '시뮬레이션 주간 순서'). 계산 엔진.

t주 순서
1. 도착: arrivals[t]를 보유재고에 더하고 backorder부터 채운다.
2. 수요: 남은 보유재고로 즉시 충족, 못 채운 양은 backorder.
3. 점검·발주: IP = 보유 + 주문 중 − backorder, 정책이 주문량 q를 정한다.
   주문은 t주 수요 처리 뒤(= t+1주 시작 시점)에 나가므로 L주 뒤인 t+1+L주 시작에 도착한다.
   그래서 L = 0이면 다음 주 시작에 도착하고, 보호기간이 L' = L + 1이 된다.
4. 비용: 주말 보유재고 × c·h/52 (+ 주문한 주의 발주비).
   criticality 또는 alpha를 주면(시험 검증) 매주 cost_model.weekly_cost로 보관비·주문비·품절비를 따로 더한다.
   품절비 = 주말 미충족(backorder) 수량 × b, b = α/(1−α) × 주당 보관비. 미충족이 남아 있는 주마다 부과(이월 방식).
초기 상태: 보유재고 = ceil(정책의 최대 재고), 주문 중 0, backorder 0.
"""

import math
from dataclasses import asdict, dataclass
from typing import Callable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

import config
from inventory.cost_model import weekly_cost
from inventory.params import inflate_for_fit
from inventory.policies import Policy, fit_policy, policy_outputs

LeadTimeSampler = Callable[[int], int]
KEYS = config.INV_SERIES_KEYS
TYPE = config.INV_DEMAND_TYPE_COL


def make_lead_time_sampler(L: int, n_weeks: int, samples: Optional[Sequence[int]] = None,
                           seed: int = config.INV_SEED) -> LeadTimeSampler:
    """t주에 낸 주문의 리드타임(주)을 돌려주는 함수.

    samples가 없으면 고정 L. 있으면 seed로 주별 리드타임을 미리 뽑아 두므로,
    같은 seed면 어떤 정책이든 t주 주문은 같은 리드타임을 받는다 (공정 비교).
    """
    if samples is None or len(samples) == 0:
        return lambda t: L
    draws = np.random.default_rng(seed).choice(np.asarray(samples, int), size=n_weeks).tolist()
    return lambda t: draws[t]


def series_seed(index: int, base: int = config.INV_SEED) -> int:
    """시리즈별 재현 가능한 seed (base와 시리즈 순번으로 결정)."""
    return int(np.random.SeedSequence([base, index]).generate_state(1)[0])


@dataclass
class SimResult:
    total_cost: float
    holding_cost: float
    ordering_cost: float
    n_orders: int
    fill_rate: float
    stockout_weeks: int          # 수요를 즉시 다 채우지 못한 주 수
    avg_onhand_value: float      # 주말 보유재고 × c 의 주 평균
    avg_order_qty: float         # 주문 1건 평균 수량 (주문 없으면 NaN)
    avg_order_interval_weeks: float  # 주 수 / 주문 수 (주문 없으면 inf)
    end_backorder: int
    shortage_cost: float = 0.0       # 품절비 (criticality/alpha를 줬을 때만, 아니면 0)
    backorder_unit_weeks: int = 0    # 주말 미충족 수량의 합 (개·주)
    cycle_service_level: float = 1.0  # 주기 서비스수준 = 품절이 없었던 주 비율


def simulate(policy: Policy, demand_series: Sequence[int], lead_time_sampler: LeadTimeSampler,
             c: float, h: float = config.INV_HOLDING_RATE, S_order: float = config.INV_S_ORDER,
             trace: Optional[list] = None, criticality: Optional[str] = None,
             alpha: Optional[float] = None) -> SimResult:
    """한 시리즈를 한 정책으로 시뮬레이션한다. trace(list)를 주면 주별 기록 dict를 덧붙인다 (웹 그래프용).

    criticality(A/B/C) 또는 alpha(목표 서비스수준)를 주면 품절비까지 계산한다 (시험 검증용).
    주지 않으면 품절비 0 — 손잡이 튜닝·4단계 비교는 지금처럼 보관비 + 주문비만 본다.
    """
    with_shortage = criticality is not None or alpha is not None
    hold_cost = ord_cost = short_cost = 0.0
    bo_sum = 0
    demand = [int(d) for d in demand_series]
    n = len(demand)
    hold_rate = c * h / config.INV_WEEKS_PER_YEAR
    arrivals: dict[int, int] = {}

    on_hand = math.ceil(policy.max_inventory())
    on_order = backorder = 0
    filled = total_demand = n_orders = ordered_qty = stockout_weeks = 0
    onhand_sum = 0

    for t in range(n):
        # 1. 도착 → backorder 먼저
        arr = arrivals.pop(t, 0)
        if arr:
            on_hand += arr
            on_order -= arr
            served = min(on_hand, backorder)
            on_hand -= served
            backorder -= served
        # 2. 수요
        d = demand[t]
        now = min(on_hand, d)
        on_hand -= now
        backorder += d - now
        filled += now
        total_demand += d
        if now < d:
            stockout_weeks += 1
        # 3. 점검·발주
        q = policy.decide(t, on_hand + on_order - backorder)
        if q > 0:
            due = t + 1 + lead_time_sampler(t)
            arrivals[due] = arrivals.get(due, 0) + q
            on_order += q
            n_orders += 1
            ordered_qty += q
        # 4. 주말 보유재고·비용
        onhand_sum += on_hand
        bo_sum += backorder
        if with_shortage:
            wh, wo, ws = weekly_cost(c, criticality, on_hand - backorder, int(q > 0), S_order, holding_rate=h, alpha=alpha)
            hold_cost += wh
            ord_cost += wo
            short_cost += ws
        if trace is not None:
            trace.append({"week": t, "demand": d, "arrival": arr, "filled": now, "order_qty": q,
                          "on_hand": on_hand, "backorder": backorder, "on_order": on_order})

    holding = hold_cost if with_shortage else onhand_sum * hold_rate
    ordering = ord_cost if with_shortage else n_orders * S_order
    return SimResult(
        total_cost=holding + ordering + short_cost,
        holding_cost=holding,
        ordering_cost=ordering,
        n_orders=n_orders,
        fill_rate=filled / total_demand if total_demand else 1.0,
        stockout_weeks=stockout_weeks,
        avg_onhand_value=onhand_sum * c / n if n else 0.0,
        avg_order_qty=ordered_qty / n_orders if n_orders else float("nan"),
        avg_order_interval_weeks=n / n_orders if n_orders else float("inf"),
        end_backorder=backorder,
        shortage_cost=short_cost,
        backorder_unit_weeks=bo_sum,
        cycle_service_level=1 - stockout_weeks / n if n else 1.0,
    )


# ---------------- 시험기간 시뮬레이션 ----------------
def simulate_test(params: pd.DataFrame, train_weeks: pd.DataFrame, test_weeks: pd.DataFrame,
                  tuned: pd.DataFrame, lt_samples: Optional[dict[str, list[int]]] = None,
                  S_order: Union[float, Mapping[str, float]] = config.INV_S_ORDER,
                  h: float = config.INV_HOLDING_RATE, demand_margin: float = 0.0,
                  shortage: bool = True) -> pd.DataFrame:
    """시리즈 × 정책(tuned에 있는 정책)을 시험기간 수요로 시뮬레이션한다 (웹 검증·3단계와 같은 seed 순번).

    정책 fit에는 학습기간 params·학습 주간 수요·4단계 손잡이만 쓰고, 시험 수요는 시뮬레이션 입력으로만 쓴다.
    시리즈 seed는 4단계와 같은 순번(params를 KEYS로 정렬한 순서)을 쓴다.
    test_weeks에 없는 시리즈와 tuned에 없는 (시리즈, 정책)은 건너뛰고,
    S_order는 공통 상수 또는 {part_id: 발주비용} (3단계 부품별 FOC).
    demand_margin > 0이면 정책 fit만 학습 수요 × (1 + 여유)로 한다 (params.inflate_for_fit, 3단계 --demand-margin).
    shortage=True면 시리즈의 중요도로 품절비를 계산해 총비용에 넣는다 (cost_model).
    """
    keyed = params.sort_values(KEYS).reset_index(drop=True)
    knobs = tuned.set_index([*KEYS, "policy"])["knob"]
    policies = sorted(tuned["policy"].unique())
    rows = []
    for i, row in enumerate(keyed.to_dict("records")):
        key = (row["part_id"], row["site_id"])
        train = train_weeks.loc[key].to_numpy(int)
        if key not in test_weeks.index:
            continue
        test = test_weeks.loc[key].to_numpy(int)
        lt = lt_samples.get(row["part_id"]) if lt_samples is not None else None
        sampler = make_lead_time_sampler(int(row["L_weeks"]), len(test), lt, series_seed(i))
        S_o = float(S_order[row["part_id"]]) if isinstance(S_order, Mapping) else S_order
        for name in policies:
            if (*key, name) not in knobs.index:
                continue
            knob = float(knobs.loc[(*key, name)])
            fit_row, fit_train = inflate_for_fit(row, train, demand_margin)
            pol = fit_policy(name, fit_row, fit_train, knob, S_order=S_o, h=h)
            res = simulate(pol, test, sampler, row["unit_cost"], h, S_o,
                           criticality=row.get("criticality_class") if shortage else None)
            rows.append({**{k: row[k] for k in (*KEYS, TYPE, "criticality_class", "target_fill", "unit_cost")},
                         "policy": name, "knob": knob, "s": pol.s, "S": pol.S, "Q": pol.Q, "R": pol.R,
                         **asdict(res), **{f"out_{k}": v for k, v in policy_outputs(pol, res).items()}})
    out = pd.DataFrame(rows)
    out["test_met"] = out["fill_rate"] >= out["target_fill"]
    return out
