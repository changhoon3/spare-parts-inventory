"""웹 화면 '계산·검증': 활성 시험 파일에 3단계 계획(학습 그룹 기준 모델·손잡이)을 그대로 적용해 본다.

- 재튜닝 없음. 정책 fit은 학습 params·학습 주간 수요·3단계 손잡이만 쓰고, 시험 수요는 시뮬레이션 입력으로만 쓴다.
- 시뮬레이션은 simulate.simulate_test를 그대로 쓴다 (같은 seed 순번 → 기본 시험 파일이면 3단계 결과와 같음).
- 초기 재고·리드타임 방식·발주비용·h는 3단계 plan.json meta를 따른다.
- 비교 기준 두 개 (같은 수요·같은 리드타임·같은 발주비용으로 시뮬레이션):
  ① 작년 그대로(LastYearCopy) — 학습기간 마지막 52주 수요를 같은 주차 예측으로 복사해 안전재고 없이 주문. 여유 없음.
  ② 표준 모델 통일(config.INV_STANDARD_MODEL = EOQ) — 전 부품에 같은 모델, 손잡이는 3단계 standard_model_knobs.csv.
     제안 방식과 같은 조건(수요 여유·튜닝 규칙)이라 '모델만 다른' 비교다.
- 비용 = 보관비 + 주문비 + 품절비(cost_model, 중요도별 b), 시험기간 동안의 합계(원). 52주 파일이면 3단계의 연 환산 비용과 같다.
이 모듈은 FastAPI를 모른다. 사용자에게 보여줄 문제는 ValidationError(한국어 문장)로 알린다.
"""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config
from inventory import datasets, demand, groups
from inventory.models.base import json_safe
from inventory.params import weekly_demand_matrix
from inventory.simulate import simulate_test

KEYS = config.INV_SERIES_KEYS
COPY = "LastYearCopy"
BASELINES = ("copy", "standard")                                  # 열 접두어 (standard = 표준 모델 통일)
BASE_COLS = ("fill_rate", "met", "stockout_weeks", "avg_inventory", "holding_cost", "ordering_cost", "shortage_cost",
             "total_cost", "n_orders")
COST_COLS = ("holding_cost", "ordering_cost", "shortage_cost", "total_cost")
RETRAIN_MSG = "학습 데이터가 바뀌었어요. 먼저 다시 학습해 주세요"
NO_RESULTS_MSG = "먼저 python main.py retrain을 실행하세요"
ITEM_COLUMNS = [
    "part_id", "site_id", "criticality_class", "train_quadrant", "train_group", "test_quadrant", "test_group",
    "group_changed", "model", "fill_rate", "cycle_service_level", "target_fill", "met", "stockout_weeks",
    "avg_inventory", "holding_cost", "ordering_cost", "shortage_cost", "total_cost", "n_orders", "fill_rate_train",
    *[f"{b}_{c}" for b in BASELINES for c in BASE_COLS],
]


class ValidationError(Exception):
    """계산할 수 없는 상태 (메시지는 화면에 그대로 보여준다)."""


def _dir(path: Optional[Path], default: Path) -> Path:
    return Path(path) if path is not None else default


def load_training_results(results_dir: Optional[Path] = None) -> dict:
    """3단계 plan(meta·items), 2단계 params·학습 주간 수요·LT 샘플, 1단계 분류 meta."""
    r = _dir(results_dir, config.INV_RESULTS_DIR)
    need = [r / config.INV_STAGE_DIRS["plan"] / "plan.json", r / config.INV_STAGE_DIRS["params"] / "params.csv", r / config.INV_STAGE_DIRS["params"] / "demand_weeks.csv",
            r / config.INV_STAGE_DIRS["classify"] / "classify_meta.json", r / config.INV_STAGE_DIRS["classify"] / "demand_classes.csv"]
    if not all(p.exists() for p in need):
        raise ValidationError(NO_RESULTS_MSG)
    doc = json.loads(need[0].read_text(encoding="utf-8"))
    meta = doc["meta"]
    lt = None
    if meta.get("lt_mode") == "sampled":
        lt = json.loads((r / config.INV_STAGE_DIRS["params"] / "lt_samples.json").read_text(encoding="utf-8"))
    return {"meta": meta, "plan": pd.DataFrame(doc["items"]),
            "params": pd.read_csv(need[1], encoding="utf-8-sig"),
            "train_weeks": pd.read_csv(need[2], encoding="utf-8-sig", index_col=[0, 1]), "lt": lt,
            "classes_dir": r / config.INV_STAGE_DIRS["classify"],
            "plan_dir": r / config.INV_STAGE_DIRS["plan"]}


def standard_model_knobs(plan_dir: Path) -> tuple[Optional[pd.DataFrame], str]:
    """표준 모델 통일 손잡이 (3단계 standard_model_knobs.csv, 없으면 None과 안내 문장)."""
    path = Path(plan_dir) / "standard_model_knobs.csv"
    if not path.exists():
        return None, "3단계 결과(standard_model_knobs.csv)가 없어 표준 모델과 비교를 건너뛰었어요 (python main.py retrain --full)."
    return pd.read_csv(path, encoding="utf-8-sig")[[*KEYS, "policy", "knob"]], ""


def _exclusions(params: pd.DataFrame, plan: pd.DataFrame, test_weeks: pd.DataFrame) -> tuple[pd.Index, list[dict]]:
    """계산 대상 시리즈와 제외 목록 [{reason, n, examples}]."""
    trained = pd.MultiIndex.from_frame(params[KEYS])
    live_plan = plan[plan["excluded_reason"].isna()]
    live = pd.MultiIndex.from_frame(live_plan[KEYS])
    in_test = test_weeks.index
    out = []

    def add(reason: str, idx: pd.Index) -> None:
        if len(idx):
            out.append({"reason": reason, "n": int(len(idx)),
                        "examples": [f"{p} / {s}" for p, s in list(idx)[:5]]})

    add("학습 데이터에 없는 부품·기지라서 정해 둔 계획이 없어요", in_test.difference(trained))
    add("학습기간에 수요가 한 번도 없어 그룹을 정하지 못했어요", in_test.intersection(trained).difference(live))
    add("시험 파일에 이 부품·기지의 수요 기록이 없어요", live.difference(in_test))
    return live.intersection(in_test), out


def _group_name(key: Optional[str]) -> Optional[str]:
    return groups.group_title(key) if groups.group_key(key) else None


def simulate_items(res: dict, test_weeks: pd.DataFrame, target: pd.Index,
                   standard: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """대상 시리즈를 제안 모델과 비교 기준 ①②로 시험 수요에 시뮬레이션한 시리즈별 표 (그룹 컬럼 제외)."""
    plan = res["plan"].set_index(KEYS).loc[target].reset_index()
    tuned = plan[[*KEYS, "knob"]].assign(policy=plan["model"])
    order_cost = dict(zip(plan["part_id"], plan["order_cost"].astype(float)))
    h, margin = float(res["meta"].get("h", config.INV_HOLDING_RATE)), float(res["meta"].get("demand_margin") or 0.0)
    run = (lambda t, m: simulate_test(res["params"], res["train_weeks"], test_weeks.loc[target], t,
                                                   res["lt"], order_cost, h, demand_margin=m))

    def only_target(knobs: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if knobs is None:
            return None
        k = knobs.set_index(KEYS)
        return k.loc[k.index.intersection(target)].reset_index()

    # 비교 기준마다 따로 돌린다 (표준 모델 이름이 그룹 모델 이름과 겹칠 수 있어서 정책 이름으로 나누지 않음)
    bases = {"copy": (plan[KEYS].assign(policy=COPY, knob=0.0), 0.0),      # ① 여유 없음, ② 제안과 같은 여유
             "standard": (only_target(standard), margin)}
    prop = run(tuned, margin).merge(plan[[*KEYS, "model", "fill_rate_train", "quadrant"]], on=KEYS,
                                    validate="one_to_one")
    out = prop.assign(met=prop["test_met"], avg_inventory=prop["avg_onhand_value"] / prop["unit_cost"])
    for pre, (knobs, m) in bases.items():
        if knobs is None or not len(knobs):
            b = pd.DataFrame(columns=[*KEYS, *BASE_COLS])
        else:
            b = run(knobs, m).rename(columns={"test_met": "met"})
            b = b.assign(avg_inventory=b["avg_onhand_value"] / b["unit_cost"])[[*KEYS, *BASE_COLS]]
        out = out.merge(b.rename(columns={c: f"{pre}_{c}" for c in BASE_COLS}), on=KEYS, how="left")
    return out.rename(columns={"quadrant": "train_quadrant"})


def _share(s: pd.Series) -> Optional[float]:
    return float(s.astype(bool).mean()) if len(s) else None


def _baseline_block(g: pd.DataFrame, pre: str) -> Optional[dict]:
    """비교 기준 한 개의 합계와 제안 방식 대비 절감률 (같은 시리즈끼리만)."""
    both = g.dropna(subset=[f"{pre}_total_cost"])
    if not len(both):
        return None
    prop, base = float(both["total_cost"].sum()), float(both[f"{pre}_total_cost"].sum())
    return {"n": int(len(both)), "met_share": _share(both[f"{pre}_met"]),
            "mean_fill_rate": float(both[f"{pre}_fill_rate"].mean()),
            **{c: float(both[f"{pre}_{c}"].sum()) for c in COST_COLS},
            "proposed_cost": prop, "saving_pct": (base - prop) / base * 100 if base > 0 else None}


def _block(g: pd.DataFrame) -> dict:
    bases = {pre: _baseline_block(g, pre) for pre in BASELINES}
    ref = bases["copy"] or {}
    return {"n": int(len(g)), "n_met": int(g["met"].astype(bool).sum()), "met_share": _share(g["met"]),
            "mean_fill_rate": float(g["fill_rate"].mean()) if len(g) else None,
            "mean_cycle_service_level": float(g["cycle_service_level"].mean()) if len(g) else None,
            **{c: float(g[c].sum()) for c in COST_COLS},
            "n_compared": ref.get("n", 0), "baseline_cost": ref.get("total_cost"),
            "baseline_met_share": ref.get("met_share"), "saving_pct": ref.get("saving_pct"), "baselines": bases}


def summarize(items: pd.DataFrame) -> dict:
    """전체·그룹별(학습 그룹)·중요도별 달성률과 비용, 그룹 유지율, 학습×시험 그룹 교차표."""
    by_group = []
    for k in groups.ordered_keys():
        g = items[items["train_quadrant"] == k]
        by_group.append({"key": k, "model": groups.group_model(k), "target_fill_mean":
                         float(g["target_fill"].mean()) if len(g) else None, **_block(g)})
    by_class = [{"criticality_class": c, "target_fill": float(g["target_fill"].iloc[0]), **_block(g)}
                for c, g in items.groupby("criticality_class")]
    cols = [*groups.ordered_keys(), config.INV_NO_DEMAND]
    ct = pd.crosstab(items["train_quadrant"], items["test_quadrant"].fillna(config.INV_NO_DEMAND)).reindex(
        index=groups.ordered_keys(), columns=cols, fill_value=0)
    return {"overall": _block(items), "by_group": by_group, "by_class": by_class,
            "retention": _share(~items["group_changed"].astype(bool)),
            "n_changed": int(items["group_changed"].astype(bool).sum()),
            "crosstab": {"rows": list(ct.index), "cols": cols, "values": ct.to_numpy(int).tolist()}}


def validate(file_id: Optional[str] = None, store: Optional[datasets.DataStore] = None,
             results_dir: Optional[Path] = None, runs_dir: Optional[Path] = None, save: bool = True) -> dict:
    """활성(또는 지정) 시험 파일로 계산·검증하고 결과를 runs_dir/<시각>/에 저장한다.

    반환: {"run_id", "summary"(JSON용 dict), "items"(DataFrame)}
    """
    t0 = time.perf_counter()
    st = datasets.status(store)
    if st["locked"]:
        raise ValidationError("다시 학습하는 중이에요. 끝난 뒤에 검증해 주세요.")
    if st["needs_retrain"]:
        raise ValidationError(RETRAIN_MSG)
    res = load_training_results(results_dir)
    file_id = file_id or st["active_test"]
    test_weeks = weekly_demand_matrix(datasets.load_test_history(file_id, store))
    target, excluded = _exclusions(res["params"], res["plan"], test_weeks)
    if not len(target):
        raise ValidationError("이 시험 파일에는 계산할 수 있는 부품·기지가 없어요.")
    standard, note = standard_model_knobs(res["plan_dir"])
    items = simulate_items(res, test_weeks, target, standard)
    cls, _ = demand.classify_test(file_id, res["classes_dir"], store)
    items = items.merge(cls[[*KEYS, "test_quadrant"]], on=KEYS, how="left")
    items["test_quadrant"] = items["test_quadrant"].where(items["test_quadrant"].isin(groups.ordered_keys()))
    items["group_changed"] = items["train_quadrant"] != items["test_quadrant"].fillna(config.INV_NO_DEMAND)
    items["train_group"] = items["train_quadrant"].map(_group_name)
    items["test_group"] = items["test_quadrant"].map(_group_name)
    items = items[ITEM_COLUMNS].sort_values(KEYS).reset_index(drop=True)

    entry = datasets.list_files(store).set_index("id").loc[file_id]
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = {
        "run_id": run_id, "created_at": datetime.now().isoformat(timespec="seconds"),
        "training_version": st["last_trained_version"], "test_file": file_id,
        "test_period": [entry["date_min"], entry["date_max"]], "n_weeks": int(test_weeks.shape[1]),
        "n_test_series": int(len(test_weeks)), "n_target": int(len(items)), "excluded": excluded,
        "current_note": note, "standard_model": config.INV_STANDARD_MODEL,
        "plan_meta": {k: res["meta"].get(k) for k in ("order_cost_mode", "lt_mode", "h", "demand_margin")},
        "cost_basis": f"시험기간 {test_weeks.shape[1]}주 동안의 합계",
        **summarize(items), "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    summary = json_safe(summary)
    if save:
        out = _dir(runs_dir, config.INV_WEB_RUNS_DIR) / run_id
        n = 2
        while out.exists():
            out = out.with_name(f"{run_id}_{n}")
            n += 1
        summary["run_id"] = out.name
        out.mkdir(parents=True)
        items.to_csv(out / "items.csv", index=False, encoding="utf-8-sig")
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"run_id": summary["run_id"], "summary": summary, "items": items}


def recent_runs(runs_dir: Optional[Path] = None, n: int = config.INV_WEB_RECENT_RUNS) -> list[dict]:
    """최근 검증 기록 n개의 요약 (새것부터)."""
    d = _dir(runs_dir, config.INV_WEB_RUNS_DIR)
    if not d.exists():
        return []
    runs = sorted((p for p in d.iterdir() if (p / "summary.json").exists()), key=lambda p: p.name, reverse=True)
    out = []
    for p in runs[:n]:
        s = json.loads((p / "summary.json").read_text(encoding="utf-8"))
        out.append({k: s.get(k) for k in ("run_id", "created_at", "training_version", "test_file", "n_target",
                                          "overall", "retention", "elapsed_sec")})
    return out


def run_items_path(run_id: str, runs_dir: Optional[Path] = None) -> Path:
    """검증 기록의 items.csv 경로 (폴더 밖을 가리키는 id는 거부)."""
    d = _dir(runs_dir, config.INV_WEB_RUNS_DIR).resolve()
    p = (d / run_id / "items.csv").resolve()
    if d not in p.parents or not p.exists():
        raise ValidationError(f"검증 기록을 찾을 수 없어요: {run_id}")
    return p
