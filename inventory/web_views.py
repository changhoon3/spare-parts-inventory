"""웹 화면에 보여줄 데이터 묶음 (읽기 전용). 계산은 기존 inventory 함수를 부르고, 여기서는 모양만 맞춘다.

FastAPI를 모른다. 학습 결과가 없으면 web_validate.ValidationError(NO_RESULTS_MSG)를 낸다.
"""

import io
import json
from pathlib import Path
from typing import Optional

import pandas as pd

import config
from inventory import datasets, demand, groups
from inventory.models import get_model
from inventory.models.base import json_safe
from inventory.params import weekly_demand_matrix
from inventory.plots import jitter_x, scatter_rows
from inventory.web_validate import NO_RESULTS_MSG, ValidationError, load_training_results

KEYS = config.INV_SERIES_KEYS
SIDES = {q: {"x": 1 if foc else -1, "y": 1 if cv else -1} for (foc, cv), q in config.INV_FOC_QUADRANTS.items()}


def _results(results_dir: Optional[Path]) -> Path:
    return Path(results_dir) if results_dir is not None else config.INV_RESULTS_DIR


def group_cards(summary: Optional[list[dict]] = None) -> list[dict]:
    """INV_GROUPS 순서의 그룹 정보 (이름·색·설명·모델 설명·사분면 방향·시리즈 수)."""
    counts = {g["quadrant"]: g for g in (summary or [])}
    out = []
    for k in groups.ordered_keys():
        model = get_model(groups.group_model(k)).META
        s = counts.get(k, {})
        out.append({"key": k, "label": groups.group_label(k), "code": groups.group_code(k),
                    "title": groups.group_title(k), "color": groups.group_color(k),
                    "description": config.INV_GROUPS[k]["description"], "model": model["id"],
                    "model_name": model["name_ko"], "model_plain": model["plain_ko"], "side": SIDES[k],
                    "n_series": s.get("n_series"), "sum_total_cost": s.get("sum_total_cost")})
    return out


def overview(results_dir: Optional[Path] = None, store: Optional[datasets.DataStore] = None) -> dict:
    """화면 ①·④용 숫자와 그룹·모델 정보."""
    r = _results(results_dir)
    plan_dir = r / config.INV_STAGE_DIRS["plan"]
    if not (plan_dir / "group_summary.json").exists() or not (r / config.INV_STAGE_DIRS["params"] / "params.csv").exists():
        raise ValidationError(NO_RESULTS_MSG)
    params = pd.read_csv(r / config.INV_STAGE_DIRS["params"] / "params.csv", encoding="utf-8-sig", usecols=KEYS)
    summary = json.loads((plan_dir / "group_summary.json").read_text(encoding="utf-8"))
    models = json.loads((plan_dir / "models.json").read_text(encoding="utf-8"))
    st = datasets.status(store)
    meta = summary["meta"]
    return json_safe({
        "n_parts": int(params["part_id"].nunique()), "n_sites": int(params["site_id"].nunique()),
        "n_series": int(len(params)), "n_excluded": meta.get("n_excluded"),
        "train_period": st["train_period"], "training_version": st["last_trained_version"],
        "needs_retrain": st["needs_retrain"], "active_test": st["active_test"],
        "plan_meta": {k: meta.get(k) for k in ("order_cost_mode", "lt_mode", "h", "demand_margin",
                                               "created_at")},
        "target_fill": config.INV_TARGET_FILL, "groups": group_cards(summary["groups"]), "models": models,
    })


def _classes(results_dir: Optional[Path]) -> tuple[pd.DataFrame, dict]:
    d = _results(results_dir) / config.INV_STAGE_DIRS["classify"]
    if not (d / "demand_classes.csv").exists():
        raise ValidationError(NO_RESULTS_MSG)
    meta = json.loads((d / "classify_meta.json").read_text(encoding="utf-8"))
    return pd.read_csv(d / "demand_classes.csv", encoding="utf-8-sig"), meta


def _train_points(classes: pd.DataFrame, m: float) -> pd.DataFrame:
    d = scatter_rows(classes)
    return d.assign(x=jitter_x(d["sep_x"].to_numpy(float), m, config.INV_SEED), y=d["sep_y"].astype(float))


def classification(results_dir: Optional[Path] = None) -> dict:
    """학습 산점도 점 (x = 1단계 그림과 같은 지터를 준 sep_x, y = sep_y)."""
    classes, meta = _classes(results_dir)
    d = _train_points(classes, meta["margin_m"])
    return json_safe({"margin": meta["margin_m"], "points": [
        {"part": p, "site": s, "x": round(x, 4), "y": round(y, 4), "key": q}
        for p, s, x, y, q in zip(d["part_id"], d["site_id"], d["x"], d["y"], d["quadrant"])]})


def test_classification(file_id: Optional[str] = None, results_dir: Optional[Path] = None,
                        store: Optional[datasets.DataStore] = None) -> dict:
    """활성 시험 파일의 점: 학습 위치(tx, ty), 시험 위치(x, y), 학습·시험 그룹, 변경 여부 + 교차표.

    계산 대상(학습 그룹이 있는 시리즈)만 넣는다. 시험기간 수요가 없으면 시험 그룹은 NoDemand(점 없음).
    x는 FOC로만 정해지므로 학습 점과 같은 지터를 그대로 쓴다.
    """
    classes, meta = _classes(results_dir)
    train = _train_points(classes, meta["margin_m"]).set_index(KEYS)
    cls, _ = demand.classify_test(file_id, _results(results_dir) / config.INV_STAGE_DIRS["classify"], store)
    cls = cls[cls["train_quadrant"].isin(groups.ordered_keys())].set_index(KEYS)
    cls = cls.join(train[["x", "y"]].rename(columns={"x": "tx", "y": "ty"}), how="inner")
    test_key = cls["test_quadrant"].where(cls["test_quadrant"].isin(groups.ordered_keys()), config.INV_NO_DEMAND)
    x = cls["tx"].where(cls["test_sep_y"].notna())          # 시험 sep_x = 학습 sep_x (같은 FOC) → 같은 지터
    points = [{"part": p, "site": s, "tx": round(tx, 4), "ty": round(ty, 4),
               "x": None if pd.isna(xx) or pd.isna(yy) else round(xx, 4),
               "y": None if pd.isna(yy) else round(yy, 4),
               "train_key": tk, "test_key": sk, "changed": tk != sk}
              for (p, s), tx, ty, xx, yy, tk, sk in zip(cls.index, cls["tx"], cls["ty"], x, cls["test_sep_y"],
                                                      cls["train_quadrant"], test_key)]
    cols = [*groups.ordered_keys(), config.INV_NO_DEMAND]
    ct = pd.crosstab(cls["train_quadrant"], test_key).reindex(index=groups.ordered_keys(), columns=cols,
                                                               fill_value=0)
    st = datasets.status(store)
    return json_safe({"test_file": file_id or st["active_test"], "margin": meta["margin_m"], "points": points,
                      "n": len(points), "n_changed": int(sum(p["changed"] for p in points)),
                      "crosstab": {"rows": list(ct.index), "cols": cols, "values": ct.to_numpy(int).tolist()}})


def test_overview(results_dir: Optional[Path] = None, store: Optional[datasets.DataStore] = None) -> dict:
    """⑤-1 데이터 확인: 활성 시험 파일 요약과 계산 대상·제외 수."""
    from inventory.web_validate import _exclusions

    res = load_training_results(results_dir)
    st = datasets.status(store)
    entry = datasets.list_files(store).set_index("id").loc[st["active_test"]]
    weeks = weekly_demand_matrix(datasets.load_test_history(None, store))
    target, excluded = _exclusions(res["params"], res["plan"], weeks)
    plan = res["plan"].set_index(KEYS).loc[target]
    flow = [{"key": k, "model": groups.group_model(k), "n": int((plan["quadrant"] == k).sum())}
            for k in groups.ordered_keys()]
    return json_safe({"test_file": st["active_test"], "period": [entry["date_min"], entry["date_max"]],
                      "rows": int(entry["rows"]), "n_weeks": int(weeks.shape[1]), "n_series": int(len(weeks)),
                      "n_target": int(len(target)), "excluded": excluded, "flow": flow})


def template_csv() -> str:
    """업로드 양식: history 필수 컬럼 헤더 + 예시 3줄 (부품 표의 실제 part_id 사용)."""
    cols = [config.INV_DATE_COL, "site_id", "part_id", config.INV_DEMAND_COL]
    try:
        parts = pd.read_csv(datasets.DataStore().parts_path, encoding="utf-8-sig", usecols=["part_id"])
        pid = str(parts["part_id"].iloc[0])
    except (FileNotFoundError, ValueError, IndexError):
        pid = "P00001"
    rows = [("2025-01-06", "SITE01", pid, 2), ("2025-01-13", "SITE01", pid, 0), ("2025-01-06", "SITE02", pid, 1)]
    buf = io.StringIO()
    pd.DataFrame(rows, columns=cols).to_csv(buf, index=False)
    return buf.getvalue()
