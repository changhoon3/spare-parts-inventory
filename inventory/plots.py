"""재고 파이프라인 그림 (1단계 분류, 4단계 모델 비교, 3단계 그룹·비교). 계산과 분리되어 있다.

그룹 이름은 항상 inventory.groups에서 가져온다. 한글 폰트가 없으면(setup_korean_font → None) code를 쓴다.
"""

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D  # noqa: F401

import config
from inventory import groups
from inventory.models import get_model


def setup_korean_font(candidates: tuple[str, ...] = config.INV_FONT_CANDIDATES) -> Optional[str]:
    """한글 폰트를 Malgun Gothic → AppleGothic → NanumGothic 순서로 찾아 설정하고 이름을 돌려준다.

    axes.unicode_minus = False로 둔다. 셋 다 없으면 경고하고 None (호출 쪽에서 라벨을 code로 대체).
    """
    import warnings

    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return name
    warnings.warn(f"한글 폰트({', '.join(candidates)})를 찾지 못했습니다. 그림 라벨을 code로 대체합니다.")
    return None


def _color_map(labels: list[str]) -> dict[str, str]:
    """라벨별 색상을 정한다. config에 없는 라벨은 FALLBACK_COLORS를 순서대로 쓴다."""
    fallback = iter(config.FALLBACK_COLORS * (len(labels) // len(config.FALLBACK_COLORS) + 1))
    return {lb: config.LABEL_COLORS.get(lb) or next(fallback) for lb in labels}


def _draw_thresholds(ax: plt.Axes, thresholds: tuple[float, float], x_col: str, y_col: str) -> None:
    """x, y 기준선을 점선과 값 주석으로 그린다."""
    xt, yt = thresholds
    line = dict(color=config.THRESHOLD_LINE_COLOR, linestyle="--", linewidth=1, zorder=1)
    ax.axvline(xt, **line)
    ax.axhline(yt, **line)
    ax.annotate(f"{x_col} = {xt:,.2f}", (xt, 1), xycoords=("data", "axes fraction"),
                xytext=(4, -12), textcoords="offset points", fontsize=8,
                color=config.THRESHOLD_LINE_COLOR)
    ax.annotate(f"{y_col} = {yt:,.2f}", (1, yt), xycoords=("axes fraction", "data"),
                xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=8,
                color=config.THRESHOLD_LINE_COLOR)


def _finish(fig: plt.Figure, save_path: Optional[Path], show: bool) -> None:
    """레이아웃 정리 후 저장/표시한다."""
    fig.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=config.DPI)
        print(f"[plot] saved -> {save_path}")
    if show:
        plt.show()


def plot_foc_cv2_raw(
    df: pd.DataFrame,
    eps: float,
    cv2_thr: float,
    order: list[str],
    label_col: str = "demand_type",
    x_col: str = "fixed_ordering_cost",
    y_col: str = "CV2",
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """원래 값 산점도. x축 symlog(linthresh = ε), 점선 = ε와 CV² 기준값, 타입별 색."""
    colors = _color_map(order)
    fig, ax = plt.subplots(figsize=config.FIGSIZE)
    for lb in order:
        sub = df[df[label_col] == lb]
        ax.scatter(sub[x_col], sub[y_col], s=config.POINT_SIZE * 0.8, alpha=config.POINT_ALPHA,
                   color=colors[lb], edgecolors="white", linewidths=0.4, label=f"{lb} (n={len(sub)})", zorder=2)
    ax.set_xscale("symlog", linthresh=eps)
    _draw_thresholds(ax, (eps, cv2_thr), "FOC ε", y_col)
    ax.set_xlabel(f"{x_col} (symlog, linear below ε = {eps:,.2f})")
    ax.set_ylabel(f"{y_col} (training period)")
    ax.set_title(title or "Fixed ordering cost vs CV²")
    ax.grid(True, alpha=0.25)
    ax.legend(title=label_col, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    _finish(fig, save_path, show)
    return fig


def plot_foc_cv2_separated(
    df: pd.DataFrame,
    m: float,
    order: list[str],
    quadrant_of: dict[str, str],
    label_col: str = "demand_type",
    jitter_seed: int = 42,
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """분리 변환 공간 산점도. 원점 축 실선, |값| < m 띠는 회색 음영, 사분면마다 'Qk 타입 (n=…)'.

    FOC = 0인 점들이 한 세로줄로 겹치므로 그림에서만 x 방향 지터를 준다.
    지터는 축에서 멀어지는 방향으로 0 ~ m/4라서 점이 빈 띠 안으로 들어가지 않는다 (CSV 값은 그대로).
    """
    colors = _color_map(order)
    x = jitter_x(df["sep_x"].to_numpy(float), m, jitter_seed)
    y = df["sep_y"].to_numpy(float)
    fig, ax = plt.subplots(figsize=config.FIGSIZE)
    ax.axvspan(-m, m, color="#888888", alpha=0.15, lw=0, zorder=0)
    ax.axhspan(-m, m, color="#888888", alpha=0.15, lw=0, zorder=0)
    ax.axvline(0, color="#333333", lw=1.0, zorder=1)
    ax.axhline(0, color="#333333", lw=1.0, zorder=1)
    for lb in order:
        sel = (df[label_col] == lb).to_numpy()
        ax.scatter(x[sel], y[sel], s=config.POINT_SIZE * 0.7, alpha=config.POINT_ALPHA, color=colors[lb],
                   edgecolors="white", linewidths=0.4, label=lb, zorder=2)
    lim_x = max(np.nanmax(np.abs(x)), m) * 1.08
    lim_y = max(np.nanmax(np.abs(y)), m) * 1.08
    ax.set_xlim(-lim_x, lim_x)
    ax.set_ylim(-lim_y, lim_y)
    corner = {"Q1": (1, 1), "Q2": (-1, 1), "Q3": (-1, -1), "Q4": (1, -1)}
    for lb in order:
        q = quadrant_of[lb]
        sx, sy = corner[q]
        n = int((df[label_col] == lb).sum())
        ax.text(sx * lim_x * 0.97, sy * lim_y * 0.96, f"{q} {lb} (n={n})", ha="right" if sx > 0 else "left",
                va="top" if sy > 0 else "bottom", fontsize=10, fontweight="bold", color=colors[lb],
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=colors[lb], alpha=0.9), zorder=3)
    ax.set_xlabel(f"sep_x  (−: FOC ≤ ε, +: FOC > ε; |sep_x| ≥ m = {m})")
    ax.set_ylabel(f"sep_y  (−: CV² < 0.49, +: CV² ≥ 0.49; |sep_y| ≥ m = {m})")
    ax.set_title(title or "Separated quadrant space")
    ax.grid(True, alpha=0.2)
    ax.legend(title=label_col, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    _finish(fig, save_path, show)
    return fig


def plot_type_policy_costs(
    summary: pd.DataFrame,
    models: dict[str, str],
    type_order: list[str],
    policy_order: list[str],
    colors: dict[str, str],
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """타입별 × 정책별 평균 총비용 막대. 막대 위에 목표 만족 비율, 선정 모델은 굵은 테두리.

    summary 컬럼: demand_type, policy, mean_cost_common, met_share, n_common.
    """
    types = [t for t in type_order if t in set(summary["demand_type"])]
    n_pol = len(policy_order)
    width = 0.8 / n_pol
    fig, ax = plt.subplots(figsize=config.FIGSIZE)
    for j, pol in enumerate(policy_order):
        sub = summary[summary["policy"] == pol].set_index("demand_type").reindex(types)
        x = np.arange(len(types)) + (j - (n_pol - 1) / 2) * width
        chosen = [models.get(t) == pol for t in types]
        bars = ax.bar(x, sub["mean_cost_common"], width * 0.92, color=colors.get(pol, "#888888"), label=pol,
                      edgecolor=["#111111" if c else "none" for c in chosen],
                      linewidth=[2.2 if c else 0 for c in chosen], zorder=2)
        for b, met, c in zip(bars, sub["met_share"], chosen):
            # 막대가 좁아 이웃 라벨과 겹치지 않도록 세로로 표기
            ax.annotate(("★ " if c else "") + f"{met:.1%}", (b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", rotation=90,
                        fontsize=8, fontweight="bold" if c else "normal", color="#222222")
    n_common = summary.drop_duplicates("demand_type").set_index("demand_type")["n_common"].reindex(types)
    ax.set_xticks(np.arange(len(types)))
    ax.set_xticklabels([f"{t}\n(n={int(n)} series)" for t, n in zip(types, n_common)])
    ax.set_ylabel("mean total cost per series, 104 training weeks")
    ax.set_title(title or "Mean total cost by demand type and policy")
    ax.margins(y=0.12)
    ax.grid(True, axis="y", alpha=0.25, zorder=0)
    leg = ax.legend(title="policy", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    leg._legend_box.align = "left"
    ax.annotate("bar label = share of series\nmeeting target fill rate\n★ / bold edge = selected model",
                (1.02, 0.62), xycoords="axes fraction", fontsize=8, color="#444444", va="top")
    _finish(fig, save_path, show)
    return fig


def _names(korean: bool) -> dict[str, str]:
    """키 → 그림에 쓸 그룹 이름 (한글 폰트가 없으면 code)."""
    return {k: (groups.group_title(k) if korean else groups.group_code(k)) for k in groups.ordered_keys()}


def scatter_rows(classes: pd.DataFrame) -> pd.DataFrame:
    """산점도에 그리는 행 (분리 좌표와 사분면이 있는 학습 시리즈, 원래 순서)."""
    return classes.dropna(subset=["sep_x", "sep_y", "quadrant"])


def jitter_x(x: np.ndarray, m: float, seed: int = config.INV_SEED) -> np.ndarray:
    """그림 전용 x 지터: 축에서 멀어지는 방향으로 0 ~ m/4 (1단계 그림과 같은 방식). 웹 화면도 이 값을 쓴다."""
    rng = np.random.default_rng(seed)
    return x + np.sign(x) * rng.uniform(0, m / 4, size=len(x))


def plot_group_scatter(classes: pd.DataFrame, m: float, title: Optional[str] = None,
                       jitter_seed: int = config.INV_SEED, save_path: Optional[Path] = None,
                       show: bool = True) -> Optional[str]:
    """1단계 분리 변환 공간(sep_x, sep_y)에 그룹별 색, 사분면마다 그룹 이름·모델 이름·개수.

    classes 컬럼: sep_x, sep_y, quadrant (학습기간). FOC = 0 점은 그림에서만 축 반대 방향 x 지터(≤ m/4).
    반환: 사용한 한글 폰트 이름 (없으면 None).
    """
    font = setup_korean_font()
    names = _names(font is not None)
    d = scatter_rows(classes)
    x = jitter_x(d["sep_x"].to_numpy(float), m, jitter_seed)
    y = d["sep_y"].to_numpy(float)

    fig, ax = plt.subplots(figsize=config.FIGSIZE)
    ax.axvspan(-m, m, color="#888888", alpha=0.15, lw=0, zorder=0)
    ax.axhspan(-m, m, color="#888888", alpha=0.15, lw=0, zorder=0)
    ax.axvline(0, color="#333333", lw=1.0, zorder=1)
    ax.axhline(0, color="#333333", lw=1.0, zorder=1)
    lim_x = max(np.nanmax(np.abs(x)), m) * 1.08
    lim_y = max(np.nanmax(np.abs(y)), m) * 1.08
    corner = {"Q1": (1, 1), "Q2": (-1, 1), "Q3": (-1, -1), "Q4": (1, -1)}
    for key in groups.ordered_keys():
        sel = (d["quadrant"] == key).to_numpy()
        color = groups.group_color(key)
        model = get_model(groups.group_model(key)).META
        model_name = model["name_ko"] if font else model["name_en"]
        ax.scatter(x[sel], y[sel], s=config.POINT_SIZE * 0.7, alpha=config.POINT_ALPHA, color=color,
                   edgecolors="white", linewidths=0.4, label=f"{names[key]} — {model_name}", zorder=2)
        sx, sy = corner[key]
        ax.text(sx * lim_x * 0.97, sy * lim_y * 0.96, f"{names[key]} (n={int(sel.sum())})\n{model_name}",
                ha="right" if sx > 0 else "left", va="top" if sy > 0 else "bottom", fontsize=10,
                fontweight="bold", color=color,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.92), zorder=3)
    ax.set_xlim(-lim_x, lim_x)
    ax.set_ylim(-lim_y, lim_y)
    ax.set_xlabel("sep_x  (-: FOC ≤ ε,  +: FOC > ε)")
    ax.set_ylabel("sep_y  (-: CV² < 0.49,  +: CV² ≥ 0.49)")
    ax.set_title(title or "Policy groups in separated quadrant space (training period)")
    ax.grid(True, alpha=0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    _finish(fig, save_path, show)
    return font


def plot_compare_single(curves: pd.DataFrame, title: Optional[str] = None,
                        save_path: Optional[Path] = None, show: bool = True) -> Optional[str]:
    """비용–가용률 곡선 두 칸: 왼쪽 x = 목표 달성 비율, 오른쪽 x = 평균 충족률, y = 시험기간 총비용(백만 원).

    점 = 수요 여유 하나. 곡선이 아래(같은 가용률에서 더 쌈)일수록 좋다. 선 끝에 방식 이름을 직접 쓴다.
    """
    font = setup_korean_font()
    ko = font is not None
    label = {"group": "그룹별 모델" if ko else "group models",
             **{m: (f"전부 {m}" if ko else f"all {m}") for m in curves["method"].unique() if m != "group"}}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    panels = [("met_share", "목표를 지킨 부품 비율 (%)" if ko else "share of series meeting target (%)"),
              ("mean_fill_rate", "평균 충족률 (%)" if ko else "mean fill rate (%)")]
    gap = (curves["total_cost"].max() - curves["total_cost"].min()) / 1e6 * 0.06     # 끝 라벨 최소 세로 간격
    for ax, (col, xlabel) in zip(axes, panels):
        ends = []
        for name, c in curves.groupby("method", sort=False):
            c = c.sort_values("demand_margin")
            x, y = c[col] * 100, c["total_cost"] / 1e6
            color = config.INV_COMPARE_COLORS.get(name, "#888888")
            ax.plot(x, y, "-o", color=color, lw=2, ms=8, mec="white", mew=2, zorder=3 if name == "group" else 2,
                    label=label[name])
            ends.append([float(y.iloc[-1]), name, color])
        x_lab = float(curves[col].max() * 100)
        ends.sort()
        for i in range(1, len(ends)):                                       # 겹치지 않게 위로 밀기
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for y_lab, name, color in ends:
            ax.annotate(label[name], (x_lab, y_lab), xytext=(10, 0), textcoords="offset points", va="center",
                        fontsize=9, color="#333333",
                        bbox={"boxstyle": "square,pad=0.1", "fc": "none", "ec": "none"})
        g = curves[curves["method"] == "group"].sort_values("demand_margin")
        for xi, yi, m in zip(g[col] * 100, g["total_cost"] / 1e6, g["demand_margin"]):
            ax.annotate(f"{m:.0%}", (xi, yi), xytext=(-4, 9), textcoords="offset points", ha="right",
                        fontsize=8, color="#555555")
        ax.set_xlabel(xlabel)
        ax.grid(True, alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.18)
    axes[0].set_ylabel("시험기간 총비용 (백만 원)" if ko else "total cost, test period (millions)")
    axes[0].legend(loc="upper left", frameon=False)
    fig.suptitle(title or ("같은 가용률에서 누가 더 싼가 — 아래쪽 곡선일수록 좋음 (점 위 숫자 = 수요 여유)" if ko
                           else "Cost vs service: lower curve is better (labels = demand margin)"))
    _finish(fig, save_path, show)
    return font


def plot_group_cost_fill(summary: pd.DataFrame, title: Optional[str] = None,
                         save_path: Optional[Path] = None, show: bool = True) -> Optional[str]:
    """그룹별 총비용(연, 합계) 막대 + 시험기간 평균 fill rate 점(오른쪽 축).

    summary 컬럼: quadrant, sum_total_cost, mean_fill_rate_test, met_test_share, n_series, model.
    """
    font = setup_korean_font()
    names = _names(font is not None)
    s = summary.set_index("quadrant").reindex(groups.ordered_keys())
    keys = list(s.index)
    xs = np.arange(len(keys))
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(xs, s["sum_total_cost"] / 1e6, color=[groups.group_color(k) for k in keys], width=0.6, zorder=2)
    for b, k in zip(bars, keys):
        ax.annotate(f"{s.loc[k, 'sum_total_cost'] / 1e6:,.2f}M", (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{names[k]}\n{s.loc[k, 'model']}\n(n={int(s.loc[k, 'n_series'])})" for k in keys])
    ax.set_ylabel("total cost per year, millions (test period 2024)")
    ax.grid(True, axis="y", alpha=0.25, zorder=0)
    ax2 = ax.twinx()
    ax2.plot(xs, s["mean_fill_rate_test"], "o", color="#222222", markersize=9, zorder=3, label="mean fill rate (test)")
    for x, k in zip(xs, keys):
        ax2.annotate(f"{s.loc[k, 'mean_fill_rate_test']:.3f}\nmet {s.loc[k, 'met_test_share']:.0%}",
                     (x, s.loc[k, "mean_fill_rate_test"]), xytext=(14, -6), textcoords="offset points", fontsize=8)
    ax2.set_ylim(min(0.8, float(s["mean_fill_rate_test"].min()) - 0.02), 1.0)
    ax2.set_ylabel("mean fill rate, test period")
    ax2.legend(loc="lower right", frameon=False)
    ax.set_title(title or "Total cost and test fill rate by policy group")
    _finish(fig, save_path, show)
    return font
