"""분류 결과 산점도 및 KNN 예측 시각화."""

from pathlib import Path
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

import config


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


def plot_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    label_col: str = config.LABEL_COL,
    title: Optional[str] = None,
    log_x: bool = False,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """label별 색상으로 산점도를 그리고, df.attrs의 기준선을 점선으로 표시한다."""
    order = [lb for lb in df.attrs.get("label_order", []) if lb in set(df[label_col])]
    order += sorted(set(df[label_col]) - set(order), key=str)
    colors = _color_map(order)

    fig, ax = plt.subplots(figsize=config.FIGSIZE)
    for lb in order:
        sub = df[df[label_col] == lb]
        ax.scatter(sub[x_col], sub[y_col], s=config.POINT_SIZE, alpha=config.POINT_ALPHA,
                   color=colors[lb], edgecolors="white", linewidths=0.5,
                   label=f"{lb} (n={len(sub)})")

    if df.attrs.get("thresholds"):
        _draw_thresholds(ax, df.attrs["thresholds"], x_col, y_col)

    if log_x:
        ax.set_xscale("log")
    ax.set_xlabel(x_col + (" (log scale)" if log_x else ""))
    ax.set_ylabel(y_col)
    ax.set_title(title or f"{y_col} vs {x_col} (n={len(df)})")
    ax.grid(True, alpha=0.25)
    ax.legend(title=label_col, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    _finish(fig, save_path, show)
    return fig


def plot_knn(
    train: pd.DataFrame,
    pred: pd.DataFrame,
    x_col: str,
    y_col: str,
    labels: list[str],
    thresholds: tuple[float, float],
    label_col: str = config.LABEL_COL,
    true_col: Optional[str] = None,
    boundary_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    highlight: Optional[tuple[pd.Series, pd.DataFrame]] = None,
    title: Optional[str] = None,
    log_x: bool = False,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """학습 데이터(흐린 점) 위에 test 예측(★, 예측 그룹 색)을 그린다.

    Args:
        true_col: 정답 컬럼. 주어지면 오분류 ★를 굵은 검은 테두리로 표시한다.
        boundary_fn: 원본 스케일 (n, 2) 배열 -> 예측 label 배열. 주어지면 결정 경계 배경을 칠한다.
        highlight: (test 한 행, 그 이웃 학습 행들). 주어지면 이웃과 선으로 연결한다.
    """
    colors = _color_map(labels)
    fig, ax = plt.subplots(figsize=config.FIGSIZE)

    # 축 범위를 먼저 정해 결정 경계 격자를 그 범위로 만든다
    xs = pd.concat([train[x_col], pred[x_col]])
    ys = pd.concat([train[y_col], pred[y_col]])
    if log_x:
        ax.set_xscale("log")
        lo, hi = np.log10(xs.min()), np.log10(xs.max())
        pad = (hi - lo) * 0.04
        x_lim = (10 ** (lo - pad), 10 ** (hi + pad))
    else:
        pad = (xs.max() - xs.min()) * 0.04
        x_lim = (xs.min() - pad, xs.max() + pad)
    y_pad = (ys.max() - ys.min()) * 0.05
    y_lim = (ys.min() - y_pad, ys.max() + y_pad)

    if boundary_fn is not None:
        n = config.BOUNDARY_RESOLUTION
        gx = np.geomspace(*x_lim, n) if log_x else np.linspace(*x_lim, n)
        gy = np.linspace(*y_lim, n)
        GX, GY = np.meshgrid(gx, gy)
        grid_labels = boundary_fn(np.column_stack([GX.ravel(), GY.ravel()]))
        codes = np.array([labels.index(lb) for lb in grid_labels]).reshape(GX.shape)
        ax.pcolormesh(GX, GY, codes, cmap=ListedColormap([colors[lb] for lb in labels]),
                      vmin=-0.5, vmax=len(labels) - 0.5, alpha=config.BOUNDARY_ALPHA,
                      shading="auto", zorder=0, rasterized=True)

    for lb in labels:
        sub = train[train[label_col] == lb]
        ax.scatter(sub[x_col], sub[y_col], s=config.POINT_SIZE * 0.8, color=colors[lb],
                   alpha=config.TRAIN_ALPHA, edgecolors="none", zorder=2)

    wrong = (pred[true_col] != pred["predicted_label"]) if true_col else pd.Series(False, index=pred.index)
    for lb in labels:
        sub = pred[pred["predicted_label"] == lb]
        ax.scatter(sub[x_col], sub[y_col], marker="*", s=config.TEST_MARKER_SIZE, color=colors[lb],
                   edgecolors=np.where(wrong[sub.index], "black", "white"),
                   linewidths=np.where(wrong[sub.index], 1.8, 0.7), zorder=4)

    if highlight is not None:
        point, neighbors = highlight
        px, py = point[x_col], point[y_col]
        for _, nb in neighbors.iterrows():
            ax.plot([px, nb[x_col]], [py, nb[y_col]], color="#222222", linewidth=1.1, zorder=5)
        ax.scatter(neighbors[x_col], neighbors[y_col], s=config.POINT_SIZE * 2.2,
                   facecolors="none", edgecolors="#222222", linewidths=1.3, zorder=5)
        ax.scatter([px], [py], s=config.TEST_MARKER_SIZE * 2.2, facecolors="none",
                   edgecolors="#222222", linewidths=1.5, zorder=5)
        # 밀집 구역에서도 보이도록 주석은 그래프 중앙 쪽으로 멀리 빼고 화살표로 연결
        x_mid = np.sqrt(x_lim[0] * x_lim[1]) if log_x else np.mean(x_lim)
        dx = 60 if px < x_mid else -60
        dy = 60 if py < np.mean(y_lim) else -60
        ax.annotate(f"test #{point.name}\n→ {point['predicted_label']} ({point['vote']})",
                    (px, py), xytext=(dx + 40 * np.sign(dx), dy), textcoords="offset points", fontsize=8,
                    ha="left" if dx > 0 else "right",
                    arrowprops=dict(arrowstyle="->", color="#222222", lw=0.9),
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#999999", alpha=0.95), zorder=6)

    _draw_thresholds(ax, thresholds, x_col, y_col)
    ax.set_xlim(x_lim)
    ax.set_ylim(y_lim)
    ax.set_xlabel(x_col + (" (log scale)" if log_x else ""))
    ax.set_ylabel(y_col)
    ax.set_title(title or f"KNN prediction: {len(pred)} test rows on {len(train)} fixed training rows")
    ax.grid(True, alpha=0.25)

    handles = [Line2D([], [], marker="o", linestyle="", color=colors[lb], label=lb) for lb in labels]
    handles += [
        Line2D([], [], marker="o", linestyle="", color="#888888", alpha=config.TRAIN_ALPHA * 2,
               label="training point (faded)"),
        Line2D([], [], marker="*", linestyle="", color="#888888", markeredgecolor="white",
               markersize=14, label="test point (predicted color)"),
    ]
    if true_col:
        handles.append(Line2D([], [], marker="*", linestyle="", color="#888888", markeredgecolor="black",
                              markeredgewidth=1.8, markersize=14, label=f"misclassified (n={int(wrong.sum())})"))
    if highlight is not None:
        handles.append(Line2D([], [], color="#222222", linewidth=0.9, marker="o", markerfacecolor="none",
                              label=f"k nearest neighbors of #{highlight[0].name}"))
    handles.append(Line2D([], [], color=config.THRESHOLD_LINE_COLOR, linestyle="--", label="fixed threshold"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    _finish(fig, save_path, show)
    return fig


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
    rng = np.random.default_rng(jitter_seed)
    x = df["sep_x"].to_numpy(float)
    x = x + np.sign(x) * rng.uniform(0, m / 4, size=len(x))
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


def plot_cost_service(
    points: pd.DataFrame,
    colors: dict[str, str],
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """방식별 비용–서비스 곡선: x = 시험기간 평균 fill rate, y = 총비용, 점 라벨 = 목표 fill rate.

    points 컬럼: method, target_fill, mean_fill_rate, total_cost.
    """
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for i, (method, g) in enumerate(points.groupby("method", sort=False)):
        g = g.sort_values("target_fill")
        ax.plot(g["mean_fill_rate"], g["total_cost"] / 1e6, marker="o", linewidth=1.8, markersize=6,
                color=colors.get(method, "#888888"), label=method, zorder=3)
        # 곡선이 가까이 붙는 경우가 많아 첫 방식의 라벨은 왼쪽 위, 나머지는 오른쪽 아래에 둔다
        offset, ha = ((-6, 5), "right") if i == 0 else ((6, -11), "left")
        for _, r in g.iterrows():
            ax.annotate(f"{r['target_fill']:.2f}", (r["mean_fill_rate"], r["total_cost"] / 1e6),
                        xytext=offset, textcoords="offset points", fontsize=7.5, ha=ha,
                        color=colors.get(method, "#555555"))
    ax.set_xlabel("mean fill rate in test period (2024)")
    ax.set_ylabel("total cost in test period, millions (same currency as unit_cost)")
    ax.set_title(title or "Cost–service curve by method")
    ax.grid(True, alpha=0.25, zorder=0)
    ax.legend(title="method  (point label = target fill)", loc="upper left", frameon=False)
    _finish(fig, save_path, show)
    return fig


def plot_k_curve(
    curve: pd.DataFrame,
    best: int,
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
    show: bool = True,
) -> plt.Figure:
    """k별 정확도 선 그래프. 최적 k를 강조한다."""
    fig, ax = plt.subplots(figsize=(9, 5))
    acc = curve["accuracy"] * 100
    ax.plot(curve["k"], acc, marker="o", color="#0072B2", linewidth=1.8, zorder=2)
    for k, a in zip(curve["k"], acc):
        ax.annotate(f"{a:.1f}", (k, a), xytext=(0, 7), textcoords="offset points",
                    ha="center", fontsize=8, color="#444444")
    best_acc = float(acc[curve["k"] == best].iloc[0])
    ax.scatter([best], [best_acc], s=220, facecolors="none", edgecolors="#D55E00", linewidths=2, zorder=3)
    ax.annotate(f"best k = {best}", (best, best_acc), xytext=(0, -22), textcoords="offset points",
                ha="center", fontsize=10, color="#D55E00", fontweight="bold")
    ax.set_xticks(curve["k"])
    ax.set_xlabel("k (number of neighbors)")
    ax.set_ylabel("test accuracy (%)")
    lo = max(0.0, acc.min() - 5)
    ax.set_ylim(lo, min(100.0, acc.max() + 4) if acc.max() < 100 else 102)
    ax.set_title(title or "Test accuracy by k")
    ax.grid(True, alpha=0.25)
    _finish(fig, save_path, show)
    return fig
