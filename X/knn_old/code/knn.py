"""numpy로 직접 구현한 KNN 분류기.

흐름: 표준화 -> 거리 계산 -> 가까운 k개 선택 -> 가중치 -> 다수결 투표
각 단계를 독립 함수로 두어 중간 결과를 확인하거나 교체하기 쉽게 했다.
"""

from dataclasses import dataclass

import numpy as np

# 거리 행렬이 (질의 수 x 학습 수 x 특성 수)로 커지지 않도록 질의를 나눠 처리할 크기
_BATCH_SIZE = 2000


# 1) 표준화 ---------------------------------------------------------------
def fit_scaler(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """학습 데이터의 열별 평균·표준편차(ddof=0, sklearn StandardScaler와 동일)를 구한다."""
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0  # 값이 모두 같은 열은 나누지 않음
    return mean, std


def standardize(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """(X - mean) / std. 단위가 다른 축이 거리에 동등하게 기여하도록 맞춘다."""
    return (X - mean) / std


# 2) 거리 계산 -------------------------------------------------------------
def compute_distances(X_query: np.ndarray, X_train: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """모든 (질의, 학습) 쌍의 거리를 (n_query, n_train) 행렬로 반환한다."""
    diff = X_query[:, None, :] - X_train[None, :, :]  # 브로드캐스팅: (q, t, 특성)
    if metric == "euclidean":
        return np.sqrt((diff ** 2).sum(axis=2))       # 직선 거리
    if metric == "manhattan":
        return np.abs(diff).sum(axis=2)               # 축 방향 거리의 합
    raise ValueError(f"알 수 없는 거리 방식: {metric}")


# 3) 가장 가까운 k개 선택 ---------------------------------------------------
def find_k_nearest(dist: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """행마다 거리가 작은 순으로 k개 학습 인덱스와 그 거리를 반환한다.

    stable 정렬이므로 거리가 같으면 학습 데이터에서 앞 행이 먼저 선택된다.
    """
    idx = np.argsort(dist, axis=1, kind="stable")[:, :k]
    return idx, np.take_along_axis(dist, idx, axis=1)


# 4) 가중치 ----------------------------------------------------------------
def neighbor_weights(nn_dist: np.ndarray, weights: str = "uniform") -> np.ndarray:
    """이웃별 투표 가중치. uniform=1, distance=1/거리.

    distance 방식에서 거리가 0인 이웃이 있으면 그 이웃들만 1, 나머지는 0 (sklearn과 동일).
    """
    if weights == "uniform":
        return np.ones_like(nn_dist)
    if weights == "distance":
        with np.errstate(divide="ignore"):
            w = 1.0 / nn_dist
        zero_rows = (nn_dist == 0).any(axis=1)
        w[zero_rows] = (nn_dist[zero_rows] == 0).astype(float)
        return w
    raise ValueError(f"알 수 없는 가중치 방식: {weights}")


# 5) 다수결 투표 -----------------------------------------------------------
def vote(nn_codes: np.ndarray, w: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """가중 다수결로 그룹을 정한다.

    동점 규칙: 최고 득표 그룹이 여럿이면, 그중 '가장 가까운 이웃'이 속한 그룹을 고른다.
    (이웃은 거리순으로 정렬되어 있으므로 동점 그룹에 속한 첫 번째 이웃의 그룹)

    Returns:
        winner: 행별 승리 그룹 코드
        scores: 행별 그룹 득표 합계 (n_query, n_classes)
        is_tie: 동점 규칙이 사용되었는지 여부
    """
    rows = np.arange(len(nn_codes))[:, None]
    scores = np.zeros((len(nn_codes), n_classes))
    np.add.at(scores, (np.broadcast_to(rows, nn_codes.shape), nn_codes), w)  # 그룹별 득표 합산

    top = scores.max(axis=1, keepdims=True)
    tied = np.isclose(scores, top)                     # 최고 득표와 같은 그룹들
    is_tie = tied.sum(axis=1) > 1

    neighbor_in_tied = tied[rows, nn_codes]            # 각 이웃이 최고 득표 그룹 소속인가
    first = neighbor_in_tied.argmax(axis=1)            # 그런 이웃 중 가장 가까운 것
    winner = nn_codes[np.arange(len(nn_codes)), first]
    return winner, scores, is_tie


# 전체 파이프라인 ---------------------------------------------------------
@dataclass
class KNNResult:
    """knn_predict 결과. 모든 배열의 첫 축은 질의 행."""
    labels: np.ndarray        # 예측 그룹
    vote_count: np.ndarray    # 예측 그룹에 투표한 이웃 수
    vote_share: np.ndarray    # 예측 그룹의 가중 득표 비율 (uniform이면 vote_count / k)
    is_tie: np.ndarray        # 동점 규칙 사용 여부
    nn_idx: np.ndarray        # 이웃 학습 인덱스 (n_query, k), 가까운 순
    nn_dist: np.ndarray       # 이웃 거리 (표준화 공간)


def knn_predict(
    X_train_s: np.ndarray,
    y_train: np.ndarray,
    X_query_s: np.ndarray,
    k: int,
    metric: str = "euclidean",
    weights: str = "uniform",
) -> KNNResult:
    """표준화된 학습/질의 데이터로 KNN 예측을 수행한다."""
    if not 1 <= k <= len(X_train_s):
        raise ValueError(f"k는 1 이상 학습 데이터 수({len(X_train_s)}) 이하여야 합니다: {k}")
    classes, y_codes = np.unique(y_train, return_inverse=True)

    idx_parts, dist_parts = [], []
    for start in range(0, len(X_query_s), _BATCH_SIZE):
        dist = compute_distances(X_query_s[start:start + _BATCH_SIZE], X_train_s, metric)
        idx, d = find_k_nearest(dist, k)
        idx_parts.append(idx)
        dist_parts.append(d)
    nn_idx = np.vstack(idx_parts) if idx_parts else np.empty((0, k), dtype=int)
    nn_dist = np.vstack(dist_parts) if dist_parts else np.empty((0, k))

    nn_codes = y_codes[nn_idx]
    w = neighbor_weights(nn_dist, weights)
    winner, scores, is_tie = vote(nn_codes, w, len(classes))

    rows = np.arange(len(winner))
    return KNNResult(
        labels=classes[winner],
        vote_count=(nn_codes == winner[:, None]).sum(axis=1),
        vote_share=scores[rows, winner] / scores.sum(axis=1),
        is_tie=is_tie,
        nn_idx=nn_idx,
        nn_dist=nn_dist,
    )
