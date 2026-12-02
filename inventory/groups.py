"""정책 그룹 조회. 그룹 이름·코드·설명·모델은 config.INV_GROUPS 한 곳에서만 관리한다.

코드 안에서 그룹은 항상 키(사분면 Q1~Q4)로 구분하고, label/code/display_name은 출력할 때만 여기서 가져온다.
INV_GROUPS 딕셔너리 순서가 곧 표시 순서다.
"""

import re
from typing import Optional

import pandas as pd

import config

REQUIRED_KEYS = ("Q1", "Q2", "Q3", "Q4")
FIELDS = ("label", "code", "display_name", "model", "color", "description")
COLOR_PATTERN = re.compile(r"^#[0-9A-Fa-f]{6}$")
CODE_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
COLUMNS = ("policy_group", "policy_group_code", "policy_group_name")


def _groups() -> dict[str, dict[str, str]]:
    return config.INV_GROUPS          # 호출 시점에 읽어 monkeypatch·재설정이 바로 반영되게


def ordered_keys() -> list[str]:
    """표시 순서대로의 그룹 키."""
    return list(_groups())


def group_key(quadrant: object) -> Optional[str]:
    """사분면 값 → 그룹 키. NoDemand 등 사분면이 없으면 None."""
    return quadrant if isinstance(quadrant, str) and quadrant in _groups() else None


def group_label(key: str) -> str:
    return _groups()[key]["label"]


def group_code(key: str) -> str:
    return _groups()[key]["code"]


def group_title(key: str) -> str:
    """설명형 이름. display_name이 비어 있으면 '그룹 {label}'."""
    g = _groups()[key]
    return g["display_name"] or f"그룹 {g['label']}"


def group_model(key: str) -> str:
    return _groups()[key]["model"]


def group_color(key: str) -> str:
    return _groups()[key]["color"]


def group_columns(key: Optional[str]) -> dict[str, Optional[str]]:
    """출력용 그룹 이름 컬럼 3개 (키가 없으면 모두 None)."""
    if key is None:
        return {c: None for c in COLUMNS}
    return {"policy_group": group_label(key), "policy_group_code": group_code(key),
            "policy_group_name": group_title(key)}


def apply_group_columns(df: pd.DataFrame, key_col: str = "quadrant") -> pd.DataFrame:
    """df의 키 컬럼으로 그룹 이름 컬럼 3개를 (다시) 채운 복사본."""
    out = df.copy()
    cols = [group_columns(group_key(q)) for q in out[key_col]]
    for c in COLUMNS:
        out[c] = [row[c] for row in cols]
    return out


def groups_snapshot() -> list[dict[str, str]]:
    """그 시점의 INV_GROUPS 내용 (표시 순서, title 포함) — 결과 meta·JSON용."""
    return [{"key": k, **{f: _groups()[k][f] for f in FIELDS}, "title": group_title(k)} for k in ordered_keys()]


def validate_groups() -> None:
    """INV_GROUPS 검사: 키가 정확히 Q1~Q4, 필드 존재, label·code 중복 없음, code 형식, model이 레지스트리에 있음,
    color는 #RRGGBB, description은 비어 있지 않음."""
    from inventory.models import MODEL_REGISTRY

    groups = _groups()
    errors = []
    if sorted(groups) != list(REQUIRED_KEYS):
        errors.append(f"키는 정확히 {list(REQUIRED_KEYS)}여야 합니다 (현재 {sorted(groups)})")
    for k, g in groups.items():
        missing = [f for f in FIELDS if f not in g]
        if missing:
            errors.append(f"{k}: 필드 누락 {missing}")
    if errors:
        raise ValueError("INV_GROUPS 오류: " + "; ".join(errors))
    labels = [g["label"] for g in groups.values()]
    codes = [g["code"] for g in groups.values()]
    if any(not lb for lb in labels) or len(set(labels)) != len(labels):
        errors.append(f"label은 비어 있지 않고 중복이 없어야 합니다: {labels}")
    if len(set(codes)) != len(codes):
        errors.append(f"code 중복: {codes}")
    bad = [c for c in codes if not CODE_PATTERN.match(c)]
    if bad:
        errors.append(f"code는 영문 소문자로 시작하고 소문자·숫자·밑줄만 쓸 수 있습니다: {bad}")
    unknown = [g["model"] for g in groups.values() if g["model"] not in MODEL_REGISTRY]
    if unknown:
        errors.append(f"레지스트리에 없는 model: {unknown} (가능: {list(MODEL_REGISTRY)})")
    bad_color = [f"{k}={g['color']!r}" for k, g in groups.items() if not COLOR_PATTERN.match(str(g["color"]))]
    if bad_color:
        errors.append(f"color는 #RRGGBB 형식이어야 합니다 (예: #E69F00): {bad_color}")
    empty = [k for k, g in groups.items() if not str(g["description"] or "").strip()]
    if empty:
        errors.append(f"description이 비어 있습니다: {empty}")
    if errors:
        raise ValueError("INV_GROUPS 오류: " + "; ".join(errors))
