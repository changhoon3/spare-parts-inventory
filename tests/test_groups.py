"""3단계 그룹 테스트: 키 → 모델 매핑, 이름 조회, validate_groups 오류, 하드코딩 검사."""

import copy
import re
from pathlib import Path

import pytest

import config
from inventory import groups

ROOT = Path(__file__).resolve().parents[1]


def test_key_to_model_mapping_and_order() -> None:
    assert {k: groups.group_model(k) for k in ("Q1", "Q2", "Q3", "Q4")} == {
        "Q2": "SafetyBaseStock", "Q1": "sS", "Q3": "BaseStock", "Q4": config.INV_GROUPS["Q4"]["model"]}
    assert groups.ordered_keys() == list(config.INV_GROUPS)
    assert groups.group_key("NoDemand") is None and groups.group_key(float("nan")) is None
    assert groups.group_columns(None) == {c: None for c in groups.COLUMNS}


def test_names_come_from_config() -> None:
    for k, g in config.INV_GROUPS.items():
        assert groups.group_label(k) == g["label"] and groups.group_code(k) == g["code"]
        assert groups.group_title(k) == (g["display_name"] or f"그룹 {g['label']}")
    groups.validate_groups()                        # 현재 설정은 유효


def _patched(monkeypatch: pytest.MonkeyPatch, mutate) -> None:
    g = copy.deepcopy(config.INV_GROUPS)
    mutate(g)
    monkeypatch.setattr(config, "INV_GROUPS", g)


@pytest.mark.parametrize("mutate,msg", [
    (lambda g: g["Q1"].update(label=g["Q2"]["label"]), "label"),
    (lambda g: g["Q1"].update(code=g["Q2"]["code"]), "code 중복"),
    (lambda g: g["Q1"].update(code="한글"), "code는"),
    (lambda g: g["Q1"].update(code="Upper"), "code는"),
    (lambda g: g["Q1"].update(model="NoSuchModel"), "model"),
    (lambda g: g.pop("Q4"), "키는"),
    (lambda g: g["Q3"].pop("display_name"), "필드 누락"),
    (lambda g: g["Q1"].update(color="red"), "color는"),
    (lambda g: g["Q1"].update(color="#12345"), "color는"),
    (lambda g: g["Q2"].update(description="  "), "description"),
    (lambda g: g["Q4"].pop("color"), "필드 누락"),
])
def test_validate_groups_errors(monkeypatch: pytest.MonkeyPatch, mutate, msg: str) -> None:
    _patched(monkeypatch, mutate)
    with pytest.raises(ValueError, match=msg):
        groups.validate_groups()


def test_display_name_overrides_title(monkeypatch: pytest.MonkeyPatch) -> None:
    _patched(monkeypatch, lambda g: g["Q2"].update(label="알파", code="alpha", display_name="고변동 저비용형"))
    groups.validate_groups()
    assert groups.group_title("Q2") == "고변동 저비용형" and groups.group_code("Q2") == "alpha"
    assert groups.group_columns("Q2") == {"policy_group": "알파", "policy_group_code": "alpha",
                                          "policy_group_name": "고변동 저비용형"}


def test_no_hardcoded_group_names_outside_config() -> None:
    """config.py 밖(inventory/, main.py, web_app.py)에 그룹 label/code를 따옴표로 쓰지 않는다."""
    values = {g[f] for g in config.INV_GROUPS.values() for f in ("label", "code")}
    pattern = re.compile("|".join(rf"(['\"]){re.escape(v)}\1" for v in sorted(values)))
    files = [*sorted((ROOT / "inventory").rglob("*.py")), ROOT / "main.py", ROOT / "web_app.py"]
    allowed: set[tuple[str, str]] = set()          # (파일, 줄) 예외 목록 — 현재 없음
    hits = []
    for f in files:
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line) and (f.name, line.strip()) not in allowed:
                hits.append(f"{f.relative_to(ROOT)}:{n}: {line.strip()}")
    assert hits == [], "하드코딩된 그룹 이름:\n" + "\n".join(hits)


def test_no_hardcoded_group_values_in_web_js() -> None:
    """web/*.js에는 그룹 값(label·code·display_name·color·description)을 쓰지 않는다 — 항상 API로 받는다."""
    values = {g[f] for g in config.INV_GROUPS.values() for f in ("label", "code", "display_name")} - {""}
    pattern = re.compile("|".join(rf"(['\"`]){re.escape(v)}\1" for v in sorted(values)))
    literals = {g[f] for g in config.INV_GROUPS.values() for f in ("color", "description")}
    files = sorted(p for p in (ROOT / "web").glob("*.js"))
    assert files, "web/*.js가 없습니다"
    hits = []
    for f in files:
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line) or any(v.lower() in line.lower() for v in literals):
                hits.append(f"{f.relative_to(ROOT)}:{n}: {line.strip()}")
    assert hits == [], "web/*.js에 하드코딩된 그룹 값:\n" + "\n".join(hits)
