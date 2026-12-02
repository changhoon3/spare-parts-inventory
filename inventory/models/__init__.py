"""3단계 모델 레지스트리. 모델마다 파일 하나 (META·compute·Policy 클래스), 파일 이름 = 모델 id(소문자).

그룹 ↔ 모델 연결은 config.INV_GROUPS에만 둔다 (META에는 그룹 정보를 넣지 않음).
"""

from types import ModuleType

from inventory.models import base_stock, eoq, safety_base_stock, ss

_MODULES: tuple[ModuleType, ...] = (safety_base_stock, ss, base_stock, eoq)
# 시뮬레이터 정책 이름(= 모델 id) → 클래스
POLICY_CLASSES = {"SafetyBaseStock": safety_base_stock.SafetyBaseStock, "sS": ss.sS, "BaseStock": base_stock.BaseStock, "EOQ": eoq.EOQ}
MODEL_REGISTRY: dict[str, ModuleType] = {m.META["id"]: m for m in _MODULES}


def get_model(name: str) -> ModuleType:
    """모델 id로 모듈(META, compute, Policy 클래스)을 찾는다."""
    if name not in MODEL_REGISTRY:
        raise KeyError(f"알 수 없는 모델: {name} (가능: {list(MODEL_REGISTRY)})")
    return MODEL_REGISTRY[name]


def list_models() -> list[dict]:
    """모든 모델의 META 목록 (웹 화면 모델 설명용)."""
    return [m.META for m in _MODULES]
