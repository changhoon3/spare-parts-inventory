# X — 지금 쓰지 않는 파일 보관함

2026-11-03 정리 때 옮긴 파일들입니다. 지우지 않았으니 필요하면 원래 위치로 되돌리면 됩니다.
이 폴더의 코드는 지금 프로젝트에서 import하지 않으며, 테스트(`pytest`)도 이 폴더를 보지 않습니다(`pytest.ini`).

| 폴더 | 내용 | 원래 위치 |
|---|---|---|
| `old_models/sq.py` | 가 그룹의 옛 모델 SQ (재고 ≤ s이면 EOQ만큼 주문). 2026-11-04 SafetyBaseStock으로 교체, 가 그룹에 다시 쓰지 않음 | `inventory/models/` |
| `knn_old/code/` | 처음 만든 KNN 4사분면 분류기: `knn.py`, `model_store.py`, `splitter.py`, `evaluation.py`, `data_loader.py`, `plotter.py`, `classifier.py`(원본, quadrant 분류 포함) | 루트 |
| `knn_old/model/`, `knn_old/output/`, `knn_old/parts_master.csv`, `knn_old/데이터 추가 방법.png` | KNN 고정 학습 데이터·결과·입력 | 루트 |
| `knn_old/results/` | `k_accuracy.csv`, `k_curve.png`, `knn_predict*.png`, `predictions.csv` | `results/` |
| `experiments/code/` | 재고 5단계(`evaluate_inv.py`), 6단계(`sensitivity.py`), 7단계(`knn_type.py`), stockpyl 계산 방식(`stockpyl_port.py`) | `inventory/`, `inventory/models/` |
| `experiments/tests/` | 위 코드의 테스트 | `tests/` |
| `experiments/results/` | `5_test`, `6_sensitivity`, `7_knn_type`, `8_plan_calibrated`, `8_plan_stockpyl`, `8_plan_stockpyl_calibrated` (이전 설정 결과) | `results/inventory/` |
| `docs/` | archify 흐름도 2개와 확인 캡처 (라 그룹 = PowerOfTwoEOQ였던 이전 설정 기준) | `docs/` |
| `web_runs/` | 웹 화면 검증 기록 (이전 설정 기록 포함) | `results/web_runs/` |

**되살릴 때 주의**: 코드가 정리되면서 `main.py`의 해당 모드, `config.py`의 KNN·민감도·stockpyl 상수, 모델의 stockpyl 분기가 빠졌습니다.
옮긴 코드를 다시 쓰려면 정리 전 코드(README '정리 기록')와 함께 되살려야 합니다.
