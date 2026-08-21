# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""1단계 사전 진단 (아이디어 ①: 버킷 분류 기반 비용 분포 예측).

코드/artifact 변경 없음 -- 진단 전용.

  1) Train 1,736문항의 모델별 실제 비용을 로그 스케일 분위수로 5/8/10 버킷 분할,
     경계값과 버킷별 문항 수 출력
  2) 기존 271차원 특징으로 릿지 기반 one-vs-rest 다항 분류 (5-fold OOF) 정확도 측정,
     최상위(폭주) 버킷 재현율 별도 보고
  3) 대조군: 현재 릿지 회귀의 log-cost OOF 예측을 동일 버킷 경계로 이산화했을 때의
     정확도/최상위 버킷 재현율

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\diag_bucket_classification.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notes" / "analysis"))
import train_our_router as tor  # noqa: E402

import numpy as np  # noqa: E402

from ossp_router.protocol import MODEL_IDS, load_bundled_policy, load_input, load_outcomes  # noqa: E402

BUCKET_COUNTS = (5, 8, 10)
FOLDS = 5
ALPHA = 100.0  # 기존 파이프라인이 채택한 alpha와 동일하게 맞춤


def quantile_bucket_boundaries(values: np.ndarray, n_buckets: int) -> np.ndarray:
    """등빈도(equal-frequency) 버킷 경계. 길이 n_buckets-1의 내부 경계 배열."""
    qs = np.linspace(0.0, 1.0, n_buckets + 1)[1:-1]
    return np.quantile(values, qs)


def assign_buckets(values: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    return np.searchsorted(boundaries, values, side="right")


def one_vs_rest_oof_predict(matrix: np.ndarray, bucket_labels: np.ndarray, n_buckets: int) -> np.ndarray:
    one_hot = np.zeros((len(bucket_labels), n_buckets), dtype=np.float64)
    one_hot[np.arange(len(bucket_labels)), bucket_labels] = 1.0
    oof_scores = tor._oof_predictions(matrix, one_hot, folds=FOLDS, alpha=ALPHA)
    return np.argmax(oof_scores, axis=1)


def top_bucket_recall(true_labels: np.ndarray, predicted_labels: np.ndarray, top_bucket: int) -> Tuple[float, int, int]:
    true_positive_mask = true_labels == top_bucket
    n_true = int(true_positive_mask.sum())
    if n_true == 0:
        return float("nan"), 0, 0
    n_correct = int(((predicted_labels == top_bucket) & true_positive_mask).sum())
    return n_correct / n_true, n_correct, n_true


def accuracy(true_labels: np.ndarray, predicted_labels: np.ndarray) -> float:
    return float((true_labels == predicted_labels).mean())


def main() -> int:
    tor._require_numpy()
    policy = load_bundled_policy()
    inputs = load_input(ROOT / "data" / "train" / "inputs-base.json")
    outcomes = load_outcomes(ROOT / "data" / "train" / "outcomes.json")

    matrix, targets = tor._training_matrix(inputs, outcomes, policy, tor.our_router.DEFAULT_HASH_BINS)
    print(f"특징 행렬: {matrix.shape[0]}문항 x {matrix.shape[1]}차원\n")

    # 기존 릿지 회귀의 log-cost OOF 예측 (대조군 원천) -- 전체 6열(score3+logcost3) 동시 회귀
    ridge_oof = tor._oof_predictions(matrix, targets, folds=FOLDS, alpha=ALPHA)
    model_count = len(MODEL_IDS)

    for model_index, model_id in enumerate(MODEL_IDS):
        log_cost_column = model_count + model_index
        true_log_cost = targets[:, log_cost_column]
        ridge_pred_log_cost = ridge_oof[:, log_cost_column]

        print(f"{'=' * 70}\n모델: {model_id}\n{'=' * 70}")
        for n_buckets in BUCKET_COUNTS:
            boundaries = quantile_bucket_boundaries(true_log_cost, n_buckets)
            true_labels = assign_buckets(true_log_cost, boundaries)
            top_bucket = n_buckets - 1

            counts = np.bincount(true_labels, minlength=n_buckets)
            boundary_costs = np.exp(boundaries)

            print(f"\n--- {n_buckets}분위 버킷 ---")
            print(f"  경계값(credits, 지수화): {[f'{v:.5f}' for v in boundary_costs]}")
            print(f"  버킷별 문항 수: {counts.tolist()}")

            # 1) 버킷 분류 (릿지 기반 one-vs-rest, 5-fold OOF)
            classifier_pred = one_vs_rest_oof_predict(matrix, true_labels, n_buckets)
            classifier_acc = accuracy(true_labels, classifier_pred)
            classifier_top_recall, c_correct, c_total = top_bucket_recall(true_labels, classifier_pred, top_bucket)

            # 2) 대조군: 기존 릿지 log-cost 회귀 예측을 동일 경계로 이산화
            ridge_pred_labels = assign_buckets(ridge_pred_log_cost, boundaries)
            ridge_acc = accuracy(true_labels, ridge_pred_labels)
            ridge_top_recall, r_correct, r_total = top_bucket_recall(true_labels, ridge_pred_labels, top_bucket)

            print(f"  [버킷분류] 전체 OOF 정확도={classifier_acc:.4f}  "
                  f"최상위버킷 재현율={classifier_top_recall:.4f} ({c_correct}/{c_total})")
            print(f"  [기존릿지회귀 이산화] 전체 OOF 정확도={ridge_acc:.4f}  "
                  f"최상위버킷 재현율={ridge_top_recall:.4f} ({r_correct}/{r_total})")
            diff = classifier_top_recall - ridge_top_recall
            print(f"  -> 최상위버킷 재현율 차이(분류-회귀) = {diff:+.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
