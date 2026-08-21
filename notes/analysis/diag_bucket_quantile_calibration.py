# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""2-a 단계: 재학습/채점 없이, diag_bucket_classification.py와 동일한 OOF
버킷 분류(릿지 기반 one-vs-rest, 5-fold)를 재사용해 버킷 수 5/8/10 각각에서
"문항별 예측 비용 분위수"(버킷 대표값 x 누적확률, our_router.py의
_bucket_quantile_log_cost와 동일한 방식)를 계산하고, 실제 비용과 비교한다.

  (a) 위험 누락률 = 실제 비용이 예측 분위수를 초과한 문항 비율 (낮을수록 안전)
  (b) 과대평가 정도 = median(예측분위수 / 실제비용) (1에 가까울수록 낭비 없음)

진단 전용 -- artifact/코드 변경 없음.

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\diag_bucket_quantile_calibration.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notes" / "analysis"))
import train_our_router as tor  # noqa: E402

import numpy as np  # noqa: E402

from ossp_router import our_router  # noqa: E402
from ossp_router.protocol import MODEL_IDS, load_bundled_policy, load_input, load_outcomes  # noqa: E402

BUCKET_COUNTS = (5, 8, 10)
FOLDS = 5
ALPHA = 100.0


def quantile_bucket_boundaries(values: np.ndarray, n_buckets: int) -> np.ndarray:
    qs = np.linspace(0.0, 1.0, n_buckets + 1)[1:-1]
    return np.quantile(values, qs)


def assign_buckets(values: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    return np.searchsorted(boundaries, values, side="right")


def main() -> int:
    tor._require_numpy()
    policy = load_bundled_policy()
    inputs = load_input(ROOT / "data" / "train" / "inputs-base.json")
    outcomes = load_outcomes(ROOT / "data" / "train" / "outcomes.json")

    matrix, targets = tor._training_matrix(inputs, outcomes, policy, tor.our_router.DEFAULT_HASH_BINS)
    model_count = len(MODEL_IDS)

    header = f"{'model':<14}{'buckets':>8}{'위험누락률':>12}{'과대평가(median)':>18}{'과대평가(mean)':>16}"
    print(header)
    print("-" * len(header))

    summary = {}
    for model_index, model_id in enumerate(MODEL_IDS):
        log_cost_column = model_count + model_index
        true_log_cost = targets[:, log_cost_column]
        real_cost = np.exp(true_log_cost)
        tau = tor.QUANTILE_TAU[model_id]

        for n_buckets in BUCKET_COUNTS:
            boundaries = quantile_bucket_boundaries(true_log_cost, n_buckets)
            true_labels = assign_buckets(true_log_cost, boundaries)

            one_hot = np.zeros((len(true_labels), n_buckets), dtype=np.float64)
            one_hot[np.arange(len(true_labels)), true_labels] = 1.0
            oof_logits = tor._oof_predictions(matrix, one_hot, folds=FOLDS, alpha=ALPHA)

            predicted_quantile_cost = np.empty(len(true_labels), dtype=np.float64)
            for i in range(len(true_labels)):
                probs = our_router._softmax(tuple(oof_logits[i]))
                cumulative = 0.0
                chosen_index = len(probs) - 1
                for index, p in enumerate(probs):
                    cumulative += p
                    if cumulative >= tau:
                        chosen_index = index
                        break
                log_cost_estimate = our_router._bucket_representative_log_cost(chosen_index, tuple(boundaries))
                predicted_quantile_cost[i] = np.exp(log_cost_estimate)

            risk_miss_rate = float(np.mean(real_cost > predicted_quantile_cost))
            ratio = predicted_quantile_cost / real_cost
            over_median = float(np.median(ratio))
            over_mean = float(np.mean(ratio))

            summary[(model_id, n_buckets)] = {
                "risk_miss_rate": risk_miss_rate,
                "over_median": over_median,
                "over_mean": over_mean,
            }
            print(f"{model_id:<14}{n_buckets:>8}{risk_miss_rate:>12.4f}{over_median:>18.4f}{over_mean:>16.4f}")
        print()

    print("=== 모델 평균 (단순 산술평균, 참고용) ===")
    print(f"{'buckets':>8}{'위험누락률(평균)':>18}{'과대평가median(평균)':>20}")
    for n_buckets in BUCKET_COUNTS:
        rows = [summary[(m, n_buckets)] for m in MODEL_IDS]
        avg_risk = sum(r["risk_miss_rate"] for r in rows) / len(rows)
        avg_over = sum(r["over_median"] for r in rows) / len(rows)
        print(f"{n_buckets:>8}{avg_risk:>18.4f}{avg_over:>20.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
