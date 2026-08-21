# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""Phase 2 부가 진단: 순위학습(아이디어 ②) 예측 순위가 실제 비용 순위와
얼마나 가까운지, 특히 극단값 문항(dev-0678, train-1754 등)에서 기존 릿지
회귀보다 안정적인지 확인한다. Spearman 순위상관 + 상위 5% 재현율을 릿지와
나란히 비교. 진단 전용 -- artifact/코드 변경 없음.

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\diag_rank_extreme_values.py \
    --artifact build/our-router/phase2-rank-retest/artifact.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notes" / "analysis"))
import train_our_router as tor  # noqa: E402

from ossp_router import our_router  # noqa: E402
from ossp_router.protocol import MODEL_IDS, load_bundled_policy, load_input, load_outcomes  # noqa: E402

KNOWN_EXTREMES = {
    "train-1754": "axk1-think",  # 21,275 토큰, B5 진단에서 발견한 폭주 사례
    "dev-0678": "ax31",          # 33,459 토큰, 오답으로 폭주
}


def episode_cost(outcome, policy) -> float:
    rates = policy.models[outcome.model_id]
    unit = float(policy.token_unit)
    return (
        float(rates.fixed_cost)
        + outcome.input_tokens * float(rates.input_token_rate) / unit
        + outcome.output_tokens * float(rates.output_token_rate) / unit
    )


def rank_of(values: List[float]) -> List[float]:
    """1위(가장 큰 값)가 낮은 순위 번호를 갖도록 하는 표준 순위(동점은 평균순위)."""
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        average_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average_rank
        i = j + 1
    return ranks


def spearman(a: List[float], b: List[float]) -> float:
    ra, rb = rank_of(a), rank_of(b)
    n = len(a)
    mean_a = sum(ra) / n
    mean_b = sum(rb) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ra, rb))
    var_a = sum((x - mean_a) ** 2 for x in ra)
    var_b = sum((y - mean_b) ** 2 for y in rb)
    denom = (var_a * var_b) ** 0.5
    return cov / denom if denom > 0 else float("nan")


def top_k_recall(actual: List[float], predicted: List[float], fraction: float) -> float:
    n = len(actual)
    k = max(1, int(round(n * fraction)))
    actual_top = set(sorted(range(n), key=lambda i: actual[i], reverse=True)[:k])
    predicted_top = set(sorted(range(n), key=lambda i: predicted[i], reverse=True)[:k])
    return len(actual_top & predicted_top) / len(actual_top)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact", type=Path,
        default=ROOT / "build" / "our-router" / "phase2-rank-retest" / "artifact.json",
    )
    parser.add_argument(
        "--input", type=Path, default=ROOT / "data" / "train" / "inputs-base.json",
    )
    parser.add_argument(
        "--outcomes", type=Path, default=ROOT / "data" / "train" / "outcomes.json",
    )
    args = parser.parse_args()

    policy = load_bundled_policy()
    artifact = our_router.load_artifact(args.artifact)
    inputs = load_input(args.input)
    outcomes = load_outcomes(args.outcomes)
    outcome_index = {(o.episode_id, o.model_id): o for o in outcomes.outcomes}

    episode_ids = [ep.episode_id for ep in inputs.episodes]

    for model_id in MODEL_IDS:
        actual_costs, ridge_costs, rank_costs = [], [], []
        for episode in inputs.episodes:
            outcome = outcome_index[(episode.episode_id, model_id)]
            actual_costs.append(episode_cost(outcome, policy))
            _s, ridge_pred = our_router.predict_episode(episode, artifact, cost_prediction_mode="ridge_regression")
            ridge_costs.append(ridge_pred[model_id])
            rank_pred = our_router.predict_rank_scores(episode, artifact)
            rank_costs.append(rank_pred[model_id])

        rho_ridge = spearman(actual_costs, ridge_costs)
        rho_rank = spearman(actual_costs, rank_costs)
        recall5_ridge = top_k_recall(actual_costs, ridge_costs, 0.05)
        recall5_rank = top_k_recall(actual_costs, rank_costs, 0.05)

        print(f"=== {model_id} ===")
        print(f"  Spearman(실제비용, 릿지예측)      = {rho_ridge:.4f}")
        print(f"  Spearman(실제비용, 순위학습예측)   = {rho_rank:.4f}   (차이 {rho_rank - rho_ridge:+.4f})")
        print(f"  상위5% 재현율(릿지)                = {recall5_ridge:.4f}")
        print(f"  상위5% 재현율(순위학습)             = {recall5_rank:.4f}   (차이 {recall5_rank - recall5_ridge:+.4f})")

        # 개별 극단값 문항 위치 확인
        actual_ranks = rank_of(actual_costs)
        ridge_ranks = rank_of(ridge_costs)
        rank_ranks = rank_of(rank_costs)
        n = len(episode_ids)
        for eid, target_model in KNOWN_EXTREMES.items():
            if target_model != model_id or eid not in episode_ids:
                continue
            idx = episode_ids.index(eid)
            print(
                f"  [{eid}] 실제순위={actual_ranks[idx]:.0f}/{n} (상위 {100*actual_ranks[idx]/n:.2f}%)  "
                f"릿지예측순위={ridge_ranks[idx]:.0f}/{n} (상위 {100*ridge_ranks[idx]/n:.2f}%)  "
                f"순위학습예측순위={rank_ranks[idx]:.0f}/{n} (상위 {100*rank_ranks[idx]/n:.2f}%)"
            )
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
