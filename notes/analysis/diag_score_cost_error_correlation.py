# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""가설 검증(진단 전용, 코드/artifact 변경 없음): "모델이 문제를 못 풀 것
같은 문항일수록 비용이 폭주한다" -- 즉 score가 낮을수록(실패할수록)
실제비용/예측비용 비율(과소예측 정도)이 커지는지 확인한다.

현재 프로덕션 artifact(순위학습 채택본, ridge_regression 절대비용 예측 기준)
로 Train 전체를 검사.

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\diag_score_cost_error_correlation.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notes" / "analysis"))

from ossp_router import our_router  # noqa: E402
from ossp_router.protocol import MODEL_IDS, load_bundled_policy, load_input, load_outcomes  # noqa: E402

KNOWN_EXTREMES = [
    ("train-1754", "axk1-think", "data/train"),
    ("dev-0678", "ax31", "data/dev"),
]


def episode_cost(outcome, policy) -> float:
    rates = policy.models[outcome.model_id]
    unit = float(policy.token_unit)
    return (
        float(rates.fixed_cost)
        + outcome.input_tokens * float(rates.input_token_rate) / unit
        + outcome.output_tokens * float(rates.output_token_rate) / unit
    )


def rank_of(values: List[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i], reverse=False)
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


def pearson(a: List[float], b: List[float]) -> float:
    n = len(a)
    mean_a, mean_b = sum(a) / n, sum(b) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    var_a = sum((x - mean_a) ** 2 for x in a)
    var_b = sum((y - mean_b) ** 2 for y in b)
    denom = (var_a * var_b) ** 0.5
    return cov / denom if denom > 0 else float("nan")


def spearman(a: List[float], b: List[float]) -> float:
    return pearson(rank_of(a), rank_of(b))


def percentile(values: List[float], pct: float) -> float:
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lower, upper = int(k), min(int(k) + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (k - lower)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train" / "inputs-base.json")
    parser.add_argument("--outcomes", type=Path, default=ROOT / "data" / "train" / "outcomes.json")
    args = parser.parse_args()

    policy = load_bundled_policy()
    artifact = our_router.load_artifact(ROOT / "build" / "our-router" / "artifact.json")
    inputs = load_input(args.input)
    outcomes = load_outcomes(args.outcomes)
    outcome_index = {(o.episode_id, o.model_id): o for o in outcomes.outcomes}

    # 문항별 예측(ridge_regression 절대비용 기준 -- 현재 프로덕션이 예산 계산에 실제 쓰는 값)
    predictions = {
        ep.episode_id: our_router.predict_episode(ep, artifact, cost_prediction_mode="ridge_regression")
        for ep in inputs.episodes
    }

    for model_id in MODEL_IDS:
        scores: List[float] = []
        error_ratios: List[float] = []
        episode_ids: List[str] = []
        for episode in inputs.episodes:
            outcome = outcome_index[(episode.episode_id, model_id)]
            real_cost = episode_cost(outcome, policy)
            predicted_cost = predictions[episode.episode_id][1][model_id]
            scores.append(float(outcome.score))
            error_ratios.append(real_cost / max(1e-12, predicted_cost))
            episode_ids.append(episode.episode_id)

        print(f"{'=' * 70}\n모델: {model_id} (n={len(scores)})\n{'=' * 70}")

        # 2) 상관관계
        rho_pearson = pearson(scores, error_ratios)
        rho_spearman = spearman(scores, error_ratios)
        print(f"  Pearson(score, 비용오차비율)  = {rho_pearson:+.4f}")
        print(f"  Spearman(score, 비용오차비율) = {rho_spearman:+.4f}")
        print("  (가설이 맞다면 음의 상관: score가 낮을수록 비용오차비율이 커야 함)")

        # 3) score 구간별 표
        buckets: Dict[float, List[float]] = {0.0: [], 0.25: [], 0.5: [], 0.75: [], 1.0: []}
        other_scores: Dict[float, List[float]] = {}
        for s, r in zip(scores, error_ratios):
            if s in buckets:
                buckets[s].append(r)
            else:
                other_scores.setdefault(s, []).append(r)

        print(f"\n  {'score':>8}{'n':>8}{'median':>12}{'p95':>12}")
        for s in (0.0, 0.25, 0.5, 0.75, 1.0):
            vals = buckets[s]
            if not vals:
                print(f"  {s:>8.2f}{0:>8}{'N/A':>12}{'N/A':>12}")
                continue
            med = percentile(vals, 50.0)
            p95 = percentile(vals, 95.0)
            print(f"  {s:>8.2f}{len(vals):>8}{med:>12.4f}{p95:>12.4f}")
        if other_scores:
            print(f"  (참고: 0/0.25/0.5/0.75/1.0 외 다른 score 값 {sum(len(v) for v in other_scores.values())}건 존재: "
                  f"{sorted(other_scores.keys())[:10]})")

        # 4) score=0 vs score=1 비교
        zero_vals = buckets[0.0]
        one_vals = buckets[1.0]
        if zero_vals and one_vals:
            zero_median = percentile(zero_vals, 50.0)
            one_median = percentile(one_vals, 50.0)
            zero_mean = sum(zero_vals) / len(zero_vals)
            one_mean = sum(one_vals) / len(one_vals)
            print(f"\n  score=0 (n={len(zero_vals)}): median={zero_median:.4f} mean={zero_mean:.4f}")
            print(f"  score=1 (n={len(one_vals)}): median={one_median:.4f} mean={one_mean:.4f}")
            print(f"  차이: median {zero_median - one_median:+.4f}배, mean {zero_mean - one_mean:+.4f}배")
            print(f"  -> score=0이 더 {'큼(가설 지지)' if zero_median > one_median else '작음(가설 반대)'}")

        # 5) 개별 극단값 문항 확인
        for eid, target_model, split_dir in KNOWN_EXTREMES:
            if target_model != model_id or eid not in episode_ids:
                continue
            idx = episode_ids.index(eid)
            print(f"\n  [{eid}] score={scores[idx]}  비용오차비율={error_ratios[idx]:.3f}  "
                  f"(전체 중앙값 {percentile(error_ratios, 50.0):.3f}, p95 {percentile(error_ratios, 95.0):.3f})")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
