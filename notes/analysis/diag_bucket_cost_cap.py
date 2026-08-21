# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""Stage C 문항당 비용 상한(cap) 도입 실효성 진단 (진단 전용, 코드/artifact
변경 없음). 현재 프로덕션 정책(순위학습 채택본)의 실제 승격 결과를 대상으로:

  1) 승격 문항의 "예측비용 / 등급 총예산" 비율 분포 (median/p90/p95/max)
  2) 실제 비용오차비율(real/predicted) 상위5% 문항이 예산비중 기준으로도
     상위에 있는지 (예측비용이 큰 문항이 실제로도 더 자주 터지는가)
  3) cap 후보(0.3%/0.5%/1.0%) 적용 시 등급별 제외 문항 수와 그 문항들의
     실제 비용오차비율 중앙값
  4) dev-0678, train-1754가 각 cap 기준에서 걸러지는지

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\diag_bucket_cost_cap.py --input data/train/inputs-base.json --outcomes data/train/outcomes.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notes" / "analysis"))

from ossp_router import our_router  # noqa: E402
from ossp_router.protocol import TIERS, load_bundled_policy, load_input, load_outcomes  # noqa: E402

CAP_FRACTIONS = (0.003, 0.005, 0.01)
KNOWN_EXTREMES = {"train-1754": "axk1-think", "dev-0678": "ax31"}


def episode_cost(outcome, policy) -> float:
    rates = policy.models[outcome.model_id]
    unit = float(policy.token_unit)
    return (
        float(rates.fixed_cost)
        + outcome.input_tokens * float(rates.input_token_rate) / unit
        + outcome.output_tokens * float(rates.output_token_rate) / unit
    )


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return float("nan")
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

    predictions = {
        ep.episode_id: our_router.predict_episode(ep, artifact, cost_prediction_mode="ridge_regression")
        for ep in inputs.episodes
    }
    light_id = policy.light_model_id
    light_total = sum(
        episode_cost(outcome_index[(ep.episode_id, light_id)], policy) for ep in inputs.episodes
    )

    for tier in TIERS:
        plan = our_router.make_submission(inputs, policy, artifact, tier)
        model_by_id = {d.episode_id: d.model_id for d in plan.submission.decisions}
        multiplier = float(policy.tiers[tier].budget_multiplier)
        tier_budget = light_total * multiplier

        upgraded = [
            (ep.episode_id, model_by_id[ep.episode_id])
            for ep in inputs.episodes
            if model_by_id[ep.episode_id] != light_id
        ]
        print(f"{'=' * 70}\n등급: {tier} (총예산={tier_budget:.4f} credits, 승격 문항 {len(upgraded)}개)\n{'=' * 70}")
        if not upgraded:
            print("  승격된 문항 없음\n")
            continue

        # 1) 예산 비중 분포
        budget_shares: Dict[str, float] = {}
        error_ratios: Dict[str, float] = {}
        for eid, model_id in upgraded:
            predicted_cost = predictions[eid][1][model_id]
            budget_shares[eid] = predicted_cost / tier_budget
            real_cost = episode_cost(outcome_index[(eid, model_id)], policy)
            error_ratios[eid] = real_cost / max(1e-12, predicted_cost)

        share_values = list(budget_shares.values())
        print(f"  [1] 예산비중(예측비용/총예산) 분포: median={percentile(share_values,50):.5f} "
              f"p90={percentile(share_values,90):.5f} p95={percentile(share_values,95):.5f} "
              f"max={max(share_values):.5f}")

        # 2) 비용오차비율 상위5% <-> 예산비중 상위5% 겹침
        n = len(upgraded)
        k = max(1, round(n * 0.05))
        top_error_ids = set(sorted(error_ratios, key=lambda e: error_ratios[e], reverse=True)[:k])
        top_share_ids = set(sorted(budget_shares, key=lambda e: budget_shares[e], reverse=True)[:k])
        overlap = len(top_error_ids & top_share_ids)
        print(f"  [2] 비용오차비율 상위5%(n={k}) 중 예산비중 상위5%에도 속한 문항: "
              f"{overlap}/{k} ({100*overlap/k:.1f}%)")
        # 순위상관 참고
        rank_error = {eid: r for r, eid in enumerate(sorted(error_ratios, key=lambda e: error_ratios[e]))}
        rank_share = {eid: r for r, eid in enumerate(sorted(budget_shares, key=lambda e: budget_shares[e]))}
        mean_e = sum(rank_error.values()) / n
        mean_s = sum(rank_share.values()) / n
        cov = sum((rank_error[e] - mean_e) * (rank_share[e] - mean_s) for e in rank_error)
        var_e = sum((rank_error[e] - mean_e) ** 2 for e in rank_error)
        var_s = sum((rank_share[e] - mean_s) ** 2 for e in rank_error)
        spearman = cov / ((var_e * var_s) ** 0.5) if var_e > 0 and var_s > 0 else float("nan")
        print(f"       Spearman(비용오차비율, 예산비중) = {spearman:+.4f}")

        # 3) cap 후보별 제외 문항 수 + 제외 문항의 실제 비용오차비율 중앙값
        print(f"  [3] cap 후보 적용 시:")
        for frac in CAP_FRACTIONS:
            cap_value = tier_budget * frac
            excluded = [eid for eid, model_id in upgraded if predictions[eid][1][model_id] > cap_value]
            excluded_errors = [error_ratios[eid] for eid in excluded]
            med = percentile(excluded_errors, 50) if excluded_errors else float("nan")
            all_med = percentile(list(error_ratios.values()), 50)
            print(f"    cap={frac*100:.1f}%(={cap_value:.5f} credits): 제외 {len(excluded)}/{n}개  "
                  f"제외문항 실제비용오차비율 중앙값={med:.3f}  (전체 승격문항 중앙값={all_med:.3f})")

        # 4) 개별 극단값 문항
        for eid, target_model in KNOWN_EXTREMES.items():
            if eid not in budget_shares:
                continue
            model_id = model_by_id.get(eid)
            print(f"\n  [4] [{eid}] 이 등급에서 선택된 모델={model_id} (알려진 극단값 모델={target_model})")
            if model_id == light_id:
                print(f"       -> light로 선택되어 승격 대상 아님 (cap과 무관)")
                continue
            predicted_cost = predictions[eid][1][model_id]
            share = budget_shares[eid]
            err = error_ratios[eid]
            print(f"       예측비용={predicted_cost:.5f}  예산비중={share*100:.3f}%  실제비용오차비율={err:.3f}")
            for frac in CAP_FRACTIONS:
                cap_value = tier_budget * frac
                blocked = predicted_cost > cap_value
                print(f"       cap={frac*100:.1f}%: {'차단됨' if blocked else '통과(차단 안 됨)'}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
