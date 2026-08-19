# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""1회성 검증: our_router.py의 symbolic-math x axk1-think 중첩 서브 예산
   (_shrink_symbolic_think_subset)을 축소 계수 {0.4, 0.5, 0.6, 0.7}로 각각
   테스트하고, 순서 불변성(order-invariance)을 셔플 감사로 확인한다.

   재학습 없음 -- build/our-router/artifact.json 그대로 사용.

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\verify_nested_subbudget.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notes" / "analysis"))
import train_our_router  # noqa: E402  (outcomes 필터 재사용)

from ossp_router import our_router  # noqa: E402
from ossp_router.protocol import (  # noqa: E402
    TIERS,
    InputBatch,
    load_bundled_policy,
    load_input,
    load_outcomes,
)
from ossp_router.scoring import score_submissions  # noqa: E402

SHRINK_FACTORS = (0.4, 0.5, 0.6, 0.7)


def episode_cost(outcome, policy) -> float:
    rates = policy.models[outcome.model_id]
    unit = float(policy.token_unit)
    return (
        float(rates.fixed_cost)
        + outcome.input_tokens * float(rates.input_token_rate) / unit
        + outcome.output_tokens * float(rates.output_token_rate) / unit
    )


def score_split(inputs, outcomes_filtered, policy, artifact, shrink_factor):
    submissions = []
    for tier in TIERS:
        if tier == "premium":
            plan = our_router.make_submission(
                inputs, policy, artifact, tier,
                symbolic_think_shrink_factor=shrink_factor,
            )
        else:
            plan = our_router.make_submission(inputs, policy, artifact, tier)
        submissions.append(plan.submission)
    report = score_submissions(inputs, outcomes_filtered, submissions, policy)
    return report, submissions


def b5_premium_stressed_ratio(train_inputs, train_outcomes, policy, artifact, premium_submission) -> float:
    outcome_index = {(o.episode_id, o.model_id): o for o in train_outcomes.outcomes}
    all_ids = [ep.episode_id for ep in train_inputs.episodes]
    predictions = {
        ep.episode_id: our_router.predict_episode(ep, artifact) for ep in train_inputs.episodes
    }
    global_worst_ratio: Dict[str, float] = {}
    for model_id in ("ax31", "axk1-think"):
        observed = [
            episode_cost(outcome_index[(eid, model_id)], policy)
            / max(1e-12, predictions[eid][1][model_id])
            for eid in all_ids
        ]
        global_worst_ratio[model_id] = max(observed)

    model_by_id = {d.episode_id: d.model_id for d in premium_submission.decisions}
    light_total = sum(
        episode_cost(outcome_index[(eid, policy.light_model_id)], policy) for eid in all_ids
    )
    stressed_total = 0.0
    for eid in all_ids:
        model_id = model_by_id[eid]
        if model_id == policy.light_model_id:
            stressed_total += episode_cost(outcome_index[(eid, model_id)], policy)
        else:
            stressed_total += predictions[eid][1][model_id] * global_worst_ratio[model_id]
    return stressed_total / light_total


def main() -> int:
    policy = load_bundled_policy()
    artifact = our_router.load_artifact(ROOT / "build" / "our-router" / "artifact.json")

    dev_inputs = load_input(ROOT / "data" / "dev" / "inputs-base.json")
    dev_outcomes = load_outcomes(ROOT / "data" / "dev" / "outcomes.json")
    dev_outcomes_filtered = train_our_router._filter_outcomes_to_inputs(dev_inputs, dev_outcomes)

    train_inputs = load_input(ROOT / "data" / "train" / "inputs-base.json")
    train_outcomes = load_outcomes(ROOT / "data" / "train" / "outcomes.json")
    train_outcomes_filtered = train_our_router._filter_outcomes_to_inputs(train_inputs, train_outcomes)

    rows = []
    train_premium_subs = {}
    print("=== 축소 계수별 Dev / Train / B5 결과 ===")
    header = (
        f"{'shrink':>7} | {'Dev final':>10} {'Dev prem budget':>16} {'Dev near':>9} | "
        f"{'Train final':>12} {'Train prem quality':>19} | {'B5 stressed':>12}"
    )
    print(header)
    print("-" * len(header))
    for factor in SHRINK_FACTORS:
        dev_report, _dev_subs = score_split(dev_inputs, dev_outcomes_filtered, policy, artifact, factor)
        train_report, train_subs = score_split(train_inputs, train_outcomes_filtered, policy, artifact, factor)
        premium_sub = next(s for s in train_subs if s.tier == "premium")
        train_premium_subs[factor] = premium_sub
        b5 = b5_premium_stressed_ratio(train_inputs, train_outcomes, policy, artifact, premium_sub)

        dev_final = float(dev_report["final_score"])
        dev_prem = dev_report["tiers"]["premium"]
        train_final = float(train_report["final_score"])
        train_prem = train_report["tiers"]["premium"]

        rows.append({
            "factor": factor,
            "dev_final": dev_final,
            "dev_prem_budget_ratio": float(dev_prem["budget_ratio"]),
            "dev_prem_near_budget": dev_prem["near_budget"],
            "dev_prem_passed": dev_prem["budget_passed"],
            "train_final": train_final,
            "train_prem_quality": float(train_prem["quality_score"]),
            "train_prem_budget_ratio": float(train_prem["budget_ratio"]),
            "b5_stressed_ratio": b5,
        })
        print(
            f"{factor:>7.1f} | {dev_final:>10.6f} {float(dev_prem['budget_ratio']):>16.4f} "
            f"{str(dev_prem['near_budget']):>9} | {train_final:>12.6f} "
            f"{float(train_prem['quality_score']):>19.6f} | {b5:>12.4f}"
        )

    # 기준선(무차단, shrink 적용 안 함과 동치인 개념적 대조군)
    baseline_dev_final = 0.698444700461
    baseline_train_final = 0.707445276498
    baseline_train_prem_quality = 0.766129032258
    baseline_b5 = 39.2832

    print("\n=== 기준선 대비 손익 (B5 개선폭 대비 품질 손실) ===")
    best = None
    for r in rows:
        dev_loss = baseline_dev_final - r["dev_final"]
        train_loss = baseline_train_final - r["train_final"]
        train_prem_loss = baseline_train_prem_quality - r["train_prem_quality"]
        b5_improve = baseline_b5 - r["b5_stressed_ratio"]
        # 개선폭 대비 손실 비율 (작을수록 효율적) -- Train 최종점수 손실 기준
        efficiency = train_loss / b5_improve if b5_improve > 0 else float("inf")
        print(
            f"  shrink={r['factor']:.1f}  Dev손실={dev_loss:+.6f}  Train손실={train_loss:+.6f}  "
            f"Train Premium quality손실={train_prem_loss:+.6f}  B5 개선폭={b5_improve:+.4f}  "
            f"효율(Train손실/B5개선)={efficiency:.6f}"
        )
        if best is None or efficiency < best[1]:
            best = (r["factor"], efficiency)
    print(f"\n  -> 효율(손실/개선) 최솟값 지점: shrink={best[0]:.1f} (효율={best[1]:.6f}) -- 판정은 보류")

    # ------------------------------------------------------------------
    # 순서 불변성(order-invariance) 셔플 감사 -- shrink=0.5로 고정 테스트
    # ------------------------------------------------------------------
    print("\n=== 순서 불변성 셔플 감사 (shrink=0.5, Train 전체) ===")
    audit_factor = 0.5
    original_sub = train_premium_subs[audit_factor]
    original_by_id = {d.episode_id: d.model_id for d in original_sub.decisions}

    rng = random.Random(12345)
    shuffled_episodes = list(train_inputs.episodes)
    rng.shuffle(shuffled_episodes)
    shuffled_inputs = InputBatch(
        train_inputs.schema_version, train_inputs.challenge_id, train_inputs.split,
        tuple(shuffled_episodes),
    )
    shuffled_plan = our_router.make_submission(
        shuffled_inputs, policy, artifact, "premium",
        symbolic_think_shrink_factor=audit_factor,
    )
    shuffled_by_id = {d.episode_id: d.model_id for d in shuffled_plan.submission.decisions}

    mismatches = [
        eid for eid in original_by_id
        if original_by_id[eid] != shuffled_by_id.get(eid)
    ]
    total = len(original_by_id)
    print(f"  총 문항 수: {total}")
    print(f"  원래 순서 vs 셔플 순서 불일치 문항 수: {len(mismatches)}")
    if mismatches:
        print(f"  불일치 예시(최대 10개): {mismatches[:10]}")
        print("  -> 순서 불변성 위반 (FAIL)")
    else:
        print("  -> 100% 일치, 순서 불변성 확인 (PASS)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
