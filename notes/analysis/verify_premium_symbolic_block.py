# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""1회성 검증: our_router.py의 Premium 전용 symbolic-math->axk1-think 차단
   로직 적용 후 재검증.

   기존 build/our-router/artifact.json을 그대로 사용 (재학습 없음). 추론
   로직(our_router.make_submission)만 바뀌었으므로 빠르게 확인 가능.

   1) Dev self-check: 새 로직으로 Dev 880문항(필터링 후) 채점, final_score /
      premium budget_ratio / near_budget 확인
   2) Train: 차단 전(old) vs 후(new) Premium 비교 -- quality/budget 손익
   3) B5(동시 극단값)를 새 Premium 선택으로 재계산

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\verify_premium_symbolic_block.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notes" / "analysis"))
import train_our_router  # noqa: E402  (동일 폴더 학습 스크립트의 outcomes 필터 재사용)

from ossp_router import heuristic, our_router  # noqa: E402
from ossp_router.protocol import (  # noqa: E402
    MODEL_IDS,
    TIERS,
    Decision,
    Submission,
    load_bundled_policy,
    load_input,
    load_outcomes,
)
from ossp_router.scoring import score_submissions  # noqa: E402


def episode_cost(outcome, policy) -> float:
    rates = policy.models[outcome.model_id]
    unit = float(policy.token_unit)
    return (
        float(rates.fixed_cost)
        + outcome.input_tokens * float(rates.input_token_rate) / unit
        + outcome.output_tokens * float(rates.output_token_rate) / unit
    )


def old_premium_selection(inputs, policy, artifact) -> Tuple[str, ...]:
    """symbolic-math 차단이 없던 기존 로직 그대로 재현 (비교용)."""
    predictions = [our_router.predict_episode(ep, artifact) for ep in inputs.episodes]
    scores = [p[0] for p in predictions]
    costs = [p[1] for p in predictions]
    multiplier = float(policy.tiers["premium"].budget_multiplier)
    safety = artifact.tier_safety_ratios["premium"]
    selected, _ratio = our_router.select_models(
        scores, costs, budget_multiplier=multiplier, safety_ratio=safety
    )
    selected, _ratio = our_router.fill_ax31_upgrades(
        selected, scores, costs,
        budget_multiplier=multiplier,
        safety_ratio=our_router.PREMIUM_AX31_FILL_SAFETY_RATIO,
    )
    return selected


def build_submission(inputs, policy, tier: str, selected) -> Submission:
    return Submission(
        schema_version=inputs.schema_version,
        challenge_id=inputs.challenge_id,
        policy_id=policy.policy_id,
        split=inputs.split,
        tier=tier,
        decisions=tuple(
            Decision(episode.episode_id, model_id)
            for episode, model_id in zip(inputs.episodes, selected)
        ),
    )


def main() -> int:
    policy = load_bundled_policy()
    artifact = our_router.load_artifact(ROOT / "build" / "our-router" / "artifact.json")

    # ------------------------------------------------------------------
    # 1) Dev self-check (새 로직)
    # ------------------------------------------------------------------
    dev_inputs = load_input(ROOT / "data" / "dev" / "inputs-base.json")
    dev_outcomes = load_outcomes(ROOT / "data" / "dev" / "outcomes.json")
    dev_outcomes_filtered = train_our_router._filter_outcomes_to_inputs(dev_inputs, dev_outcomes)

    dev_submissions = [
        our_router.make_submission(dev_inputs, policy, artifact, tier).submission
        for tier in TIERS
    ]
    dev_report = score_submissions(dev_inputs, dev_outcomes_filtered, dev_submissions, policy)

    print("=== 1) Dev self-check (symbolic-math->think 차단 적용 후) ===")
    print(f"  final_score = {dev_report['final_score']}")
    for tier in TIERS:
        t = dev_report["tiers"][tier]
        print(
            f"  tier={tier:<9} budget_ratio={t['budget_ratio']}  budget_passed={t['budget_passed']}  "
            f"near_budget={t['near_budget']}  tier_score={t['tier_score']}  model_counts={t['model_counts']}"
        )

    # ------------------------------------------------------------------
    # 2) Train: Premium 차단 전(old) vs 후(new) 비교
    # ------------------------------------------------------------------
    train_inputs = load_input(ROOT / "data" / "train" / "inputs-base.json")
    train_outcomes = load_outcomes(ROOT / "data" / "train" / "outcomes.json")
    train_outcomes_filtered = train_our_router._filter_outcomes_to_inputs(train_inputs, train_outcomes)

    fast_sub = our_router.make_submission(train_inputs, policy, artifact, "fast").submission
    balanced_sub = our_router.make_submission(train_inputs, policy, artifact, "balanced").submission
    new_premium_plan = our_router.make_submission(train_inputs, policy, artifact, "premium")
    new_premium_sub = new_premium_plan.submission

    old_selected = old_premium_selection(train_inputs, policy, artifact)
    old_premium_sub = build_submission(train_inputs, policy, "premium", old_selected)

    old_report = score_submissions(
        train_inputs, train_outcomes_filtered, [fast_sub, balanced_sub, old_premium_sub], policy
    )
    new_report = score_submissions(
        train_inputs, train_outcomes_filtered, [fast_sub, balanced_sub, new_premium_sub], policy
    )

    print("\n=== 2) Train Premium: 차단 전(old) vs 차단 후(new) ===")
    for label, report in (("old(무차단)", old_report), ("new(symbolic-math->think 차단)", new_report)):
        t = report["tiers"]["premium"]
        print(
            f"  {label:<32} quality_score={t['quality_score']}  tier_score={t['tier_score']}  "
            f"budget_ratio={t['budget_ratio']}  budget_passed={t['budget_passed']}  "
            f"model_counts={t['model_counts']}"
        )
    old_quality = float(old_report["tiers"]["premium"]["quality_score"])
    new_quality = float(new_report["tiers"]["premium"]["quality_score"])
    print(
        f"  -> Premium quality_score 변화: {old_quality:.6f} -> {new_quality:.6f} "
        f"(손실 {old_quality - new_quality:+.6f})"
    )
    old_final = float(old_report["final_score"])
    new_final = float(new_report["final_score"])
    print(
        f"  -> Train final_score(3개 tier 가중) 변화: {old_final:.6f} -> {new_final:.6f} "
        f"(손실 {old_final - new_final:+.6f})"
    )

    # ------------------------------------------------------------------
    # 3) B5(동시 극단값) 재계산 -- 새 Premium 선택 기준
    # ------------------------------------------------------------------
    print("\n=== 3) B5(동시 극단값) 재계산: old 선택 vs new(차단) 선택 ===")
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

    multiplier = float(policy.tiers["premium"].budget_multiplier)
    light_total = sum(
        episode_cost(outcome_index[(eid, policy.light_model_id)], policy) for eid in all_ids
    )

    for label, selected in (("old(무차단)", old_selected), ("new(차단)", new_premium_plan.submission.decisions)):
        if label == "new(차단)":
            model_by_id = {d.episode_id: d.model_id for d in selected}
            selected_models = [model_by_id[eid] for eid in all_ids]
        else:
            selected_models = list(selected)
        stressed_total = 0.0
        for eid, model_id in zip(all_ids, selected_models):
            if model_id == policy.light_model_id:
                stressed_total += episode_cost(outcome_index[(eid, model_id)], policy)
            else:
                stressed_total += predictions[eid][1][model_id] * global_worst_ratio[model_id]
        stressed_ratio = stressed_total / light_total
        print(
            f"  {label:<16} stressed_ratio={stressed_ratio:.4f}  "
            f"(한도 {multiplier:.4f}, {'PASS' if stressed_ratio <= multiplier else 'FAIL'})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
