# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""3단계 검증 (아이디어 ① 버킷 분류): 버킷 수(5/8/10) x 비용예측 모드
(ridge_regression/bucket_classification) x premium 중첩 서브예산(on=0.5/off=1.0)
전 조합에 대해 Train/Dev self-check을 비교하고, 셔플 감사와 B2/B5 스트레스를
재실행한다. (B3/B4는 재학습이 필요해 별도 스크립트 verify_bucket_stress_refit.py로 분리)

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\verify_bucket_approach.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notes" / "analysis"))
import train_our_router as tor  # noqa: E402

from ossp_router import our_router  # noqa: E402
from ossp_router.protocol import (  # noqa: E402
    TIERS,
    InputBatch,
    load_bundled_policy,
    load_input,
    load_outcomes,
)
from ossp_router.scoring import score_submissions  # noqa: E402

ARTIFACT_PATHS = {
    10: ROOT / "build" / "our-router" / "bucket-experiment" / "10buckets" / "artifact.json",
    8: ROOT / "build" / "our-router" / "bucket-experiment" / "8buckets" / "artifact.json",
    5: ROOT / "build" / "our-router" / "bucket-experiment" / "5buckets" / "artifact.json",
}
CURRENT_BASELINE_ARTIFACT = ROOT / "build" / "our-router" / "artifact.json"
BASELINE_DEV_FINAL = "0.6883640553"
BASELINE_TRAIN_FINAL = "0.696702"


def episode_cost(outcome, policy) -> float:
    rates = policy.models[outcome.model_id]
    unit = float(policy.token_unit)
    return (
        float(rates.fixed_cost)
        + outcome.input_tokens * float(rates.input_token_rate) / unit
        + outcome.output_tokens * float(rates.output_token_rate) / unit
    )


def self_check(inputs, outcomes_filtered, policy, artifact, mode, shrink):
    submissions = []
    for tier in TIERS:
        if tier == "premium":
            plan = our_router.make_submission(
                inputs, policy, artifact, tier,
                symbolic_think_shrink_factor=shrink, cost_prediction_mode=mode,
            )
        else:
            plan = our_router.make_submission(inputs, policy, artifact, tier, cost_prediction_mode=mode)
        submissions.append(plan.submission)
    return score_submissions(inputs, outcomes_filtered, submissions, policy)


def main() -> int:
    policy = load_bundled_policy()
    train_inputs = load_input(ROOT / "data" / "train" / "inputs-base.json")
    train_outcomes = load_outcomes(ROOT / "data" / "train" / "outcomes.json")
    train_outcomes_f = tor._filter_outcomes_to_inputs(train_inputs, train_outcomes)
    dev_inputs = load_input(ROOT / "data" / "dev" / "inputs-base.json")
    dev_outcomes = load_outcomes(ROOT / "data" / "dev" / "outcomes.json")
    dev_outcomes_f = tor._filter_outcomes_to_inputs(dev_inputs, dev_outcomes)

    print("=== 현재 확정본 (기준선, ridge 전용, shrink=0.5) ===")
    baseline_artifact = our_router.load_artifact(CURRENT_BASELINE_ARTIFACT)
    baseline_train = self_check(train_inputs, train_outcomes_f, policy, baseline_artifact, "ridge_regression", 0.5)
    baseline_dev = self_check(dev_inputs, dev_outcomes_f, policy, baseline_artifact, "ridge_regression", 0.5)
    print(f"  Train final_score={baseline_train['final_score']}  Dev final_score={baseline_dev['final_score']}")
    print(f"  (기록된 기준선과 일치? Train {baseline_train['final_score'] == BASELINE_TRAIN_FINAL}, "
          f"Dev {baseline_dev['final_score'] == BASELINE_DEV_FINAL})\n")

    header = (
        f"{'buckets':>7} {'mode':>20} {'shrink':>7} | "
        f"{'Dev final':>10} {'Dev fast nb':>11} {'Dev bal nb':>10} {'Dev prem nb':>11} | "
        f"{'Train final':>11}"
    )
    print("=== 조합별 Train/Dev self-check ===")
    print(header)
    print("-" * len(header))

    rows: List[Dict[str, object]] = []
    artifacts_cache = {}
    for n_buckets, path in ARTIFACT_PATHS.items():
        artifacts_cache[n_buckets] = our_router.load_artifact(path)

    for n_buckets in (10, 8, 5):
        artifact = artifacts_cache[n_buckets]
        for mode in ("ridge_regression", "bucket_classification"):
            for shrink in (0.5, 1.0):
                train_report = self_check(train_inputs, train_outcomes_f, policy, artifact, mode, shrink)
                dev_report = self_check(dev_inputs, dev_outcomes_f, policy, artifact, mode, shrink)
                dt = dev_report["tiers"]
                row = {
                    "n_buckets": n_buckets, "mode": mode, "shrink": shrink,
                    "dev_final": dev_report["final_score"],
                    "train_final": train_report["final_score"],
                    "dev_fast_nb": dt["fast"]["near_budget"],
                    "dev_balanced_nb": dt["balanced"]["near_budget"],
                    "dev_premium_nb": dt["premium"]["near_budget"],
                    "dev_premium_budget_ratio": dt["premium"]["budget_ratio"],
                    "dev_premium_passed": dt["premium"]["budget_passed"],
                    "train_report": train_report,
                    "dev_report": dev_report,
                }
                rows.append(row)
                print(
                    f"{n_buckets:>7} {mode:>20} {shrink:>7.1f} | "
                    f"{row['dev_final']:>10} {str(row['dev_fast_nb']):>11} "
                    f"{str(row['dev_balanced_nb']):>10} {str(row['dev_premium_nb']):>11} | "
                    f"{row['train_final']:>11}"
                )

    print("\n=== Premium 상세 (중첩 서브예산 off일 때 안전한지가 핵심 질문) ===")
    for row in rows:
        if row["shrink"] == 1.0:
            print(
                f"  buckets={row['n_buckets']:<3} mode={row['mode']:<20} "
                f"Dev premium budget_ratio={row['dev_premium_budget_ratio']}  "
                f"budget_passed={row['dev_premium_passed']}  near_budget={row['dev_premium_nb']}"
            )

    # ------------------------------------------------------------------
    # 순서 불변성 셔플 감사 (10분위, bucket_classification, shrink=0.5)
    # ------------------------------------------------------------------
    print("\n=== 순서 불변성 셔플 감사 (10분위, bucket_classification, shrink=0.5, Train 전체) ===")
    audit_artifact = artifacts_cache[10]
    original_plan = our_router.make_submission(
        train_inputs, policy, audit_artifact, "premium",
        symbolic_think_shrink_factor=0.5, cost_prediction_mode="bucket_classification",
    )
    original_by_id = {d.episode_id: d.model_id for d in original_plan.submission.decisions}

    rng = random.Random(20260819)
    shuffled_episodes = list(train_inputs.episodes)
    rng.shuffle(shuffled_episodes)
    shuffled_inputs = InputBatch(
        train_inputs.schema_version, train_inputs.challenge_id, train_inputs.split,
        tuple(shuffled_episodes),
    )
    shuffled_plan = our_router.make_submission(
        shuffled_inputs, policy, audit_artifact, "premium",
        symbolic_think_shrink_factor=0.5, cost_prediction_mode="bucket_classification",
    )
    shuffled_by_id = {d.episode_id: d.model_id for d in shuffled_plan.submission.decisions}
    mismatches = [eid for eid in original_by_id if original_by_id[eid] != shuffled_by_id.get(eid)]
    print(f"  총 문항 수: {len(original_by_id)}, 불일치: {len(mismatches)}")
    print("  -> PASS" if not mismatches else f"  -> FAIL, 예시: {mismatches[:10]}")

    # ------------------------------------------------------------------
    # B5(동시 극단값) -- 재학습 불필요, canonical 예측 직접 사용
    # ------------------------------------------------------------------
    print("\n=== B5(동시 극단값) 재계산: ridge vs bucket_classification (10분위) ===")
    all_ids = [ep.episode_id for ep in train_inputs.episodes]
    outcome_index = {(o.episode_id, o.model_id): o for o in train_outcomes.outcomes}
    light_total = sum(episode_cost(outcome_index[(eid, policy.light_model_id)], policy) for eid in all_ids)

    for mode in ("ridge_regression", "bucket_classification"):
        predictions = {
            ep.episode_id: our_router.predict_episode(ep, audit_artifact, cost_prediction_mode=mode)
            for ep in train_inputs.episodes
        }
        global_worst_ratio = {}
        for model_id in ("ax31", "axk1-think"):
            observed = [
                episode_cost(outcome_index[(eid, model_id)], policy) / max(1e-12, predictions[eid][1][model_id])
                for eid in all_ids
            ]
            global_worst_ratio[model_id] = max(observed)

        plan = our_router.make_submission(
            train_inputs, policy, audit_artifact, "premium",
            symbolic_think_shrink_factor=1.0, cost_prediction_mode=mode,
        )
        model_by_id = {d.episode_id: d.model_id for d in plan.submission.decisions}
        stressed_total = 0.0
        for eid in all_ids:
            model_id = model_by_id[eid]
            if model_id == policy.light_model_id:
                stressed_total += episode_cost(outcome_index[(eid, model_id)], policy)
            else:
                stressed_total += predictions[eid][1][model_id] * global_worst_ratio[model_id]
        stressed_ratio = stressed_total / light_total
        multiplier = float(policy.tiers["premium"].budget_multiplier)
        print(
            f"  mode={mode:<20} worst_ratio(ax31)={global_worst_ratio['ax31']:.3f}  "
            f"worst_ratio(think)={global_worst_ratio['axk1-think']:.3f}  "
            f"stressed_ratio={stressed_ratio:.4f}  "
            f"({'PASS' if stressed_ratio <= multiplier else 'FAIL'}, 한도 {multiplier:.4f})"
        )

    # ------------------------------------------------------------------
    # B2(tail bootstrap) -- 재학습 불필요, canonical 예측 직접 사용
    # ------------------------------------------------------------------
    print("\n=== B2(tail bootstrap 3회) 재계산: ridge vs bucket_classification (10분위, premium, shrink off) ===")
    cost_of = {
        eid: max(episode_cost(outcome_index[(eid, m)], policy) for m in our_router.MODEL_IDS)
        for eid in all_ids
    }
    ranked_ids = sorted(all_ids, key=lambda eid: cost_of[eid], reverse=True)
    rng2 = random.Random(0)
    for mode in ("ridge_regression", "bucket_classification"):
        predictions = {
            ep.episode_id: our_router.predict_episode(ep, audit_artifact, cost_prediction_mode=mode)
            for ep in train_inputs.episodes
        }
        safety = audit_artifact.tier_safety_ratios["premium"]
        multiplier = float(policy.tiers["premium"].budget_multiplier)
        for pct_tail in (10, 20, 50):
            pool = ranked_ids[: max(1, len(ranked_ids) * pct_tail // 100)]
            batch = [rng2.choice(pool) for _ in range(len(all_ids))]
            scores_batch = [predictions[eid][0] for eid in batch]
            costs_batch = [predictions[eid][1] for eid in batch]
            selected, _ratio = our_router.select_models(
                scores_batch, costs_batch, budget_multiplier=multiplier, safety_ratio=safety,
            )
            selected, _ratio = our_router.fill_ax31_upgrades(
                selected, scores_batch, costs_batch,
                budget_multiplier=multiplier, safety_ratio=our_router.PREMIUM_AX31_FILL_SAFETY_RATIO,
            )
            total_cost = sum(
                episode_cost(outcome_index[(eid, model_id)], policy)
                for eid, model_id in zip(batch, selected)
            )
            light_cost = sum(episode_cost(outcome_index[(eid, policy.light_model_id)], policy) for eid in batch)
            ratio = total_cost / light_cost
            print(
                f"  mode={mode:<20} tail-bootstrap top{pct_tail}%: budget_ratio={ratio:.4f} "
                f"({'PASS' if ratio <= multiplier else 'FAIL'}, 한도 {multiplier:.4f})"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
