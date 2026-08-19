# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""our_router 파이프라인(15차원 dense + 분위수 비용보정 + bootstrap 안전마진)에
   대한 39종 train 안정성 스트레스 테스트.

   stress39_hashregex_check.py를 our_router/train_our_router 규격으로 이식.
   차이점: 매 재학습(fit_and_calibrate)마다 Stage B+ 분위수 비용보정(OOF 잔차
   tau quantile을 log-cost intercept에 가산)까지 수행한다.

   해상도 경고: 재학습 20회 x 등급3 x grid x bootstrap 만큼 select_models가
   호출된다. 어제 2000x61 단일 실행이 8시간 걸렸으므로, 기본값을 훨씬 낮게
   잡았다 (n_bootstrap=100, grid_size=11 -> 약 20x3x11x100=66,000회, 대략
   1.5시간 내외 예상). 처음엔 --n-bootstrap 20 --grid-size 5로 아주 작게
   먼저 돌려 끝까지 오류 없이 실행되는지부터 확인할 것.

실행 예 (PowerShell):
  $env:PYTHONPATH = "src"
  python notes/analysis/stress39_our_router_check.py `
    --train-input data/train/inputs-base.json `
    --train-outcomes data/train/outcomes.json `
    --artifact build/our-router/artifact.json `
    --n-bootstrap 100 --grid-size 11
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

from ossp_router import heuristic, our_router
from ossp_router.protocol import (
    InputBatch,
    Outcome,
    OutcomeBatch,
    RoutingPolicy,
    MODEL_IDS,
    TIERS,
    load_bundled_policy,
    load_input,
    load_outcomes,
    load_policy,
    policy_sha256,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "notes" / "analysis"))
import train_our_router  # noqa: E402  (동일 폴더의 학습 스크립트 재사용)


# ---------------------------------------------------------------------------
# 공용 준비물
# ---------------------------------------------------------------------------

def build_outcome_index(outcomes: OutcomeBatch) -> Dict[Tuple[str, str], Outcome]:
    return {(item.episode_id, item.model_id): item for item in outcomes.outcomes}


def episode_cost(outcome: Outcome, policy: RoutingPolicy) -> float:
    return train_our_router._outcome_cost(outcome, policy)


def byte_split(episode_ids: Sequence[str], byte_pos: int) -> Tuple[List[str], List[str]]:
    group0, group1 = [], []
    for eid in episode_ids:
        digest = hashlib.sha256(eid.encode("utf-8")).digest()
        (group0 if digest[byte_pos] % 2 == 0 else group1).append(eid)
    return group0, group1


def subset_batch(
    inputs: InputBatch, outcomes: OutcomeBatch, episode_ids: Sequence[str]
) -> Tuple[InputBatch, OutcomeBatch]:
    keep = set(episode_ids)
    episodes = tuple(ep for ep in inputs.episodes if ep.episode_id in keep)
    sub_outcomes = tuple(o for o in outcomes.outcomes if o.episode_id in keep)
    return (
        InputBatch(inputs.schema_version, inputs.challenge_id, inputs.split, episodes),
        OutcomeBatch(outcomes.schema_version, outcomes.challenge_id, outcomes.split, sub_outcomes),
    )


# ---------------------------------------------------------------------------
# 경량 채점기 (중복 episode_id 허용 -- 오버샘플링 시나리오용)
# ---------------------------------------------------------------------------

def raw_score_batch(
    episode_ids_with_repeats: Sequence[str],
    selected_models: Sequence[str],
    outcome_index: Mapping[Tuple[str, str], Outcome],
    policy: RoutingPolicy,
    light_model_id: str,
) -> Mapping[str, float]:
    total_cost = 0.0
    light_cost = 0.0
    quality_total = 0.0
    for eid, model_id in zip(episode_ids_with_repeats, selected_models):
        selected_outcome = outcome_index[(eid, model_id)]
        light_outcome = outcome_index[(eid, light_model_id)]
        total_cost += episode_cost(selected_outcome, policy)
        light_cost += episode_cost(light_outcome, policy)
        quality_total += float(selected_outcome.score)
    n = len(episode_ids_with_repeats)
    return {
        "n": n,
        "budget_ratio": total_cost / light_cost if light_cost else math.inf,
        "quality_score": quality_total / n,
    }


def evaluate_scenario(
    episode_ids_with_repeats: Sequence[str],
    predictions: Mapping[str, Tuple[Mapping[str, float], Mapping[str, float]]],
    outcome_index: Mapping[Tuple[str, str], Outcome],
    policy: RoutingPolicy,
    tier: str,
    safety_ratio: float,
) -> Mapping[str, object]:
    scores_batch = [predictions[eid][0] for eid in episode_ids_with_repeats]
    costs_batch = [predictions[eid][1] for eid in episode_ids_with_repeats]
    multiplier = float(policy.tiers[tier].budget_multiplier)
    selected, predicted_ratio = our_router.select_models(
        scores_batch, costs_batch, budget_multiplier=multiplier, safety_ratio=safety_ratio
    )
    if tier == "premium":
        selected, predicted_ratio = our_router.fill_ax31_upgrades(
            selected, scores_batch, costs_batch,
            budget_multiplier=multiplier,
            safety_ratio=our_router.PREMIUM_AX31_FILL_SAFETY_RATIO,
        )
    real = raw_score_batch(
        episode_ids_with_repeats, selected, outcome_index, policy, policy.light_model_id
    )
    budget_passed = real["budget_ratio"] <= multiplier
    tier_score = real["quality_score"] if budget_passed else 0.0
    return {
        "predicted_ratio": predicted_ratio,
        "real_budget_ratio": real["budget_ratio"],
        "budget_limit_ratio": multiplier,
        "budget_passed": budget_passed,
        "tier_score": tier_score,
        "margin_left": multiplier - real["budget_ratio"],
    }


# ---------------------------------------------------------------------------
# bootstrap 안전 계산 재현 (our_router.select_models 기준)
# ---------------------------------------------------------------------------

def percentile(values: Sequence[float], pct: float) -> float:
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lower, upper = int(k), min(int(k) + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (k - lower)


def bootstrap_ratio_distribution(
    scores: Sequence[Mapping[str, float]],
    costs: Sequence[Mapping[str, float]],
    *,
    budget_multiplier: float,
    safety_ratio: float,
    n_bootstrap: int,
    rng: random.Random,
) -> List[float]:
    n = len(scores)
    indices = list(range(n))
    ratios = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(indices) for _ in range(n)]
        _sel, ratio = our_router.select_models(
            [scores[i] for i in sample], [costs[i] for i in sample],
            budget_multiplier=budget_multiplier, safety_ratio=safety_ratio,
        )
        ratios.append(ratio)
    return ratios


def find_safety_ratio(
    scores: Sequence[Mapping[str, float]],
    costs: Sequence[Mapping[str, float]],
    *,
    budget_multiplier: float,
    n_bootstrap: int,
    pct: float,
    target_fraction: float,
    grid_size: int,
    rng: random.Random,
) -> float:
    minimum = 1.0 / budget_multiplier
    threshold = target_fraction * budget_multiplier
    best = minimum
    for step in range(grid_size + 1):
        candidate = 1.0 - (1.0 - minimum) * step / grid_size
        dist = bootstrap_ratio_distribution(
            scores, costs, budget_multiplier=budget_multiplier,
            safety_ratio=candidate, n_bootstrap=n_bootstrap, rng=rng,
        )
        if percentile(dist, pct) < threshold:
            return candidate
        best = candidate
    return best


def fit_and_calibrate(
    calib_inputs: InputBatch,
    calib_outcomes: OutcomeBatch,
    policy: RoutingPolicy,
    *,
    hash_bins: int,
    alpha: float,
    folds: int,
    n_bootstrap: int,
    pct: float,
    target_fraction: float,
    grid_size: int,
    rng: random.Random,
) -> our_router.OurArtifact:
    """calib 데이터만으로 ridge 재학습 + Stage B+ 분위수 비용보정 +
    자체 예측 기반 bootstrap 안전 계수까지 전부 새로 계산."""

    matrix, targets = train_our_router._training_matrix(
        calib_inputs, calib_outcomes, policy, hash_bins
    )
    mean, scale, intercept, coefficients = train_our_router._fit_ridge(
        matrix, targets, alpha
    )
    cost_offsets = train_our_router._cost_quantile_offsets(
        matrix, targets, folds=folds, alpha=alpha
    )

    score_heads = {
        model_id: our_router.LinearHead(
            intercept=float(intercept[index]),
            coefficients=tuple(float(v) for v in coefficients[:, index]),
        )
        for index, model_id in enumerate(MODEL_IDS)
    }
    log_cost_heads = {}
    model_count = len(MODEL_IDS)
    for index, model_id in enumerate(MODEL_IDS):
        col = model_count + index
        log_cost_heads[model_id] = our_router.LinearHead(
            intercept=float(intercept[col]) + cost_offsets[model_id],
            coefficients=tuple(float(v) for v in coefficients[:, col]),
        )
    provisional = our_router.OurArtifact(
        hash_bins=hash_bins,
        feature_mean=tuple(float(v) for v in mean),
        feature_scale=tuple(float(v) for v in scale),
        score_heads=score_heads,
        log_cost_heads=log_cost_heads,
        tier_safety_ratios={tier: 1.0 for tier in TIERS},
        policy_id=policy.policy_id,
        policy_digest=policy_sha256(policy),
        training_summary={"note": "stress-suite calibration subset", "cost_quantile_offsets": cost_offsets},
    )
    calib_scores, calib_costs = [], []
    for episode in calib_inputs.episodes:
        s, c = our_router.predict_episode(episode, provisional)
        calib_scores.append(s)
        calib_costs.append(c)

    safety_ratios = {}
    for tier in TIERS:
        multiplier = float(policy.tiers[tier].budget_multiplier)
        safety_ratios[tier] = find_safety_ratio(
            calib_scores, calib_costs, budget_multiplier=multiplier,
            n_bootstrap=n_bootstrap, pct=pct, target_fraction=target_fraction,
            grid_size=grid_size, rng=rng,
        )
    return replace(provisional, tier_safety_ratios=safety_ratios)


def predict_all(
    inputs: InputBatch, artifact: our_router.OurArtifact
) -> Dict[str, Tuple[Mapping[str, float], Mapping[str, float]]]:
    return {
        episode.episode_id: our_router.predict_episode(episode, artifact)
        for episode in inputs.episodes
    }


# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-input", type=Path, required=True)
    parser.add_argument("--train-outcomes", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True, help="hash_bins/alpha 참고용 기존 artifact")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--target-fraction", type=float, default=0.90)
    parser.add_argument("--grid-size", type=int, default=11)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    policy = load_policy(args.policy) if args.policy else load_bundled_policy()
    inputs = load_input(args.train_input)
    outcomes = load_outcomes(args.train_outcomes)
    outcome_index = build_outcome_index(outcomes)
    reference_artifact = our_router.load_artifact(args.artifact)
    hash_bins = reference_artifact.hash_bins
    alpha = float(reference_artifact.training_summary.get("ridge_alpha", 100.0))

    all_ids = [ep.episode_id for ep in inputs.episodes]  # 1,736개 (AIME 24 제외 반영됨)
    rng = random.Random(args.seed)
    kwargs = dict(
        n_bootstrap=args.n_bootstrap, pct=args.percentile,
        target_fraction=args.target_fraction, grid_size=args.grid_size, rng=rng,
    )

    results: List[Mapping[str, object]] = []

    # === A. 홀드아웃 16회 =====================================================
    print("=== A. 홀드아웃 16회 (8 바이트 위치 x 2 방향) ===")
    for byte_pos in range(8):
        group0, group1 = byte_split(all_ids, byte_pos)
        for direction, (calib_ids, eval_ids) in enumerate([(group0, group1), (group1, group0)]):
            calib_in, calib_out = subset_batch(inputs, outcomes, calib_ids)
            artifact = fit_and_calibrate(
                calib_in, calib_out, policy, hash_bins=hash_bins, alpha=alpha,
                folds=args.folds, **kwargs
            )
            eval_in, _ = subset_batch(inputs, outcomes, eval_ids)
            predictions = predict_all(eval_in, artifact)
            for tier in TIERS:
                r = evaluate_scenario(
                    eval_ids, predictions, outcome_index, policy, tier,
                    artifact.tier_safety_ratios[tier],
                )
                label = f"holdout byte={byte_pos} dir={direction} tier={tier}"
                results.append({"label": label, **r})
                flag = "FAIL" if not r["budget_passed"] else ("근접" if r["margin_left"] < 0.05 else "OK")
                print(f"  [{flag}] {label}: budget_ratio={r['real_budget_ratio']:.4f} "
                      f"(한도 {r['budget_limit_ratio']:.4f})")

    # === B0. 표준 정책 (Train 전체 보정) ======================================
    print("\n=== B0. 표준 정책 보정 (Train 전체) ===")
    canonical = fit_and_calibrate(
        inputs, outcomes, policy, hash_bins=hash_bins, alpha=alpha, folds=args.folds, **kwargs
    )
    canonical_predictions = predict_all(inputs, canonical)
    print(f"  표준 안전 계수: {canonical.tier_safety_ratios}")

    main_type_of: Dict[str, str] = {}
    for episode in inputs.episodes:
        text = heuristic.episode_text(episode)
        main_type_of[episode.episode_id] = heuristic.classify_main_type(text)
    types = sorted(set(main_type_of.values()))

    # === B1. 구성비 왜곡 16회 =================================================
    print("\n=== B1. 구성비 왜곡 16회 (유형별 3배 오버샘플 / 90% 제거) ===")
    for t in types:
        type_ids = [eid for eid in all_ids if main_type_of[eid] == t]
        other_ids = [eid for eid in all_ids if main_type_of[eid] != t]
        oversampled = other_ids + type_ids * 3
        undersampled = other_ids + type_ids[: max(1, len(type_ids) // 10)]
        for label_suffix, batch in [("3x오버", oversampled), ("90%제거", undersampled)]:
            for tier in TIERS:
                r = evaluate_scenario(
                    batch, canonical_predictions, outcome_index, policy, tier,
                    canonical.tier_safety_ratios[tier],
                )
                label = f"composition type={t} {label_suffix} tier={tier}"
                results.append({"label": label, **r})
                flag = "FAIL" if not r["budget_passed"] else ("근접" if r["margin_left"] < 0.05 else "OK")
                print(f"  [{flag}] {label}: budget_ratio={r['real_budget_ratio']:.4f} "
                      f"(한도 {r['budget_limit_ratio']:.4f})")

    # === B2. tail bootstrap 3회 ===============================================
    print("\n=== B2. tail bootstrap 3회 ===")
    cost_of = {
        eid: max(episode_cost(outcome_index[(eid, m)], policy) for m in MODEL_IDS)
        for eid in all_ids
    }
    ranked_ids = sorted(all_ids, key=lambda eid: cost_of[eid], reverse=True)
    for pct_tail in (10, 20, 50):
        pool = ranked_ids[: max(1, len(ranked_ids) * pct_tail // 100)]
        batch = [rng.choice(pool) for _ in range(len(all_ids))]
        for tier in TIERS:
            r = evaluate_scenario(
                batch, canonical_predictions, outcome_index, policy, tier,
                canonical.tier_safety_ratios[tier],
            )
            label = f"tail-bootstrap top{pct_tail}% tier={tier}"
            results.append({"label": label, **r})
            flag = "FAIL" if not r["budget_passed"] else ("근접" if r["margin_left"] < 0.05 else "OK")
            print(f"  [{flag}] {label}: budget_ratio={r['real_budget_ratio']:.4f} "
                  f"(한도 {r['budget_limit_ratio']:.4f})")

    # === B3. tail holdout 1회 =================================================
    print("\n=== B3. tail holdout 1회 (think 비용 상위 5% 학습 제외) ===")
    think_cost_of = {eid: episode_cost(outcome_index[(eid, "axk1-think")], policy) for eid in all_ids}
    ranked_by_think = sorted(all_ids, key=lambda eid: think_cost_of[eid], reverse=True)
    monster_ids = ranked_by_think[: max(1, len(ranked_by_think) * 5 // 100)]
    rest_ids = [eid for eid in all_ids if eid not in set(monster_ids)]
    rest_in, rest_out = subset_batch(inputs, outcomes, rest_ids)
    no_monster_artifact = fit_and_calibrate(
        rest_in, rest_out, policy, hash_bins=hash_bins, alpha=alpha, folds=args.folds, **kwargs
    )
    monster_in, _ = subset_batch(inputs, outcomes, monster_ids)
    monster_predictions = predict_all(monster_in, no_monster_artifact)
    for tier in TIERS:
        r = evaluate_scenario(
            monster_ids, monster_predictions, outcome_index, policy, tier,
            no_monster_artifact.tier_safety_ratios[tier],
        )
        label = f"tail-holdout monsters={len(monster_ids)} tier={tier}"
        results.append({"label": label, **r})
        flag = "FAIL" if not r["budget_passed"] else ("근접" if r["margin_left"] < 0.05 else "OK")
        print(f"  [{flag}] {label}: budget_ratio={r['real_budget_ratio']:.4f} "
              f"(한도 {r['budget_limit_ratio']:.4f})")

    # === B4. leave-tail-out 2회 ================================================
    print("\n=== B4. leave-tail-out 2회 ===")
    for pct_tail in (1, 5):
        excluded = set(ranked_ids[: max(1, len(ranked_ids) * pct_tail // 100)])
        keep_ids = [eid for eid in all_ids if eid not in excluded]
        keep_in, keep_out = subset_batch(inputs, outcomes, keep_ids)
        artifact_no_tail = fit_and_calibrate(
            keep_in, keep_out, policy, hash_bins=hash_bins, alpha=alpha, folds=args.folds, **kwargs
        )
        full_predictions = predict_all(inputs, artifact_no_tail)
        for tier in TIERS:
            r = evaluate_scenario(
                all_ids, full_predictions, outcome_index, policy, tier,
                artifact_no_tail.tier_safety_ratios[tier],
            )
            label = f"leave-tail-out top{pct_tail}% tier={tier}"
            results.append({"label": label, **r})
            flag = "FAIL" if not r["budget_passed"] else ("근접" if r["margin_left"] < 0.05 else "OK")
            print(f"  [{flag}] {label}: budget_ratio={r['real_budget_ratio']:.4f} "
                  f"(한도 {r['budget_limit_ratio']:.4f})")

    # === B5. 동시 극단값 1회 (직접 계산) =======================================
    print("\n=== B5. 동시 극단값 (직접 계산) ===")
    for tier in TIERS:
        multiplier = float(policy.tiers[tier].budget_multiplier)
        safety = canonical.tier_safety_ratios[tier]
        scores_batch = [canonical_predictions[eid][0] for eid in all_ids]
        costs_batch = [canonical_predictions[eid][1] for eid in all_ids]
        selected, _ = our_router.select_models(
            scores_batch, costs_batch, budget_multiplier=multiplier, safety_ratio=safety
        )
        if tier == "premium":
            selected, _ = our_router.fill_ax31_upgrades(
                selected, scores_batch, costs_batch,
                budget_multiplier=multiplier,
                safety_ratio=our_router.PREMIUM_AX31_FILL_SAFETY_RATIO,
            )
        worst_ratio: Dict[str, float] = {}
        for model_id in ("ax31", "axk1-think"):
            observed = [
                episode_cost(outcome_index[(eid, model_id)], policy)
                / max(1e-12, canonical_predictions[eid][1][model_id])
                for eid in all_ids
            ]
            worst_ratio[model_id] = max(observed)
        stressed_total, light_total = 0.0, 0.0
        for eid, model_id in zip(all_ids, selected):
            light_total += episode_cost(outcome_index[(eid, policy.light_model_id)], policy)
            if model_id == policy.light_model_id:
                stressed_total += episode_cost(outcome_index[(eid, model_id)], policy)
            else:
                stressed_total += canonical_predictions[eid][1][model_id] * worst_ratio[model_id]
        stressed_ratio = stressed_total / light_total
        passed = stressed_ratio <= multiplier
        flag = "FAIL" if not passed else "OK"
        print(f"  [{flag}] simultaneous-worst tier={tier}: worst_ratio(ax31)={worst_ratio['ax31']:.3f}, "
              f"worst_ratio(think)={worst_ratio['axk1-think']:.3f} -> "
              f"stressed_budget_ratio={stressed_ratio:.4f} (한도 {multiplier:.4f})")
        results.append({
            "label": f"simultaneous-worst tier={tier}",
            "budget_passed": passed,
            "real_budget_ratio": stressed_ratio,
            "budget_limit_ratio": multiplier,
        })

    # === 총괄 =====================================================================
    print("\n=== 총괄 ===")
    total = len(results)
    failed = [r for r in results if not r["budget_passed"]]
    near = [
        r for r in results
        if r["budget_passed"] and r["budget_limit_ratio"] - r["real_budget_ratio"] < 0.05
    ]
    print(f"총 {total}건 중 예산 초과 {len(failed)}건, 5%p 미만 여유 (근접) {len(near)}건")
    if failed:
        print("초과한 시나리오:")
        for r in failed:
            print(f"  - {r['label']}: budget_ratio={r['real_budget_ratio']:.4f} (한도 {r['budget_limit_ratio']:.4f})")
    if near:
        print("근접(여유 5%p 미만) 시나리오:")
        for r in near:
            print(f"  - {r['label']}: budget_ratio={r['real_budget_ratio']:.4f} (한도 {r['budget_limit_ratio']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
