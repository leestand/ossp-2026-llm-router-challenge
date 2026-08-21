# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""3단계 검증 (아이디어 ① 버킷 분류): 재학습이 필요한 B3(tail holdout)/
B4(leave-tail-out) 스트레스를 ridge_regression vs bucket_classification(10분위)
두 비용예측 모드로 각각 재실행해 비교한다.

해상도 경고: B3/B4는 부분집합마다 등급 3개의 bootstrap 안전계수 탐색을 다시
수행해야 해서(재학습 자체), 원래 39종 스트레스처럼 n_bootstrap=2000/grid=61을
쓰면 매우 오래 걸린다. 이 스크립트는 --n-bootstrap/--grid-size로 해상도를
낮춰(기본 100/11) 먼저 구조를 확인하는 용도다.

기존 stress39_our_router_check.py를 수정하지 않고, 그 모듈의 헬퍼를 그대로
불러와 재사용한다 (fit_and_calibrate만 이 파일에서 버킷 지원 버전으로 확장).

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\verify_bucket_stress_refit.py \
    --n-bootstrap 100 --grid-size 11
"""

from __future__ import annotations

import argparse
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Mapping, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notes" / "analysis"))
import train_our_router  # noqa: E402
import stress39_our_router_check as s39  # noqa: E402

from ossp_router import our_router  # noqa: E402
from ossp_router.protocol import (  # noqa: E402
    TIERS,
    MODEL_IDS,
    InputBatch,
    OutcomeBatch,
    RoutingPolicy,
    load_bundled_policy,
    load_input,
    load_outcomes,
    policy_sha256,
)


def fit_and_calibrate_bucket(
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
    cost_prediction_mode: str,
    cost_buckets: int,
) -> our_router.OurArtifact:
    """s39.fit_and_calibrate와 동일하지만, cost_prediction_mode="bucket_classification"이면
    calib 부분집합만으로 버킷 head도 함께 학습해 artifact에 채워 넣는다."""

    matrix, targets = train_our_router._training_matrix(
        calib_inputs, calib_outcomes, policy, hash_bins
    )
    mean, scale, intercept, coefficients = train_our_router._fit_ridge(matrix, targets, alpha)
    cost_offsets = train_our_router._cost_quantile_offsets(matrix, targets, folds=folds, alpha=alpha)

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

    bucket_boundaries: Dict[str, Tuple[float, ...]] = {}
    bucket_heads: Dict[str, Tuple[our_router.LinearHead, ...]] = {}
    bucket_quantile: Dict[str, float] = {}
    if cost_prediction_mode == "bucket_classification":
        standardized = (matrix - mean) / scale
        for index, model_id in enumerate(MODEL_IDS):
            col = model_count + index
            boundaries, heads = train_our_router._fit_cost_buckets(
                standardized, targets[:, col], n_buckets=cost_buckets, alpha=alpha,
            )
            bucket_boundaries[model_id] = boundaries
            bucket_heads[model_id] = tuple(heads)
            bucket_quantile[model_id] = train_our_router.QUANTILE_TAU[model_id]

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
        cost_prediction_mode=cost_prediction_mode,
        cost_bucket_boundaries=bucket_boundaries,
        cost_bucket_heads=bucket_heads,
        cost_bucket_quantile=bucket_quantile,
    )
    calib_scores, calib_costs = [], []
    for episode in calib_inputs.episodes:
        s, c = our_router.predict_episode(episode, provisional)
        calib_scores.append(s)
        calib_costs.append(c)

    safety_ratios = {}
    for tier in TIERS:
        multiplier = float(policy.tiers[tier].budget_multiplier)
        safety_ratios[tier] = s39.find_safety_ratio(
            calib_scores, calib_costs, budget_multiplier=multiplier,
            n_bootstrap=n_bootstrap, pct=pct, target_fraction=target_fraction,
            grid_size=grid_size, rng=rng,
        )
    return replace(provisional, tier_safety_ratios=safety_ratios)


def run_suite(mode: str, *, inputs, outcomes, policy, hash_bins, alpha, args, outcome_index, all_ids, ranked_ids, rng):
    kwargs = dict(
        n_bootstrap=args.n_bootstrap, pct=args.percentile,
        target_fraction=args.target_fraction, grid_size=args.grid_size, rng=rng,
        cost_prediction_mode=mode, cost_buckets=args.cost_buckets,
    )
    results: List[Mapping[str, object]] = []

    print(f"\n{'#' * 70}\n모드: {mode}\n{'#' * 70}")

    # === B3. tail holdout 1회 ===
    think_cost_of = {eid: s39.episode_cost(outcome_index[(eid, "axk1-think")], policy) for eid in all_ids}
    ranked_by_think = sorted(all_ids, key=lambda eid: think_cost_of[eid], reverse=True)
    monster_ids = ranked_by_think[: max(1, len(ranked_by_think) * 5 // 100)]
    rest_ids = [eid for eid in all_ids if eid not in set(monster_ids)]
    rest_in, rest_out = s39.subset_batch(inputs, outcomes, rest_ids)
    no_monster_artifact = fit_and_calibrate_bucket(
        rest_in, rest_out, policy, hash_bins=hash_bins, alpha=alpha, folds=args.folds, **kwargs
    )
    monster_in, _ = s39.subset_batch(inputs, outcomes, monster_ids)
    monster_predictions = s39.predict_all(monster_in, no_monster_artifact)
    print(f"  [B3] tail holdout 안전계수: {no_monster_artifact.tier_safety_ratios}")
    for tier in TIERS:
        r = s39.evaluate_scenario(
            monster_ids, monster_predictions, outcome_index, policy, tier,
            no_monster_artifact.tier_safety_ratios[tier],
        )
        label = f"[B3] tail-holdout monsters={len(monster_ids)} tier={tier}"
        results.append({"label": label, **r})
        flag = "FAIL" if not r["budget_passed"] else ("근접" if r["margin_left"] < 0.05 else "OK")
        print(f"  [{flag}] {label}: budget_ratio={r['real_budget_ratio']:.4f} (한도 {r['budget_limit_ratio']:.4f})")

    # === B4. leave-tail-out 2회 ===
    for pct_tail in (1, 5):
        excluded = set(ranked_ids[: max(1, len(ranked_ids) * pct_tail // 100)])
        keep_ids = [eid for eid in all_ids if eid not in excluded]
        keep_in, keep_out = s39.subset_batch(inputs, outcomes, keep_ids)
        artifact_no_tail = fit_and_calibrate_bucket(
            keep_in, keep_out, policy, hash_bins=hash_bins, alpha=alpha, folds=args.folds, **kwargs
        )
        full_predictions = s39.predict_all(inputs, artifact_no_tail)
        for tier in TIERS:
            r = s39.evaluate_scenario(
                all_ids, full_predictions, outcome_index, policy, tier,
                artifact_no_tail.tier_safety_ratios[tier],
            )
            label = f"[B4] leave-tail-out top{pct_tail}% tier={tier}"
            results.append({"label": label, **r})
            flag = "FAIL" if not r["budget_passed"] else ("근접" if r["margin_left"] < 0.05 else "OK")
            print(f"  [{flag}] {label}: budget_ratio={r['real_budget_ratio']:.4f} (한도 {r['budget_limit_ratio']:.4f})")

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-input", type=Path, default=ROOT / "data" / "train" / "inputs-base.json")
    parser.add_argument("--train-outcomes", type=Path, default=ROOT / "data" / "train" / "outcomes.json")
    parser.add_argument("--artifact", type=Path,
                         default=ROOT / "build" / "our-router" / "bucket-experiment" / "10buckets" / "artifact.json",
                         help="hash_bins/alpha 참고용 기존 artifact")
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--target-fraction", type=float, default=0.90)
    parser.add_argument("--grid-size", type=int, default=11)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cost-buckets", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    policy = load_bundled_policy()
    inputs = load_input(args.train_input)
    outcomes = load_outcomes(args.train_outcomes)
    outcome_index = s39.build_outcome_index(outcomes)
    reference_artifact = our_router.load_artifact(args.artifact)
    hash_bins = reference_artifact.hash_bins
    alpha = float(reference_artifact.training_summary.get("ridge_alpha", 100.0))

    all_ids = [ep.episode_id for ep in inputs.episodes]
    cost_of = {
        eid: max(s39.episode_cost(outcome_index[(eid, m)], policy) for m in MODEL_IDS)
        for eid in all_ids
    }
    ranked_ids = sorted(all_ids, key=lambda eid: cost_of[eid], reverse=True)

    print(
        f"해상도: n_bootstrap={args.n_bootstrap}, grid_size={args.grid_size}, "
        f"cost_buckets={args.cost_buckets} (참고: 원래 39종은 2000/61)"
    )

    all_results: Dict[str, List[Mapping[str, object]]] = {}
    for mode in ("ridge_regression", "bucket_classification"):
        rng = random.Random(args.seed)
        all_results[mode] = run_suite(
            mode, inputs=inputs, outcomes=outcomes, policy=policy,
            hash_bins=hash_bins, alpha=alpha, args=args,
            outcome_index=outcome_index, all_ids=all_ids, ranked_ids=ranked_ids, rng=rng,
        )

    print(f"\n{'=' * 70}\n총괄 비교\n{'=' * 70}")
    for mode in ("ridge_regression", "bucket_classification"):
        results = all_results[mode]
        failed = [r for r in results if not r["budget_passed"]]
        near = [r for r in results if r["budget_passed"] and r["budget_limit_ratio"] - r["real_budget_ratio"] < 0.05]
        print(f"  {mode}: 총 {len(results)}건 중 초과 {len(failed)}건, 근접 {len(near)}건")
        for r in failed:
            print(f"    FAIL: {r['label']}: budget_ratio={r['real_budget_ratio']:.4f} (한도 {r['budget_limit_ratio']:.4f})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
