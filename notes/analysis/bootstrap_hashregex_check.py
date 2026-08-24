# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""hash_regex baseline artifact에 bootstrap 기반 안전계수를 적용했을 때
   Dev 성능이 어떻게 바뀌는지 확인하는 challenger 실험 스크립트.

   원본 hash_regex의 안전계수는 grid 탐색으로 "Dev 한 번 통과하는 조건에서
   tier_score 최댓값"을 고른다 (train_hash_regex.py 참조) — near_budget=true가
   fast/balanced/premium 전부에서 뜬 이유. 이 스크립트는 같은 예측(score/cost)을
   그대로 쓰되, 선택 단계에서 2,000회 재표집으로 예산비율의 분포를 보고
   "95th percentile이 한도의 90% 미만"인 안전계수만 채택하도록 바꿔본다.

   실행 예:
   $env:PYTHONPATH = "src;baselines"
   python notes/analysis/bootstrap_hashregex_check.py \
     --dev-input data/dev/inputs-base.json \
     --dev-outcomes data/dev/outcomes.json \
     --artifact baselines/hash-regex-public.v1.json \
     --n-bootstrap 2000 \
     --percentile 95 \
     --target-fraction 0.90
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import hash_regex
from ossp_router.protocol import (
    Decision,
    InputBatch,
    OutcomeBatch,
    RoutingPolicy,
    Submission,
    TIERS,
    load_bundled_policy,
    load_input,
    load_outcomes,
    load_policy,
    parse_submission,
    submission_to_dict,
)
from ossp_router.scoring import score_submissions


# ---------------------------------------------------------------------------
# 1단계: Dev 전체에 대한 예측(score/cost)을 한 번만 계산
# ---------------------------------------------------------------------------

def predict_all(
    inputs: InputBatch, artifact: hash_regex.HashRegexArtifact
) -> Tuple[List[Mapping[str, float]], List[Mapping[str, float]]]:
    scores: List[Mapping[str, float]] = []
    costs: List[Mapping[str, float]] = []
    for episode in inputs.episodes:
        s, c = hash_regex.predict_episode(episode, artifact)
        scores.append(s)
        costs.append(c)
    return scores, costs


# ---------------------------------------------------------------------------
# 2단계: 예측치만으로 재표집 -> 예산비율 분포 (정답 불필요, 실전과 동일 조건)
# ---------------------------------------------------------------------------

def bootstrap_budget_ratios(
    scores: Sequence[Mapping[str, float]],
    costs: Sequence[Mapping[str, float]],
    *,
    budget_multiplier: float,
    safety_ratio: float,
    n_bootstrap: int,
    rng: random.Random,
) -> List[float]:
    """n개 문항을 복원추출해 같은 크기 배치를 n_bootstrap번 만들고,
    각 배치에 select_models를 적용했을 때의 predicted_budget_ratio를 모은다."""

    n = len(scores)
    ratios: List[float] = []
    indices = list(range(n))
    for _ in range(n_bootstrap):
        sample_idx = [rng.choice(indices) for _ in range(n)]
        sample_scores = [scores[i] for i in sample_idx]
        sample_costs = [costs[i] for i in sample_idx]
        _selected, ratio = hash_regex.select_models(
            sample_scores,
            sample_costs,
            budget_multiplier=budget_multiplier,
            safety_ratio=safety_ratio,
        )
        ratios.append(ratio)
    return ratios


def percentile(values: Sequence[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("빈 리스트의 percentile은 계산할 수 없습니다.")
    k = (len(ordered) - 1) * (pct / 100.0)
    lower = int(k)
    upper = min(lower + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    fraction = k - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def find_safe_safety_ratio(
    scores: Sequence[Mapping[str, float]],
    costs: Sequence[Mapping[str, float]],
    *,
    budget_multiplier: float,
    n_bootstrap: int,
    pct: float,
    target_fraction: float,
    rng: random.Random,
    grid_size: int = 41,
) -> Tuple[float, List[float]]:
    """safety_ratio를 1.0(안전마진 없음)에서 1/budget_multiplier(최대 마진)까지
    촘촘히 내려가며, bootstrap 분포의 percentile이 target_fraction * budget_multiplier
    미만이 되는 첫 지점(=가장 공격적인 안전한 지점)을 찾는다."""

    minimum = 1.0 / budget_multiplier
    threshold = target_fraction * budget_multiplier
    best_ratio = minimum
    best_dist: List[float] = []
    # 1.0(공격적) -> minimum(보수적) 방향으로 내려가며 첫 통과 지점을 채택
    for step in range(grid_size + 1):
        candidate = 1.0 - (1.0 - minimum) * step / grid_size
        dist = bootstrap_budget_ratios(
            scores,
            costs,
            budget_multiplier=budget_multiplier,
            safety_ratio=candidate,
            n_bootstrap=n_bootstrap,
            rng=rng,
        )
        p = percentile(dist, pct)
        if p < threshold:
            return candidate, dist
        best_ratio, best_dist = candidate, dist
    # 그리드 끝까지 못 찾으면 가장 보수적인 값을 반환 (안전 우선)
    return best_ratio, best_dist


# ---------------------------------------------------------------------------
# 3단계: 찾은 안전계수로 실제 Dev 전체를 채점 (정답 사용, 최종 검증)
# ---------------------------------------------------------------------------

def build_submission(
    inputs: InputBatch,
    policy: RoutingPolicy,
    tier: str,
    selected: Sequence[str],
) -> Submission:
    submission = Submission(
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
    return parse_submission(submission_to_dict(submission))


def evaluate_real(
    inputs: InputBatch,
    outcomes: OutcomeBatch,
    policy: RoutingPolicy,
    artifact: hash_regex.HashRegexArtifact,
    safety_ratios: Mapping[str, float],
) -> Mapping[str, object]:
    submissions = []
    ratios_predicted = {}
    for tier in TIERS:
        plan = hash_regex.make_hash_regex_submission(
            inputs,
            policy,
            hash_regex.HashRegexArtifact(
                hash_bins=artifact.hash_bins,
                feature_mean=artifact.feature_mean,
                feature_scale=artifact.feature_scale,
                score_heads=artifact.score_heads,
                log_cost_heads=artifact.log_cost_heads,
                tier_safety_ratios={**artifact.tier_safety_ratios, tier: safety_ratios[tier]},
                policy_id=artifact.policy_id,
                policy_digest=artifact.policy_digest,
                training_summary=artifact.training_summary,
            ),
            tier,
        )
        submissions.append(plan.submission)
        ratios_predicted[tier] = plan.predicted_budget_ratio
    report = score_submissions(inputs, outcomes, submissions, policy)
    return {"report": report, "predicted_ratios": ratios_predicted}


# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-input", type=Path, required=True)
    parser.add_argument("--dev-outcomes", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--target-fraction", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    policy = load_policy(args.policy) if args.policy else load_bundled_policy()
    inputs = load_input(args.dev_input)
    outcomes = load_outcomes(args.dev_outcomes)
    artifact = hash_regex.load_artifact(args.artifact)

    print(f"Dev 문항 수: {len(inputs.episodes)}")
    print(f"원본 artifact 안전계수: {dict(artifact.tier_safety_ratios)}")
    print()

    scores, costs = predict_all(inputs, artifact)
    rng = random.Random(args.seed)

    new_safety_ratios: Dict[str, float] = {}
    for tier in TIERS:
        multiplier = float(policy.tiers[tier].budget_multiplier)
        print(f"--- {tier} (budget_multiplier={multiplier}) ---")
        found_ratio, dist = find_safe_safety_ratio(
            scores,
            costs,
            budget_multiplier=multiplier,
            n_bootstrap=args.n_bootstrap,
            pct=args.percentile,
            target_fraction=args.target_fraction,
            rng=rng,
        )
        p_value = percentile(dist, args.percentile)
        print(f"  원본 safety_ratio        : {artifact.tier_safety_ratios[tier]:.6f}")
        print(f"  bootstrap 채택 safety_ratio: {found_ratio:.6f}")
        print(f"  bootstrap {args.percentile}th percentile 예산비율: {p_value:.6f}")
        print(f"  목표 상한(한도x{args.target_fraction}): {args.target_fraction * multiplier:.6f}")
        print(f"  최댓값(worst case): {max(dist):.6f} / 최솟값: {min(dist):.6f}")
        print()
        new_safety_ratios[tier] = found_ratio

    print("=== 원본 hash_regex 실제 성능 (참고용, 이미 알고 있는 값) ===")
    orig_result = evaluate_real(inputs, outcomes, policy, artifact, dict(artifact.tier_safety_ratios))
    orig_report = orig_result["report"]
    print(f"  final_score = {orig_report['final_score']}")
    for tier in TIERS:
        t = orig_report["tiers"][tier]
        print(
            f"  {tier}: tier_score={t['tier_score']}, budget_ratio={t['budget_ratio']}, "
            f"near_budget={t['near_budget']}, budget_passed={t['budget_passed']}"
        )
    print()

    print("=== bootstrap 안전계수 적용 후 실제 Dev 성능 ===")
    new_result = evaluate_real(inputs, outcomes, policy, artifact, new_safety_ratios)
    new_report = new_result["report"]
    print(f"  final_score = {new_report['final_score']}  (원본 {orig_report['final_score']})")
    for tier in TIERS:
        t = new_report["tiers"][tier]
        print(
            f"  {tier}: tier_score={t['tier_score']}, budget_ratio={t['budget_ratio']}, "
            f"near_budget={t['near_budget']}, budget_passed={t['budget_passed']}"
        )
    print()
    print("새 안전계수:", new_safety_ratios)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
