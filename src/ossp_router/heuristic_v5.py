# SPDX-FileCopyrightText: Copyright 2026 SK TELECOM CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""vNext5: v4(3-layer OOD 탐지, 수정 금지) Layer 1/2 위에 Layer 3만 교체한
실험용 라우터.

Layer 1/2 -- heuristic_v4.py 와 완전히 동일 (재구현하지 않고 같은 구조를
유지, routing_tables_v5 는 v4와 값이 동일한 LENGTH_BOUNDS/GROUP_WEIGHT/
GROUP_COST_MULTIPLIER/UPGRADE_ORDER/FEATURE_MEAN/STD/GROUP_CENTROID/
GROUP_DIST_PERCENTILE/FAMILY_LENGTH_FENCE 를 그대로 담고 있다).

Layer 3 -- 교체 (이번 실험의 핵심)
    v4는 OOD 항목에 code/math marker 임계치만으로 tier별 고정 정책을 썼다.
    v5는 대신, OOD 항목마다:
      1) 24개 그룹 centroid 중 가장 가까운 K_NEAREST(=3, 근거는
         design_groups_v5.py 참고)개를 뽑고,
      2) 거리 역수(1/d, 근거는 design_groups_v5.py의 train MAE 비교 참고)로
         가중치를 매겨 그 그룹들의 calibrate() 통계(GROUP_WEIGHT/
         GROUP_COST_MULTIPLIER/GROUP_SCORE)를 가중평균한 "가상 그룹
         프로파일"을 만들고,
      3) light->ax31 승격의 증분효율(gain/cost, v2.upgrade_order()와 동일한
         공식)을 이 프로파일로 계산해서,
      4) OOD 항목들만의 하위 배치를 만들어 Layer 1과 동일한 예산 공식
         (baseline * budget_multiplier * tier_target_usage, 동일 tier별
         상수)으로 상한을 잡고, 효율 내림차순으로 그리디하게 승격시킨다.
    즉 OOD 항목은 실제 그룹표에 없으니 Layer 1의 배치에는 못 들어가지만,
    "각자 자기만의 1인 그룹"으로 취급해서 완전히 같은 예산/효율 알고리즘을
    다시 돌리는 것이다 -- 알고리즘을 새로 만들지 않고 같은 공식을 재사용한다.
    tier별 고정 규칙(fast=항상 light, premium=항상 ax31)은 없앴다: 이제
    fast/balanced/premium 전부 이 예산 제약 그리디로 결정된다(think 모델은
    v2/v3/v4와 마찬가지로 계속 금지).
"""

from __future__ import annotations

import math
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from . import routing_tables_v5
from .heuristic import (
    PromptFeatures,
    extract_features,
    write_submission_atomic,
)
from .protocol import (
    TIERS,
    Decision,
    InputBatch,
    ProtocolError,
    RoutingPolicy,
    Submission,
    load_bundled_policy,
    load_input,
    load_policy,
    parse_submission,
    submission_to_dict,
)

KNN_FEATURE_DIMS = 5
_LIGHT_MODEL_KEY = "ax31-light"
_AX31_MODEL_ID = "ax31"
_THINK_MODEL = "axk1-think"

_LENGTH_BOUNDS = routing_tables_v5.LENGTH_BOUNDS
_GROUP_WEIGHT = routing_tables_v5.GROUP_WEIGHT
_GROUP_COST_MULTIPLIER = routing_tables_v5.GROUP_COST_MULTIPLIER
_GROUP_SCORE = routing_tables_v5.GROUP_SCORE
_UPGRADE_ORDER = routing_tables_v5.UPGRADE_ORDER
_FEATURE_MEAN = routing_tables_v5.FEATURE_MEAN
_FEATURE_STD = routing_tables_v5.FEATURE_STD
_GROUP_CENTROID = routing_tables_v5.GROUP_CENTROID
_GROUP_DIST_PERCENTILE = routing_tables_v5.GROUP_DIST_PERCENTILE
_FAMILY_LENGTH_FENCE = routing_tables_v5.FAMILY_LENGTH_FENCE
_MULT_SCALE = routing_tables_v5.MULT_SCALE
_K_NEAREST = routing_tables_v5.K_NEAREST
_WEIGHT_POWER = routing_tables_v5.WEIGHT_POWER

_TIER_ALLOWS_THINK = {"fast": False, "balanced": False, "premium": False}
_TIER_TARGET_USAGE = {
    "fast": Decimal("0.85"),
    "balanced": Decimal("0.80"),
    "premium": Decimal("0.85"),
}

_ALL_GROUP_KEYS = sorted(_GROUP_CENTROID)


def group_key(features: PromptFeatures) -> Optional[Tuple[str, int]]:
    bounds = _LENGTH_BOUNDS.get(features.main_type)
    if bounds is None:
        return None
    lower, upper = bounds
    characters = features.character_count
    band = 0 if characters <= lower else (1 if characters <= upper else 2)
    return (features.main_type, band)


def _knn_vector(features: PromptFeatures) -> Tuple[float, float, float, float, float]:
    return (
        math.log1p(features.character_count),
        features.hangul_ratio,
        float(features.code_marker_count),
        float(features.math_marker_count),
        features.numeric_density,
    )


def _normalize(vector: Sequence[float]) -> Tuple[float, ...]:
    return tuple(
        (vector[i] - _FEATURE_MEAN[i]) / _FEATURE_STD[i] for i in range(KNN_FEATURE_DIMS)
    )


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def is_ood(features: PromptFeatures) -> Optional[Tuple[str, int]]:
    """Layer 2 게이트. heuristic_v4.is_ood 와 완전히 동일한 로직."""

    key = group_key(features)
    if key is None:
        return None  # (a) UNKNOWN
    fence = _FAMILY_LENGTH_FENCE.get(features.main_type)
    if fence is not None and features.character_count > fence:
        return None  # (b) 길이 fence 초과
    centroid = _GROUP_CENTROID.get(key)
    boundary = _GROUP_DIST_PERCENTILE.get(key)
    if centroid is not None and boundary is not None:
        target = _normalize(_knn_vector(features))
        if _distance(target, centroid) > boundary:
            return None  # (c) centroid 거리 경계 초과
    return key


# --------------------------------------------------------------------------
# Layer 3: 최근접 K그룹 가중평균 blend + 예산 제약 그리디


def _blend_profile(features: PromptFeatures):
    """가장 가까운 K_NEAREST 그룹의 calibrate() 통계를 1/d^WEIGHT_POWER 로
    가중평균한 (weight_hat, mult_hat_ax31, score_hat_light, score_hat_ax31)."""

    target = _normalize(_knn_vector(features))
    dists = sorted(
        ((_distance(target, _GROUP_CENTROID[g]), g) for g in _ALL_GROUP_KEYS),
        key=lambda item: item[0],
    )
    nearest = dists[:_K_NEAREST]
    weights = [1.0 / (max(d, 1e-9) ** _WEIGHT_POWER) for d, _g in nearest]
    total = sum(weights)
    weights = [w / total for w in weights]

    weight_hat = sum(w * _GROUP_WEIGHT[g] for w, (_d, g) in zip(weights, nearest))
    mult_hat = sum(
        w * _GROUP_COST_MULTIPLIER[g][_AX31_MODEL_ID] for w, (_d, g) in zip(weights, nearest)
    )
    score_light = sum(
        w * _GROUP_SCORE[g][_LIGHT_MODEL_KEY] for w, (_d, g) in zip(weights, nearest)
    )
    score_ax31 = sum(
        w * _GROUP_SCORE[g][_AX31_MODEL_ID] for w, (_d, g) in zip(weights, nearest)
    )
    return weight_hat, mult_hat, score_light, score_ax31


def _plan_ood_batch(
    ood_features: Sequence[PromptFeatures],
    tier: str,
    policy: RoutingPolicy,
) -> List[str]:
    """Layer 1의 예산 그리디(v2.plan()/heuristic.plan_models)와 동일한 공식을
    OOD 항목들만의 하위 배치에 적용한다. 각 항목을 자기 혼자만의 그룹으로
    보고, light->ax31 승격만 후보로 삼는다(think 는 계속 금지)."""

    if not ood_features:
        return []

    profiles = [_blend_profile(item) for item in ood_features]
    weight_int = [int(round(p[0])) for p in profiles]

    baseline = sum(w * _MULT_SCALE for w in weight_int)
    cap = int(
        Decimal(baseline)
        * policy.tiers[tier].budget_multiplier
        * _TIER_TARGET_USAGE[tier]
    )
    cost = baseline

    candidates = []
    for index, (weight_hat, mult_hat, score_light, score_ax31) in enumerate(profiles):
        gain = score_ax31 - score_light
        delta_mult = mult_hat - _MULT_SCALE
        if gain <= 0 or delta_mult <= 0:
            continue  # v2.upgrade_order()와 동일한 필터: 이득 없는 승격은 후보에서 제외
        efficiency = gain / (weight_hat * delta_mult / _MULT_SCALE)
        candidates.append((efficiency, index))
    candidates.sort(key=lambda item: -item[0])

    # think 는 애초에 후보 목록에 없으므로(위에서 ax31 전이만 candidates에
    # 넣었다) _TIER_ALLOWS_THINK 를 여기서 참조할 필요가 없다.
    upgraded = [False] * len(ood_features)
    for _efficiency, index in candidates:
        weight_hat, mult_hat, _sl, _sa = profiles[index]
        delta = weight_int[index] * (mult_hat - _MULT_SCALE)
        if cost + delta <= cap:
            cost += delta
            upgraded[index] = True

    return [
        _AX31_MODEL_ID if flag else policy.light_model_id for flag in upgraded
    ]


def plan_models(
    features: Sequence[PromptFeatures],
    policy: RoutingPolicy,
    tier: str,
) -> List[str]:
    """Layer 1(실제 그룹, v4와 동일)과 Layer 3(OOD, 신규 blend 예산 그리디)를
    각각 자기 하위 배치로 독립적으로 예산 계획한 뒤 원래 순서로 합친다."""

    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")

    keys = [is_ood(item) for item in features]  # None 이면 OOD
    counts = Counter(key for key in keys if key is not None and key in _GROUP_WEIGHT)

    chosen = {key: policy.light_model_id for key in counts}
    if counts:
        multiplier = {key: _MULT_SCALE for key in counts}
        cost = sum(
            _GROUP_WEIGHT[key] * _MULT_SCALE * count for key, count in counts.items()
        )
        cap = int(
            Decimal(cost)
            * policy.tiers[tier].budget_multiplier
            * _TIER_TARGET_USAGE[tier]
        )
        allows_think = _TIER_ALLOWS_THINK[tier]
        for key, previous, model_id in _UPGRADE_ORDER:
            if key not in counts or chosen[key] != previous:
                continue
            if model_id == _THINK_MODEL and not allows_think:
                continue
            target = _GROUP_COST_MULTIPLIER[key].get(model_id)
            if target is None or target <= multiplier[key]:
                continue
            delta = _GROUP_WEIGHT[key] * (target - multiplier[key]) * counts[key]
            if cost + delta <= cap:
                cost += delta
                multiplier[key] = target
                chosen[key] = model_id

    ood_indices = [i for i, key in enumerate(keys) if key is None or key not in _GROUP_WEIGHT]
    ood_models = _plan_ood_batch([features[i] for i in ood_indices], tier, policy)

    result: List[Optional[str]] = [None] * len(features)
    for i, model_id in zip(ood_indices, ood_models):
        result[i] = model_id
    for i, key in enumerate(keys):
        if result[i] is None:
            result[i] = chosen[key]
    return result  # type: ignore[return-value]


def make_submission(
    inputs: InputBatch,
    policy: RoutingPolicy,
    tier: str,
    *,
    strategy: str = "prompt-heuristic-v5",
) -> Submission:
    if inputs.schema_version != policy.schema_version:
        raise ProtocolError("입력과 정책의 schema_version이 일치하지 않습니다.")
    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")
    if strategy != "prompt-heuristic-v5":
        raise ValueError(f"알 수 없는 v5 라우터 전략: {strategy}")
    models = plan_models(
        [extract_features(episode) for episode in inputs.episodes],
        policy,
        tier,
    )
    decisions = [
        Decision(episode.episode_id, model_id)
        for episode, model_id in zip(inputs.episodes, models)
    ]
    submission = Submission(
        schema_version=inputs.schema_version,
        challenge_id=inputs.challenge_id,
        policy_id=policy.policy_id,
        split=inputs.split,
        tier=tier,
        decisions=tuple(decisions),
    )
    return parse_submission(submission_to_dict(submission))


def _parser():
    import argparse

    parser = argparse.ArgumentParser(
        prog="router-run-v5",
        description="vNext5 (blend Layer 3) 라우터를 한 등급에 대해 실행합니다.",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tier", choices=TIERS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    import sys

    args = _parser().parse_args(argv)
    try:
        inputs = load_input(args.input)
        policy = (
            load_policy(args.policy)
            if args.policy is not None
            else load_bundled_policy()
        )
        submission = make_submission(inputs, policy, args.tier)
        write_submission_atomic(args.output, submission)
    except (OSError, ProtocolError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    print(f"OK: {args.tier} 제출 파일을 생성했습니다 (v5).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
