# SPDX-FileCopyrightText: Copyright 2026 SK TELECOM CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""vNext4: v3(3-layer OOD 라우팅, 수정 금지) 위에 두 가지 안정화를 더한
실험용 라우터. Layer 1/3 구조는 v3와 완전히 동일하고, Layer 2-c(centroid
거리 검사)만 두 가지로 바뀐다.

  1. MIN_CENTROID_SAMPLES: routing_tables_v4.GROUP_DIST_PERCENTILE 은
     design_groups_v4.py 가 train 표본이 부족한 그룹(경계값과 근거는
     design_groups_v4.py 상단 주석 참고 -- competition-math 세 그룹만 n=8)을
     아예 빼고 생성한다. 이 파일은 그 사실을 몰라도 된다: is_ood() 가
     `.get()` 으로 조회해서, 키가 없으면 Layer 2-c를 그냥 건너뛴다.
  2. CENTROID_PERCENTILE: 남은 그룹의 경계가 p95(v3) 대신
     routing_tables_v4.CENTROID_PERCENTILE(생성 시점 값)로 계산되어 있다.
     이 파일은 부호(초과 여부)만 비교하므로 값이 뭐든 그대로 동작한다.

Layer 1/Layer 3 로직은 heuristic_v3.py 와 1:1 동일하다 (재구현하지 않고 같은
구조를 유지 -- 차이가 나면 "무엇을 바꿨는지"가 불분명해지므로 의도적으로
그대로 둔다). 유일한 차이는 참조하는 테이블 모듈과 Layer 2-c 상수 이름이다.
"""

from __future__ import annotations

import math
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from . import routing_tables_v4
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
_AX31_MODEL_ID = "ax31"
_THINK_MODEL = "axk1-think"

_LENGTH_BOUNDS = routing_tables_v4.LENGTH_BOUNDS
_GROUP_WEIGHT = routing_tables_v4.GROUP_WEIGHT
_GROUP_COST_MULTIPLIER = routing_tables_v4.GROUP_COST_MULTIPLIER
_UPGRADE_ORDER = routing_tables_v4.UPGRADE_ORDER
_FEATURE_MEAN = routing_tables_v4.FEATURE_MEAN
_FEATURE_STD = routing_tables_v4.FEATURE_STD
_GROUP_CENTROID = routing_tables_v4.GROUP_CENTROID
_GROUP_DIST_PERCENTILE = routing_tables_v4.GROUP_DIST_PERCENTILE  # p95(v3) 또는 p99
_FAMILY_LENGTH_FENCE = routing_tables_v4.FAMILY_LENGTH_FENCE

_TIER_ALLOWS_THINK = {"fast": False, "balanced": False, "premium": False}
_TIER_TARGET_USAGE = {
    "fast": Decimal("0.85"),
    "balanced": Decimal("0.80"),
    "premium": Decimal("0.85"),
}
_MULT_SCALE = routing_tables_v4.MULT_SCALE

# v3와 동일 (Layer 3 튜닝은 이번 실험 범위 밖).
OOD_CODE_MARKER_THRESHOLD = 1
OOD_MATH_MARKER_THRESHOLD = 4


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
    """Layer 2 게이트. (c)는 GROUP_DIST_PERCENTILE 에 그룹 키가 있을 때만
    적용된다 -- 표본 부족으로 빠진 그룹은 자동으로 (c) 미적용이 된다."""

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


def _layer3_route(features: PromptFeatures, tier: str, policy: RoutingPolicy) -> str:
    if tier == "fast":
        return policy.light_model_id
    if tier == "premium":
        return _AX31_MODEL_ID
    if (
        features.code_marker_count >= OOD_CODE_MARKER_THRESHOLD
        or features.math_marker_count >= OOD_MATH_MARKER_THRESHOLD
    ):
        return _AX31_MODEL_ID
    return policy.light_model_id


def plan_models(
    features: Sequence[PromptFeatures],
    policy: RoutingPolicy,
    tier: str,
) -> List[str]:
    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")

    keys = [is_ood(item) for item in features]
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

    result = []
    for key, item in zip(keys, features):
        if key is not None and key in _GROUP_WEIGHT:
            result.append(chosen[key])
        else:
            result.append(_layer3_route(item, tier, policy))
    return result


def make_submission(
    inputs: InputBatch,
    policy: RoutingPolicy,
    tier: str,
    *,
    strategy: str = "prompt-heuristic-v4",
) -> Submission:
    if inputs.schema_version != policy.schema_version:
        raise ProtocolError("입력과 정책의 schema_version이 일치하지 않습니다.")
    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")
    if strategy != "prompt-heuristic-v4":
        raise ValueError(f"알 수 없는 v4 라우터 전략: {strategy}")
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
        prog="router-run-v4",
        description="vNext4 (안정화된 3-layer OOD 대응) 라우터를 한 등급에 대해 실행합니다.",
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
    print(f"OK: {args.tier} 제출 파일을 생성했습니다 (v4).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
