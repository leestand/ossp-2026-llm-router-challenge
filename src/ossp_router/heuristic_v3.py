# SPDX-FileCopyrightText: Copyright 2026 SK TELECOM CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""vNext3: v2 규칙 위에 3-layer OOD(분포 밖) 탐지 + 보수적 라우팅을 얹은 실험용
라우터. src/ossp_router/heuristic.py (v2, 수정 금지)는 그대로 두고 별도 모듈로
쌓는다.

Layer 1 -- 기존 규칙 경로 (변경 없음)
    heuristic.classify_main_type 8개 규칙 중 하나가 걸리고, 길이가 학습된
    L0/L1/L2 밴드 안이면 그대로 heuristic 의 24그룹 구조 -> UPGRADE_ORDER 를
    따른다. 이 파일은 classify_main_type/extract_features/PromptFeatures를
    heuristic.py 에서 직접 import 해서 쓸 뿐, 재구현하지 않는다.

Layer 2 -- OOD 탐지 (신규, is_ood() 참고)
    a) 8개 규칙이 전부 안 걸림 (main_type == UNKNOWN). heuristic.group_key 가
       None 을 돌려주는 것과 동치다.
    b) 길이가 그 유형의 train 분포 Tukey far-out fence(Q3 + 3*IQR)를 넘음.
       (참고: 이번 train/dev 에는 word-problem이 조용히 초장문을 삼키는 catch-all
       현상 자체가 없다 -- design_groups_v3.py 실행 결과 8개 유형 중 7개가 fence를
       하나도 안 넘고, competition-math 에서만 1건 넘는다. 그래도 미래 분포
       이동에 대비한 방어선으로 유지한다.)
    c) [신규] 정규화된 5차원 feature 공간에서, 배정된 그룹의 centroid 까지의
       거리가 그 그룹 자신의 train 내부 p95 거리를 넘음.

Layer 3 -- type-agnostic 보수적 라우팅 (신규, _layer3_route() 참고)
    OOD로 판정된 프롬프트는 그룹 이름을 쓰지 않고 tier별 고정 정책을 쓴다.
      fast     -> 항상 policy.light_model_id (무조건 안전 쪽)
      balanced -> code_marker_count>=1 또는 math_marker_count>=4 면 ax31,
                  아니면 light. 임계치 근거는 design_groups_v3.py 의
                  OOD_CODE_MARKER_THRESHOLD/OOD_MATH_MARKER_THRESHOLD 주석 참고.
      premium  -> 항상 ax31 (think 계열은 v2와 마찬가지로 계속 금지)
    OOD 항목은 calibrate 된 비용표가 없으므로 budget-aware 승격 루프(Layer 1의
    plan_models 예산 최적화)에서 완전히 제외하고 별도로 배정한다 -- 즉 예산
    계산은 비-OOD 항목만으로 이뤄지며, OOD 항목의 비용은 추정하지 않는다.
"""

from __future__ import annotations

import math
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from . import routing_tables_v3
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

_LENGTH_BOUNDS = routing_tables_v3.LENGTH_BOUNDS
_GROUP_WEIGHT = routing_tables_v3.GROUP_WEIGHT
_GROUP_COST_MULTIPLIER = routing_tables_v3.GROUP_COST_MULTIPLIER
_UPGRADE_ORDER = routing_tables_v3.UPGRADE_ORDER
_FEATURE_MEAN = routing_tables_v3.FEATURE_MEAN
_FEATURE_STD = routing_tables_v3.FEATURE_STD
_GROUP_CENTROID = routing_tables_v3.GROUP_CENTROID
_GROUP_DIST_P95 = routing_tables_v3.GROUP_DIST_P95
_FAMILY_LENGTH_FENCE = routing_tables_v3.FAMILY_LENGTH_FENCE

# heuristic.py 와 동일한 값 (v2 정책 그대로): 비용을 추정할 수 없는 think 모델은
# 어느 tier도 쓰지 않는다.
_TIER_ALLOWS_THINK = {"fast": False, "balanced": False, "premium": False}
_TIER_TARGET_USAGE = {
    "fast": Decimal("0.85"),
    "balanced": Decimal("0.80"),
    "premium": Decimal("0.85"),
}
_MULT_SCALE = routing_tables_v3.MULT_SCALE

# Layer 3 balanced tier 임계치. 실측 근거는
# notes/analysis/design_groups_v3.py 의 OOD_CODE_MARKER_THRESHOLD/
# OOD_MATH_MARKER_THRESHOLD 주석 (train 1760문항 기준 code>=1 은 code-trace
# 100%/기타 최대 25%, math>=4 는 code-trace 69.3%/symbolic-math 50.6%/
# competition-math 45.8% 를 잡아내고 korean-reading/logic-puzzle 은 0~0.3%).
OOD_CODE_MARKER_THRESHOLD = 1
OOD_MATH_MARKER_THRESHOLD = 4


def group_key(features: PromptFeatures) -> Optional[Tuple[str, int]]:
    """Layer 1 그룹 배정. heuristic.group_key 와 로직은 완전히 동일하고,
    v3 전용(내용은 v2와 동일한) 상수 모듈만 가리킨다."""

    bounds = _LENGTH_BOUNDS.get(features.main_type)
    if bounds is None:
        return None
    lower, upper = bounds
    characters = features.character_count
    band = 0 if characters <= lower else (1 if characters <= upper else 2)
    return (features.main_type, band)


def _knn_vector(features: PromptFeatures) -> Tuple[float, float, float, float, float]:
    """design_groups_v3.py 가 centroid를 학습할 때 쓴 것과 동일한 5차원
    raw feature. PromptFeatures 가 이미 계산해 둔 값을 그대로 쓴다."""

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
    """Layer 2 게이트. OOD 가 아니면 Layer 1 그룹 키를, OOD 면 None 을 돌려준다.

    (a) 규칙 미매칭은 group_key 가 None 인 것과 동치이므로 별도 분기가 필요
    없다. (b)/(c) 는 group_key 가 있는 경우에만 의미가 있다.
    """

    key = group_key(features)
    if key is None:
        return None  # (a) UNKNOWN
    fence = _FAMILY_LENGTH_FENCE.get(features.main_type)
    if fence is not None and features.character_count > fence:
        return None  # (b) 길이 fence 초과
    centroid = _GROUP_CENTROID.get(key)
    p95 = _GROUP_DIST_P95.get(key)
    if centroid is not None and p95 is not None:
        target = _normalize(_knn_vector(features))
        if _distance(target, centroid) > p95:
            return None  # (c) nearest-centroid p95 초과
    return key


def _layer3_route(features: PromptFeatures, tier: str, policy: RoutingPolicy) -> str:
    """OOD 프롬프트용 type-agnostic 보수적 라우팅."""

    if tier == "fast":
        return policy.light_model_id
    if tier == "premium":
        return _AX31_MODEL_ID
    # balanced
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
    """heuristic.plan_models 와 같은 구조지만, OOD 항목은 budget-aware 승격
    루프에서 완전히 빼서 Layer 3 고정 정책으로 따로 배정한다.
    """

    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")

    keys = [is_ood(item) for item in features]  # None 이면 그 인덱스는 OOD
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
    strategy: str = "prompt-heuristic-v3",
) -> Submission:
    """v2 heuristic.make_submission 과 동일한 구조의 v3 전용 제출 생성."""

    if inputs.schema_version != policy.schema_version:
        raise ProtocolError("입력과 정책의 schema_version이 일치하지 않습니다.")
    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")
    if strategy != "prompt-heuristic-v3":
        raise ValueError(f"알 수 없는 v3 라우터 전략: {strategy}")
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
        prog="router-run-v3",
        description="vNext3 (3-layer OOD 대응) 라우터를 한 등급에 대해 실행합니다.",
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
    print(f"OK: {args.tier} 제출 파일을 생성했습니다 (v3).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
