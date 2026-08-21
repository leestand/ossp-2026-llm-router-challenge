# SPDX-FileCopyrightText: Copyright 2026 SK TELECOM CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""vNext6: v5(개별 항목 점수 예측, 실패)의 대안 -- 예측을 아예 하지 않는다.

Layer 1/2 -- v4 와 완전히 동일 (routing_tables_v6 는 v4와 값이 100% 같은
LENGTH_BOUNDS/GROUP_WEIGHT/GROUP_COST_MULTIPLIER/UPGRADE_ORDER/FEATURE_MEAN/
STD/GROUP_CENTROID/GROUP_DIST_PERCENTILE/FAMILY_LENGTH_FENCE 를 담고 있다.
MIN_CENTROID_SAMPLES=20, CENTROID_PERCENTILE=98 도 그대로).

Layer 3 -- 완전히 다시 씀 (v5와 반대 방향)
    v5는 OOD 항목마다 "이 항목의 예상 점수/비용이 얼마일지"를 K=3 그룹
    가중평균으로 새로 예측했다 -- 그 예측 오차(MAE 0.30)가 실제 신호
    (0.05~0.2)보다 커서 train에서도 dev에서도 v4보다 나빠졌다.

    v6는 아무것도 예측하지 않는다. 첨부됐던 원래 diff(design_groups.diff)의
    발상 그대로: OOD 항목을 가장 가까운 그룹 "1개"에 통째로 편입시켜서, 그
    그룹의 기존 멤버들과 똑같이 취급한다. 새 통계도, 새 가중치도 없다 -- 그
    항목은 그냥 그 그룹의 UPGRADE_ORDER 순번, 그 그룹의 GROUP_WEIGHT/
    GROUP_COST_MULTIPLIER를 그대로 물려받는다.

    이 덕분에 plan_models()는 heuristic.py(v2)의 원래 단일 배치 예산 루프와
    구조가 완전히 같아진다 -- 그룹이 없는 항목을 배제하는 대신 "가장 가까운
    그룹으로 대체"할 뿐이다. v3/v4/v5에 있던 "OOD 전용 서브배치/Layer 3
    고정정책/블렌드 예산 계산"이 통째로 필요 없어졌다: 모든 항목이 (원래
    자기 그룹이든 재배정된 그룹이든) 하나의 배치, 하나의 예산 캡을 공유한다.
"""

from __future__ import annotations

import math
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from . import routing_tables_v6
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
_THINK_MODEL = "axk1-think"

_LENGTH_BOUNDS = routing_tables_v6.LENGTH_BOUNDS
_GROUP_WEIGHT = routing_tables_v6.GROUP_WEIGHT
_GROUP_COST_MULTIPLIER = routing_tables_v6.GROUP_COST_MULTIPLIER
_UPGRADE_ORDER = routing_tables_v6.UPGRADE_ORDER
_FEATURE_MEAN = routing_tables_v6.FEATURE_MEAN
_FEATURE_STD = routing_tables_v6.FEATURE_STD
_GROUP_CENTROID = routing_tables_v6.GROUP_CENTROID
_GROUP_DIST_PERCENTILE = routing_tables_v6.GROUP_DIST_PERCENTILE
_FAMILY_LENGTH_FENCE = routing_tables_v6.FAMILY_LENGTH_FENCE
_MULT_SCALE = routing_tables_v6.MULT_SCALE

_TIER_ALLOWS_THINK = {"fast": False, "balanced": False, "premium": False}
_TIER_TARGET_USAGE = {
    "fast": Decimal("0.85"),
    "balanced": Decimal("0.80"),
    "premium": Decimal("0.85"),
}

_ALL_GROUP_KEYS = sorted(_GROUP_CENTROID)


def group_key(features: PromptFeatures) -> Optional[Tuple[str, int]]:
    """Layer 1 그룹 배정 (규칙 매칭 + 길이 밴드). v4와 동일."""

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
    """Layer 2 게이트. heuristic_v4.is_ood 와 완전히 동일한 로직 (진단/보고용).
    실제 라우팅에는 resolved_group_key() 를 쓴다."""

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


def _nearest_single_group(features: PromptFeatures) -> Tuple[str, int]:
    """가장 가까운 그룹 1개 (예측 없음, 편입만). _ALL_GROUP_KEYS 는 24개
    그룹 전부를 커버하므로 항상 실제 그룹을 돌려준다 (None 없음)."""

    target = _normalize(_knn_vector(features))
    best_key, best_dist = None, None
    for g in _ALL_GROUP_KEYS:
        d = _distance(target, _GROUP_CENTROID[g])
        if best_dist is None or d < best_dist:
            best_key, best_dist = g, d
    return best_key


def resolved_group_key(features: PromptFeatures) -> Tuple[str, int]:
    """Layer 1 그룹이 있고 Layer 2를 통과하면 그 그룹, 아니면(=OOD) 가장
    가까운 그룹으로 편입 -- 첨부 diff의 word-problem nearest-centroid
    재배정과 같은 발상을, Layer 2 OOD 판정 전체(규칙 미매치/길이 fence/
    centroid p98)로 일반화한 것."""

    key = is_ood(features)
    if key is not None:
        return key
    return _nearest_single_group(features)


def plan_models(
    features: Sequence[PromptFeatures],
    policy: RoutingPolicy,
    tier: str,
) -> List[str]:
    """v2.heuristic.plan_models 와 구조가 완전히 동일한 단일 배치 예산 루프.
    유일한 차이: group_key() 대신 resolved_group_key() 를 써서 OOD 항목도
    항상 실제 그룹에 편입된 채로 이 루프에 들어온다 (별도 서브배치 없음)."""

    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")

    keys = [resolved_group_key(item) for item in features]
    counts = Counter(key for key in keys if key in _GROUP_WEIGHT)
    if not counts:
        return [policy.light_model_id for _item in features]

    chosen = {key: policy.light_model_id for key in counts}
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
    return [chosen.get(key, policy.light_model_id) for key in keys]


def make_submission(
    inputs: InputBatch,
    policy: RoutingPolicy,
    tier: str,
    *,
    strategy: str = "prompt-heuristic-v6",
) -> Submission:
    if inputs.schema_version != policy.schema_version:
        raise ProtocolError("입력과 정책의 schema_version이 일치하지 않습니다.")
    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")
    if strategy != "prompt-heuristic-v6":
        raise ValueError(f"알 수 없는 v6 라우터 전략: {strategy}")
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
        prog="router-run-v6",
        description="vNext6 (nearest-1-group 편입) 라우터를 한 등급에 대해 실행합니다.",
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
    print(f"OK: {args.tier} 제출 파일을 생성했습니다 (v6).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
