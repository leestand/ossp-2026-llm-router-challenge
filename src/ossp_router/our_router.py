# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""우리 팀의 제출 라우터 런타임 (순수 표준 라이브러리).

hash_regex.py(공식 baseline)의 artifact 포맷과 λ-threshold 탐색 구조를 계승한다.

  - 특징: dense feature 15개(format_spec 포함) + signed word 1/2-gram 해시 bin
  - 비용 예측: 릿지 회귀 head. log-cost intercept에는 학습 단계에서 분위수
    보정치가 이미 가산되어 있어 런타임은 그대로 적용만 한다.
  - 선택: select_models/fill_ax31_upgrades는 hash_regex와 동일한 배치
    Lagrangian 탐색. 컨테이너가 src/만 복사하므로 baselines/에 의존하지 않도록
    이 파일 안에 독립 구현했다.

주의: 컨테이너는 .dockerignore 허용목록 기준으로 파일을 복사하므로, 이 파일과
내장 artifact는 허용목록에 있어야 한다 (tests/test_repository_policy.py가 검사).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from importlib import resources
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .heuristic import episode_text, extract_features, write_submission_atomic
from .protocol import (
    MODEL_IDS,
    TIERS,
    Decision,
    Episode,
    InputBatch,
    ProtocolError,
    RoutingPolicy,
    Submission,
    load_bundled_policy,
    load_input,
    load_json,
    load_policy,
    parse_submission,
    policy_sha256,
    submission_to_dict,
)


ARTIFACT_TYPE = "ossp-our-router-v1"
FEATURE_VERSION = 1
DEFAULT_HASH_BINS = 256
MIN_HASH_BINS = 16
MAX_HASH_BINS = 16_384
PREMIUM_AX31_FILL_SAFETY_RATIO = 0.65
# 등급별 선택 가능 모델. fast/balanced는 axk1-think를 제외한다: 단일 문항
# 비용이 평가 배치가 작을수록 예산에서 차지하는 비중이 커져(balanced 기준
# n=868에서 22.6%, n=200에서 98.1%) 문항 하나가 예산 전체를 삼킬 수 있고,
# 제외해도 점수 손실이 없었다. premium은 think가 점수의 원천이라 유지하되
# 중첩 서브예산으로 방어한다. 기준선 라우터(heuristic._TIER_ALLOWS_THINK)와는
# 별개의 정책이다. 근거: notes/OUR_ROUTER_PROGRESS.md §10,
# notes/analysis/cowork/batch_size_sensitivity.py
_TIER_ALLOWED_MODELS = {
    "fast": ("ax31-light", "ax31"),
    "balanced": ("ax31-light", "ax31"),
    "premium": MODEL_IDS,
}
SYMBOLIC_THINK_SUBBUDGET_SHRINK = 0.5
# premium에서 symbolic-math x axk1-think 조합에만 적용하는 중첩 서브예산 축소
# 계수. 이 조합은 axk1-think 비용을 체계적으로 과소예측하는 것으로 확인되어,
# 조합 내부에 별도의 작은 예산 상한을 두고 가성비 순으로 재선별한다.
# make_submission의 symbolic_think_shrink_factor 인자로 조정할 수 있다.

# log-cost 선형식의 수치 안전장치: exp() 전에 로그값을 [-50, 50]으로 클램프해
# 오버플로를 막고, light <= ax31 <= think 비용 단조성을 최소 간격으로 강제한다.
_EXP_CLAMP = 50.0
_MONOTONE_EPSILON = 1e-12

_FNV_OFFSET = 14_695_981_039_346_656_037
_FNV_PRIME = 1_099_511_628_211
_UINT64_MASK = (1 << 64) - 1
_TOKEN = re.compile(r"[A-Za-z]+|[가-힣]+|\d+|[^\w\s]", re.UNICODE)

_FORMAL_REASONING = re.compile(
    r"\b(?:prove|derive|theorem|lemma|counterexample|induction|"
    r"증명|유도|정리|보조정리|반례|귀납)\b",
    re.IGNORECASE,
)
_PROGRAM_ANALYSIS = re.compile(
    r"```|\b(?:traceback|exception|complexity|big[- ]?o|"
    r"시간\s*복잡도|공간\s*복잡도|예외|스택\s*추적)\b",
    re.IGNORECASE,
)
_MULTI_CONSTRAINT = re.compile(
    r"\b(?:exactly|at least|at most|must|only|without|"
    r"정확히|이상|이하|반드시|오직|제외하고)\b",
    re.IGNORECASE,
)
_SIMPLE_TRANSFORM = re.compile(
    r"\b(?:summari[sz]e|rewrite|translate|list|extract|classify|categori[sz]e|"
    r"요약|바꾸|번역|나열|추출|분류|판별)\b",
    re.IGNORECASE,
)
# 출력 형식을 명시적으로 요구하는 프롬프트(JSON/표/글머리 기호/정확한 개수 등)는
# 형식을 맞추느라 출력이 구조화되고 길어지는 경향이 있어, 비용 예측의 보조
# 신호로 쓴다.
_FORMAT_SPEC = re.compile(
    r"\bJSON\b|\bmarkdown table\b|\bbullet points?\b|\bnumbered list\b|"
    r"\bexactly \d+\b|\bexactly [a-z]+ (?:items|words|sentences|lines)\b|"
    r"표로|목록으로|글머리\s*기호|정확히 \d+개|번호를 매겨|형식으로 (?:답|출력)",
    re.IGNORECASE,
)

DENSE_FEATURE_NAMES = (
    "log_character_count",
    "log_word_count",
    "log_sentence_count",
    "log_message_count",
    "hangul_ratio",
    "log_code_marker_count",
    "log_math_marker_count",
    "numeric_density",
    "long_context",
    "log_reasoning_marker_count",
    "formal_reasoning",
    "program_analysis",
    "log_multi_constraint_count",
    "simple_transform",
    "format_spec",
)


@dataclass(frozen=True)
class LinearHead:
    intercept: float
    coefficients: Tuple[float, ...]


@dataclass(frozen=True)
class OurArtifact:
    hash_bins: int
    feature_mean: Tuple[float, ...]
    feature_scale: Tuple[float, ...]
    score_heads: Mapping[str, LinearHead]
    log_cost_heads: Mapping[str, LinearHead]  # 분위수 보정이 이미 intercept에 반영됨
    tier_safety_ratios: Mapping[str, float]
    policy_id: str
    policy_digest: str
    training_summary: Mapping[str, Any]
    # pairwise 순위학습 head. select_models에서 penalty 항의 정렬 기준으로만
    # 쓰이고, 예산 총합 계산은 항상 log_cost_heads의 절대값 예측을 쓴다.
    # 비어 있으면 순위 항목에도 비용 예측을 그대로 쓴다.
    rank_heads: Mapping[str, LinearHead] = field(default_factory=dict)


@dataclass(frozen=True)
class RoutingPlan:
    submission: Submission
    predicted_budget_ratio: float
    safety_ratio: float
    ax31_fill_safety_ratio: Optional[float]


def _stable_hash(value: str) -> int:
    digest = _FNV_OFFSET
    for byte in value.encode("utf-8"):
        digest ^= byte
        digest = (digest * _FNV_PRIME) & _UINT64_MASK
    return digest


def _normalized_tokens(text: str) -> Tuple[str, ...]:
    result = []
    for token in _TOKEN.findall(text):
        normalized = token.casefold()
        if normalized.isdecimal():
            normalized = "<number>"
        result.append(normalized)
    return tuple(result)


def raw_feature_vector(episode: Episode, hash_bins: int) -> Tuple[float, ...]:
    """15개 dense feature + signed word 1-gram/2-gram 해시 bin."""

    if (
        isinstance(hash_bins, bool)
        or not isinstance(hash_bins, int)
        or not MIN_HASH_BINS <= hash_bins <= MAX_HASH_BINS
        or hash_bins & (hash_bins - 1)
    ):
        raise ValueError("hash_bins는 허용 범위의 2의 거듭제곱이어야 합니다.")
    features = extract_features(episode)
    text = episode_text(episode)
    dense = (
        math.log1p(features.character_count),
        math.log1p(features.word_count),
        math.log1p(features.sentence_count),
        math.log1p(features.message_count),
        features.hangul_ratio,
        math.log1p(features.code_marker_count),
        math.log1p(features.math_marker_count),
        features.numeric_density,
        float(features.long_context),
        math.log1p(features.reasoning_marker_count),
        float(bool(_FORMAL_REASONING.search(text))),
        float(bool(_PROGRAM_ANALYSIS.search(text))),
        math.log1p(len(_MULTI_CONSTRAINT.findall(text))),
        float(bool(_SIMPLE_TRANSFORM.search(text))),
        float(bool(_FORMAT_SPEC.search(text))),
    )
    bins = [0.0] * hash_bins
    tokens = _normalized_tokens(text)
    hashed_features = [f"w1:{token}" for token in tokens]
    hashed_features.extend(
        f"w2:{left}\x1f{right}" for left, right in zip(tokens, tokens[1:])
    )
    for value in hashed_features:
        digest = _stable_hash(value)
        index = digest & (hash_bins - 1)
        bins[index] += -1.0 if digest & (1 << 63) else 1.0
    norm = math.sqrt(sum(value * value for value in bins))
    if norm:
        bins = [value / norm for value in bins]
    return dense + tuple(bins)


# --- artifact 파싱 (hash_regex.py와 동일 패턴, ARTIFACT_TYPE만 다름) ----------

def _object(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ProtocolError(f"{label}은(는) JSON 객체여야 합니다.")
    return value


def _exact_keys(
    value: Mapping[str, Any],
    expected: Sequence[str],
    label: str,
    *,
    optional: Sequence[str] = (),
) -> None:
    allowed = set(expected) | set(optional)
    missing = sorted(set(expected) - set(value))
    extra = sorted(set(value) - allowed)
    if missing or extra:
        raise ProtocolError(f"{label} 필드 오류: 누락={missing}, 초과={extra}")


def _integer(value: Any, label: str, minimum: int, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not minimum <= value <= maximum
    ):
        raise ProtocolError(f"{label} 값이 허용 범위를 벗어났습니다.")
    return value


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ProtocolError(f"{label}은(는) 유한한 숫자여야 합니다.")
    result = float(value)
    if not math.isfinite(result):
        raise ProtocolError(f"{label}은(는) 유한한 숫자여야 합니다.")
    return result


def _vector(value: Any, length: int, label: str) -> Tuple[float, ...]:
    if not isinstance(value, list) or len(value) != length:
        raise ProtocolError(f"{label}은(는) 길이 {length}의 배열이어야 합니다.")
    return tuple(_number(item, f"{label}[{index}]") for index, item in enumerate(value))


def _head(value: Any, length: int, label: str) -> LinearHead:
    raw = _object(value, label)
    _exact_keys(raw, ("intercept", "coefficients"), label)
    return LinearHead(
        intercept=_number(raw["intercept"], f"{label}.intercept"),
        coefficients=_vector(raw["coefficients"], length, f"{label}.coefficients"),
    )


def parse_artifact(value: Any) -> OurArtifact:
    root = _object(value, "artifact")
    expected = (
        "artifact_type",
        "schema_version",
        "feature_version",
        "hash_algorithm",
        "hash_bins",
        "dense_feature_names",
        "model_ids",
        "policy_id",
        "policy_sha256",
        "feature_mean",
        "feature_scale",
        "score_heads",
        "log_cost_heads",
        "tier_safety_ratios",
        "training_summary",
    )
    _exact_keys(
        root, expected, "artifact", optional=("cost_prediction_mode", "rank_heads")
    )
    if root["artifact_type"] != ARTIFACT_TYPE:
        raise ProtocolError("지원하지 않는 artifact_type입니다.")
    if (
        _integer(root["schema_version"], "artifact.schema_version", 1, 1) != 1
        or _integer(
            root["feature_version"], "artifact.feature_version",
            FEATURE_VERSION, FEATURE_VERSION,
        ) != FEATURE_VERSION
    ):
        raise ProtocolError("지원하지 않는 artifact 버전입니다.")
    if root["hash_algorithm"] != "fnv1a64-signed-word-1-2":
        raise ProtocolError("지원하지 않는 feature hash 방식입니다.")
    hash_bins = _integer(
        root["hash_bins"], "artifact.hash_bins", MIN_HASH_BINS, MAX_HASH_BINS
    )
    if hash_bins & (hash_bins - 1):
        raise ProtocolError("artifact.hash_bins는 2의 거듭제곱이어야 합니다.")
    if root["dense_feature_names"] != list(DENSE_FEATURE_NAMES):
        raise ProtocolError("dense feature 정의가 현재 런타임과 다릅니다.")
    if root["model_ids"] != list(MODEL_IDS):
        raise ProtocolError("artifact.model_ids가 공개 정책 모델과 다릅니다.")
    length = len(DENSE_FEATURE_NAMES) + hash_bins
    mean = _vector(root["feature_mean"], length, "artifact.feature_mean")
    scale = _vector(root["feature_scale"], length, "artifact.feature_scale")
    if any(item <= 0 for item in scale):
        raise ProtocolError("artifact.feature_scale은 모두 0보다 커야 합니다.")
    score_raw = _object(root["score_heads"], "artifact.score_heads")
    cost_raw = _object(root["log_cost_heads"], "artifact.log_cost_heads")
    if set(score_raw) != set(MODEL_IDS) or set(cost_raw) != set(MODEL_IDS):
        raise ProtocolError("artifact 선형 head의 모델 집합이 올바르지 않습니다.")
    safety_raw = _object(root["tier_safety_ratios"], "artifact.tier_safety_ratios")
    if set(safety_raw) != set(TIERS):
        raise ProtocolError("artifact 등급별 안전계수가 완전하지 않습니다.")
    safety = {
        tier: _number(safety_raw[tier], f"artifact.tier_safety_ratios.{tier}")
        for tier in TIERS
    }
    if any(not 0 < value <= 1 for value in safety.values()):
        raise ProtocolError("artifact 안전계수는 0보다 크고 1 이하여야 합니다.")
    policy_id = root["policy_id"]
    policy_digest = root["policy_sha256"]
    if not isinstance(policy_id, str) or not policy_id:
        raise ProtocolError("artifact.policy_id가 올바르지 않습니다.")
    if (
        not isinstance(policy_digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", policy_digest) is None
    ):
        raise ProtocolError("artifact.policy_sha256가 올바르지 않습니다.")
    training_summary = _object(root["training_summary"], "artifact.training_summary")

    if root.get("cost_prediction_mode", "ridge_regression") != "ridge_regression":
        raise ProtocolError("지원하지 않는 cost_prediction_mode입니다.")

    rank_heads: Dict[str, LinearHead] = {}
    if "rank_heads" in root:
        rank_raw = _object(root["rank_heads"], "artifact.rank_heads")
        if set(rank_raw) != set(MODEL_IDS):
            raise ProtocolError("artifact.rank_heads의 모델 집합이 올바르지 않습니다.")
        rank_heads = {
            model_id: _head(rank_raw[model_id], length, f"rank_heads.{model_id}")
            for model_id in MODEL_IDS
        }

    return OurArtifact(
        hash_bins=hash_bins,
        feature_mean=mean,
        feature_scale=scale,
        score_heads={
            model_id: _head(score_raw[model_id], length, f"score_heads.{model_id}")
            for model_id in MODEL_IDS
        },
        log_cost_heads={
            model_id: _head(cost_raw[model_id], length, f"log_cost_heads.{model_id}")
            for model_id in MODEL_IDS
        },
        tier_safety_ratios=safety,
        policy_id=policy_id,
        policy_digest=policy_digest,
        training_summary=dict(training_summary),
        rank_heads=rank_heads,
    )


def load_artifact(path: Path) -> OurArtifact:
    return parse_artifact(load_json(path))


BUNDLED_ARTIFACT_RESOURCE = "our-router-artifact.v1.json"


def load_bundled_artifact() -> OurArtifact:
    try:
        text = (
            resources.files("ossp_router.resources")
            .joinpath(BUNDLED_ARTIFACT_RESOURCE)
            .read_text(encoding="utf-8")
        )
    except (OSError, UnicodeError) as exc:
        raise ProtocolError(f"내장 artifact 파일을 읽을 수 없습니다: {exc}") from exc
    return parse_artifact(json.loads(text))


def _linear(head: LinearHead, values: Sequence[float]) -> float:
    return head.intercept + math.fsum(
        coefficient * value for coefficient, value in zip(head.coefficients, values)
    )


def _standardized_features(episode: Episode, artifact: OurArtifact) -> Tuple[float, ...]:
    raw = raw_feature_vector(episode, artifact.hash_bins)
    return tuple(
        (value - mean) / scale
        for value, mean, scale in zip(raw, artifact.feature_mean, artifact.feature_scale)
    )


def predict_episode(
    episode: Episode,
    artifact: OurArtifact,
) -> Tuple[Mapping[str, float], Mapping[str, float]]:
    standardized = _standardized_features(episode, artifact)
    scores = {
        model_id: min(1.0, max(0.0, _linear(artifact.score_heads[model_id], standardized)))
        for model_id in MODEL_IDS
    }
    # log_cost_heads의 intercept에는 학습 단계에서 분위수 보정치가 이미 가산되어
    # 있으므로 런타임은 exp()만 적용한다.
    costs = {
        model_id: math.exp(
            min(_EXP_CLAMP, max(-_EXP_CLAMP, _linear(artifact.log_cost_heads[model_id], standardized)))
        )
        for model_id in MODEL_IDS
    }
    light = costs[MODEL_IDS[0]]
    costs[MODEL_IDS[1]] = max(costs[MODEL_IDS[1]], light * (1.0 + _MONOTONE_EPSILON))
    costs[MODEL_IDS[2]] = max(costs[MODEL_IDS[2]], costs[MODEL_IDS[1]] * (1.0 + _MONOTONE_EPSILON))
    return scores, costs


def predict_rank_scores(episode: Episode, artifact: OurArtifact) -> Mapping[str, float]:
    """순위학습 점수 예측. 학습 단계에서 각 모델의 head를 그 모델의 실제
    log-cost 분포(평균/표준편차)에 아핀 보정해뒀으므로, 여기서도
    log_cost_heads와 동일하게 exp()를 적용하면 세 모델의 점수가 costs와 같은
    절대 단위에서 비교 가능해진다. 보정은 단조변환이라 pairwise 학습이 정한
    순서는 그대로 보존된다."""
    if not artifact.rank_heads:
        raise ProtocolError("artifact에 순위학습 head가 없어 predict_rank_scores를 쓸 수 없습니다.")
    standardized = _standardized_features(episode, artifact)
    return {
        model_id: math.exp(
            min(_EXP_CLAMP, max(-_EXP_CLAMP, _linear(artifact.rank_heads[model_id], standardized)))
        )
        for model_id in MODEL_IDS
    }


# --- 배치 Lagrangian 선택 (hash_regex와 동일 로직, 독립 구현) -----------------

# penalty 이분탐색 파라미터: 상한 배증 한계와 고정 반복 횟수.
_PENALTY_UPPER_BOUND = 2**60
_BISECTION_STEPS = 80


def _minimize_penalty(choose, cap: float):
    """choose(penalty)의 총 예측비용이 cap 이하가 되는 최소 penalty를 찾는다.

    penalty=0에서 시작해 cap을 넘으면 상한을 배증하며 구간을 잡고, 고정 횟수의
    이분탐색으로 좁힌다. 탐색이 끝나도 cap을 넘으면 마지막 결과를 그대로
    반환하며, 그 경우의 폴백은 호출부가 결정한다.
    """
    selected, total = choose(0.0)
    if total <= cap:
        return selected, total
    low, high = 0.0, 1.0
    selected, total = choose(high)
    while total > cap and high < _PENALTY_UPPER_BOUND:
        low, high = high, high * 2.0
        selected, total = choose(high)
    for _ in range(_BISECTION_STEPS):
        middle = (low + high) / 2.0
        candidate, candidate_total = choose(middle)
        if candidate_total <= cap:
            high = middle
            selected, total = candidate, candidate_total
        else:
            low = middle
    return selected, total


def select_models(
    predicted_scores: Sequence[Mapping[str, float]],
    predicted_costs: Sequence[Mapping[str, float]],
    *,
    budget_multiplier: float,
    safety_ratio: float,
    predicted_rank_scores: Optional[Sequence[Mapping[str, float]]] = None,
    allowed_models: Optional[Sequence[str]] = None,
) -> Tuple[Tuple[str, ...], float]:
    """배치 Lagrangian 모델 선택.

    predicted_rank_scores를 주면 문항별 선택 기준(penalty 항)만 순위 점수로
    바꾸고, 예산 총합과 cap 계산은 항상 predicted_costs(절대값 예측)를 쓴다.
    생략하면 순위 항목에도 predicted_costs를 그대로 쓴다."""
    if len(predicted_scores) != len(predicted_costs) or not predicted_scores:
        raise ValueError("예측 score와 cost는 같은 길이의 비어 있지 않은 배열이어야 합니다.")
    if predicted_rank_scores is not None and len(predicted_rank_scores) != len(predicted_scores):
        raise ValueError("predicted_rank_scores는 predicted_scores와 길이가 같아야 합니다.")
    light_total = math.fsum(row[MODEL_IDS[0]] for row in predicted_costs)
    effective_ratio = max(1.0, budget_multiplier * safety_ratio)
    cap = light_total * effective_ratio
    ranking_rows = predicted_rank_scores if predicted_rank_scores is not None else predicted_costs
    # 등급별 후보 축소. 타이브레이크는 후보 목록이 아니라 MODEL_IDS 순서를
    # 기준으로 유지해, 후보를 줄여도 남은 모델 간 우선순위가 변하지 않는다.
    candidates = MODEL_IDS if allowed_models is None else tuple(allowed_models)
    if not candidates or any(model_id not in MODEL_IDS for model_id in candidates):
        raise ValueError("allowed_models는 MODEL_IDS의 비어 있지 않은 부분집합이어야 합니다.")
    if MODEL_IDS[0] not in candidates:
        raise ValueError("allowed_models에는 light 모델이 반드시 포함되어야 합니다.")

    def choose(penalty: float) -> Tuple[Tuple[str, ...], float]:
        selected = []
        for scores, costs, rank_scores in zip(predicted_scores, predicted_costs, ranking_rows):
            model_id = max(
                candidates,
                key=lambda candidate: (
                    scores[candidate] - penalty * rank_scores[candidate] / light_total,
                    -MODEL_IDS.index(candidate),
                ),
            )
            selected.append(model_id)
        total = math.fsum(costs[m] for costs, m in zip(predicted_costs, selected))
        return tuple(selected), total

    selected, total = _minimize_penalty(choose, cap)
    if total > cap:
        selected = tuple(MODEL_IDS[0] for _ in predicted_scores)
        total = light_total
    return selected, total / light_total


def fill_ax31_upgrades(
    selected: Sequence[str],
    predicted_scores: Sequence[Mapping[str, float]],
    predicted_costs: Sequence[Mapping[str, float]],
    *,
    budget_multiplier: float,
    safety_ratio: float,
) -> Tuple[Tuple[str, ...], float]:
    if (
        len(selected) != len(predicted_scores)
        or len(selected) != len(predicted_costs)
        or not selected
    ):
        raise ValueError("선택과 예측 배열은 같은 길이의 비어 있지 않은 배열이어야 합니다.")
    if any(model_id not in MODEL_IDS for model_id in selected):
        raise ValueError("선택 배열에 알 수 없는 모델이 있습니다.")
    if not 0 < safety_ratio <= 1:
        raise ValueError("AX31 fill 안전계수는 0보다 크고 1 이하여야 합니다.")

    light_id, ax31_id, _premium_id = MODEL_IDS
    light_total = math.fsum(row[light_id] for row in predicted_costs)
    current_total = math.fsum(
        costs[m] for costs, m in zip(predicted_costs, selected)
    )
    cap = max(current_total, light_total * max(1.0, budget_multiplier * safety_ratio))

    def choose(penalty: float) -> Tuple[Tuple[str, ...], float]:
        filled = []
        for model_id, scores, costs in zip(selected, predicted_scores, predicted_costs):
            if model_id != light_id:
                filled.append(model_id)
                continue
            incremental_score = scores[ax31_id] - scores[light_id]
            incremental_cost = costs[ax31_id] - costs[light_id]
            if incremental_score - penalty * incremental_cost / light_total > 0:
                filled.append(ax31_id)
            else:
                filled.append(light_id)
        total = math.fsum(costs[m] for costs, m in zip(predicted_costs, filled))
        return tuple(filled), total

    filled, total = _minimize_penalty(choose, cap)
    if total > cap:
        return tuple(selected), current_total / light_total
    return filled, total / light_total


def _shrink_symbolic_think_subset(
    selected: Sequence[str],
    predicted_scores: Sequence[Mapping[str, float]],
    predicted_costs: Sequence[Mapping[str, float]],
    subset_indices: Sequence[int],
    shrink_factor: float,
    light_total: float,
) -> Tuple[str, ...]:
    """premium의 symbolic-math x axk1-think 선택 집합에만 적용하는 중첩
    서브예산 재선별. select_models와 같은 이분탐색 구조를 이 부분집합에만
    적용하며, 각 문항의 (예측점수, 예측비용) 값만으로 판정하므로 입력 순서와
    무관하다(셔플해도 결과 동일). 서브예산 = 이 집합이 현재 쓰는 예측비용 합
    x shrink_factor."""

    result = list(selected)
    if not subset_indices:
        return tuple(result)

    ax31_id, think_id = MODEL_IDS[1], MODEL_IDS[2]
    current_total = math.fsum(predicted_costs[i][think_id] for i in subset_indices)
    cap = current_total * shrink_factor

    def choose(penalty: float) -> Tuple[List[int], float]:
        kept = []
        for i in subset_indices:
            scores_i = predicted_scores[i]
            costs_i = predicted_costs[i]
            incremental_score = scores_i[think_id] - scores_i[ax31_id]
            incremental_cost = costs_i[think_id] - costs_i[ax31_id]
            if incremental_score - penalty * incremental_cost / light_total > 0:
                kept.append(i)
        total = math.fsum(predicted_costs[i][think_id] for i in kept)
        return kept, total

    kept, total = _minimize_penalty(choose, cap)
    if total > cap:
        kept = []

    kept_set = set(kept)
    for i in subset_indices:
        if i not in kept_set:
            result[i] = ax31_id
    return tuple(result)


def make_submission(
    inputs: InputBatch,
    policy: RoutingPolicy,
    artifact: OurArtifact,
    tier: str,
    *,
    symbolic_think_shrink_factor: float = SYMBOLIC_THINK_SUBBUDGET_SHRINK,
    use_rank_scores: Optional[bool] = None,
) -> RoutingPlan:
    if inputs.schema_version != policy.schema_version:
        raise ProtocolError("입력과 정책의 schema_version이 일치하지 않습니다.")
    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")
    if artifact.policy_id != policy.policy_id:
        raise ProtocolError("artifact와 정책의 policy_id가 다릅니다.")
    if artifact.policy_digest != policy_sha256(policy):
        raise ProtocolError("artifact와 현재 정책의 SHA-256이 다릅니다.")
    predictions = [
        predict_episode(episode, artifact) for episode in inputs.episodes
    ]
    scores = [item[0] for item in predictions]
    costs = [item[1] for item in predictions]
    # 기본값: artifact에 rank_heads가 있으면 순위학습을 사용한다.
    resolved_use_rank_scores = use_rank_scores if use_rank_scores is not None else bool(artifact.rank_heads)
    rank_scores = None
    if resolved_use_rank_scores:
        rank_scores = [predict_rank_scores(episode, artifact) for episode in inputs.episodes]
    safety = artifact.tier_safety_ratios[tier]
    selected, ratio = select_models(
        scores, costs,
        budget_multiplier=float(policy.tiers[tier].budget_multiplier),
        safety_ratio=safety,
        predicted_rank_scores=rank_scores,
        allowed_models=_TIER_ALLOWED_MODELS[tier],
    )
    fill_safety = None
    if tier == "premium":
        fill_safety = PREMIUM_AX31_FILL_SAFETY_RATIO
        selected, ratio = fill_ax31_upgrades(
            selected, scores, costs,
            budget_multiplier=float(policy.tiers[tier].budget_multiplier),
            safety_ratio=fill_safety,
        )
        # symbolic-math x axk1-think 선택분에만 중첩 서브예산을 적용해
        # 가성비가 낮은 문항만 ax31로 되돌린다.
        light_total = math.fsum(row[MODEL_IDS[0]] for row in costs)
        subset_indices = [
            index
            for index, (episode, model_id) in enumerate(zip(inputs.episodes, selected))
            if model_id == MODEL_IDS[2] and extract_features(episode).main_type == "symbolic-math"
        ]
        selected = _shrink_symbolic_think_subset(
            selected, scores, costs, subset_indices,
            symbolic_think_shrink_factor, light_total,
        )
        # 절약된 예산은 다른 문항의 light->ax31 승격에 재사용한다.
        selected, ratio = fill_ax31_upgrades(
            selected, scores, costs,
            budget_multiplier=float(policy.tiers[tier].budget_multiplier),
            safety_ratio=fill_safety,
        )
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
    return RoutingPlan(
        submission=parse_submission(submission_to_dict(submission)),
        predicted_budget_ratio=ratio,
        safety_ratio=safety,
        ax31_fill_safety_ratio=fill_safety,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="우리 팀 4단계 파이프라인 라우터")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tier", choices=TIERS, required=True)
    parser.add_argument("--artifact", type=Path, help="생략 시 내장 artifact(resources/) 사용")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        inputs = load_input(args.input)
        policy = load_policy(args.policy) if args.policy is not None else load_bundled_policy()
        artifact = load_artifact(args.artifact) if args.artifact is not None else load_bundled_artifact()
        plan = make_submission(inputs, policy, artifact, args.tier)
        write_submission_atomic(args.output, plan.submission)
    except (OSError, ProtocolError, ValueError, json.JSONDecodeError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    safety_message = f"기본 안전계수 {plan.safety_ratio:.4f}"
    if plan.ax31_fill_safety_ratio is not None:
        safety_message += f", AX31 fill 안전계수 {plan.ax31_fill_safety_ratio:.4f}"
    print(
        f"OK: {args.tier} 제출 파일을 생성했습니다 "
        f"(예측 비용 비율 {plan.predicted_budget_ratio:.6f}, {safety_message})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
