# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""우리 팀의 4단계 파이프라인 런타임 (Stage A-C, 순수 표준 라이브러리).

hash_regex.py(공식 baseline)의 artifact 포맷/λ-threshold 로직을 그대로 계승하되:
  - Stage A: dense feature 14개 -> 15개 (format_spec 추가)
  - Stage B+: 비용 head의 log-cost intercept에 이미 분위수 보정치가 가산된
    artifact를 받는다 (보정은 학습 스크립트에서 완료, 런타임은 그대로 적용만)
  - Stage C: select_models/fill_ax31_upgrades는 hash_regex와 동일 로직
    (모델 독립적인 배치 Lagrangian 탐색이라 특징 차원과 무관 -- 다만 컨테이너가
    src/만 복사하므로 baselines/에 의존하지 않도록 이 파일 안에 다시 구현)

컨테이너 패키징 경고(REVIEW_GUIDE 참조): 이 파일은 src/ossp_router/ 안에 있어야
하고, .dockerignore 허용목록에 새로 등록해야 이미지에 포함된다. 등록 전까지는
로컬에서만 동작하고 컨테이너에서는 조용히 ImportError가 날 수 있다.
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
# 제출 경로의 모델 허용 정책. heuristic._TIER_ALLOWS_THINK와 premium에서 값이
# 다른데, 중복이 아니라 설계 차이다. our_router는 문항 단위 선택이라 premium에서
# think가 점수의 원천이며(dev 124개, 중첩 서브예산으로 방어), our_router는
# heuristic.plan_models를 호출하지 않는다 -- 임포트하는 것은 특징 추출 함수뿐이다.
#
# 등급별 선택 가능 모델. axk1-think는 단일 문항 비용이 balanced 예산의 최대
# 22.6%(n=868), 98.1%(n=200)를 차지해 작은 배치에서 예산 전체를 삼킬 수 있다
# (notes/analysis/cowork/batch_size_sensitivity.py).
#   balanced: 측정된 위험 감소(신뢰구간 비겹침) + 점수 +0.0046 -- think로 가던
#             예산을 light->ax31 승격에 쓰는 편이 두 축 모두 낫다.
#   fast:     위험 감소가 측정된 것이 아니라, 구성 의존 노출을 제거한 것이다.
#             dev fast는 think를 0개 고르지만 train fast는 2개 고르며(노출의
#             증거), fast는 배수 1.25로 가장 빡빡하고 가중치 0.4로 가장 크다.
#             비용은 0 이하(dev 동일, train +0.00086).
#   premium:  think가 점수의 원천이므로 유지.
_TIER_ALLOWED_MODELS = {
    "fast": ("ax31-light", "ax31"),
    "balanced": ("ax31-light", "ax31"),
    "premium": MODEL_IDS,
}
SYMBOLIC_THINK_SUBBUDGET_SHRINK = 0.5
# symbolic-math x axk1-think 후보군에만 적용하는 중첩 서브 예산 축소 계수.
# B5 진단(전역 worst_ratio 스트레스)에서 symbolic-math가 axk1-think 비용을
# 체계적으로 과소예측하는 것으로 나타나, 이 조합 내부에서만 별도의 작은
# 예산 상한을 두고 가성비 순으로 재선별한다 (실험용 기본값, make_submission
# 호출 시 symbolic_think_shrink_factor로 덮어쓸 수 있음).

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
# 신규: 출력 형식을 명시적으로 요구하는지 (JSON/표/글머리기호/정확한 개수 등).
# 이런 요구는 모델이 형식을 맞추느라 출력이 구조화되고 길이가 늘어나는 경향이
# 있어, 비용 예측의 유용한 보조 신호로 봄.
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
    # 아이디어 ① 버킷 분류 헤드 (기존 log_cost_heads와 병존, cost_prediction_mode로 전환).
    # 구버전 artifact(이 필드들이 없는 JSON)와 호환하기 위해 기본값을 둔다.
    cost_prediction_mode: str = "ridge_regression"
    cost_bucket_boundaries: Mapping[str, Tuple[float, ...]] = field(default_factory=dict)
    cost_bucket_heads: Mapping[str, Tuple[LinearHead, ...]] = field(default_factory=dict)
    cost_bucket_quantile: Mapping[str, float] = field(default_factory=dict)
    # 아이디어 ② 순위학습 헤드 (pairwise ranking loss). Stage C에서 penalty 항의
    # 정렬 기준으로만 쓰이고, 예산 총합 계산은 항상 log_cost_heads/버킷 절대값을
    # 그대로 쓴다. 비어 있으면(기본값) 기존 동작과 완전히 동일.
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
    bucket_fields = ("cost_bucket_boundaries", "cost_bucket_heads", "cost_bucket_quantile")
    optional_fields = ("cost_prediction_mode", "rank_heads") + bucket_fields
    _exact_keys(root, expected, "artifact", optional=optional_fields)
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

    cost_prediction_mode = root.get("cost_prediction_mode", "ridge_regression")
    if cost_prediction_mode not in ("ridge_regression", "bucket_classification"):
        raise ProtocolError("artifact.cost_prediction_mode가 올바르지 않습니다.")
    present_bucket_fields = [name for name in bucket_fields if name in root]
    if present_bucket_fields and len(present_bucket_fields) != len(bucket_fields):
        raise ProtocolError("artifact의 버킷 분류 필드는 셋이 함께 있어야 합니다.")
    cost_bucket_boundaries: Dict[str, Tuple[float, ...]] = {}
    cost_bucket_heads: Dict[str, Tuple[LinearHead, ...]] = {}
    cost_bucket_quantile: Dict[str, float] = {}
    if present_bucket_fields:
        boundaries_raw = _object(root["cost_bucket_boundaries"], "artifact.cost_bucket_boundaries")
        heads_raw = _object(root["cost_bucket_heads"], "artifact.cost_bucket_heads")
        quantile_raw = _object(root["cost_bucket_quantile"], "artifact.cost_bucket_quantile")
        if (
            set(boundaries_raw) != set(MODEL_IDS)
            or set(heads_raw) != set(MODEL_IDS)
            or set(quantile_raw) != set(MODEL_IDS)
        ):
            raise ProtocolError("artifact 버킷 분류 필드의 모델 집합이 올바르지 않습니다.")
        for model_id in MODEL_IDS:
            boundary_list = boundaries_raw[model_id]
            if not isinstance(boundary_list, list) or len(boundary_list) < 1:
                raise ProtocolError(f"cost_bucket_boundaries.{model_id}가 올바르지 않습니다.")
            boundaries = tuple(
                _number(item, f"cost_bucket_boundaries.{model_id}[{index}]")
                for index, item in enumerate(boundary_list)
            )
            n_buckets = len(boundaries) + 1
            head_list = heads_raw[model_id]
            if not isinstance(head_list, list) or len(head_list) != n_buckets:
                raise ProtocolError(f"cost_bucket_heads.{model_id}의 버킷 수가 경계값과 다릅니다.")
            cost_bucket_boundaries[model_id] = boundaries
            cost_bucket_heads[model_id] = tuple(
                _head(item, length, f"cost_bucket_heads.{model_id}[{index}]")
                for index, item in enumerate(head_list)
            )
            cost_bucket_quantile[model_id] = _number(
                quantile_raw[model_id], f"cost_bucket_quantile.{model_id}"
            )
        if any(not 0 < value < 1 for value in cost_bucket_quantile.values()):
            raise ProtocolError("cost_bucket_quantile은 0과 1 사이여야 합니다.")
    if cost_prediction_mode == "bucket_classification" and not cost_bucket_boundaries:
        raise ProtocolError(
            "cost_prediction_mode가 bucket_classification인데 버킷 분류 필드가 없습니다."
        )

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
        cost_prediction_mode=cost_prediction_mode,
        cost_bucket_boundaries=cost_bucket_boundaries,
        cost_bucket_heads=cost_bucket_heads,
        cost_bucket_quantile=cost_bucket_quantile,
        rank_heads=rank_heads,
    )


def load_artifact(path: Path) -> OurArtifact:
    return parse_artifact(load_json(path))


BUNDLED_ARTIFACT_RESOURCE = "our-router-artifact.v1.json"


def load_bundled_artifact() -> OurArtifact:
    try:
        text = resources.read_text(
            "ossp_router.resources",
            BUNDLED_ARTIFACT_RESOURCE,
            encoding="utf-8",
        )
    except (OSError, UnicodeError) as exc:
        raise ProtocolError(f"내장 artifact 파일을 읽을 수 없습니다: {exc}") from exc
    return parse_artifact(json.loads(text))


def _linear(head: LinearHead, values: Sequence[float]) -> float:
    return head.intercept + math.fsum(
        coefficient * value for coefficient, value in zip(head.coefficients, values)
    )


def _softmax(scores: Sequence[float]) -> Tuple[float, ...]:
    top = max(scores)
    exponentials = [math.exp(score - top) for score in scores]
    total = math.fsum(exponentials)
    return tuple(value / total for value in exponentials)


def _bucket_representative_log_cost(index: int, boundaries: Sequence[float]) -> float:
    """버킷 index의 대표 log-cost. 상한 경계를 쓰되, 최상위(폭주) 버킷은 경계가
    없으므로 마지막 두 경계 간격만큼 한 번 더 외삽한다(과소추정 방지)."""
    if index < len(boundaries):
        return boundaries[index]
    if len(boundaries) >= 2:
        return boundaries[-1] + (boundaries[-1] - boundaries[-2])
    return boundaries[-1]


def _bucket_quantile_log_cost(
    standardized: Sequence[float],
    boundaries: Sequence[float],
    heads: Sequence[LinearHead],
    quantile: float,
) -> float:
    """버킷별 선형 head 점수에 softmax를 적용해 확률분포를 얻고, 누적확률이
    quantile에 처음 도달하는 버킷의 대표값을 문항별 비용 분위수로 사용한다
    (이산분포의 CDF 역함수와 동일한 원리)."""
    logits = [_linear(head, standardized) for head in heads]
    probabilities = _softmax(logits)
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if cumulative >= quantile:
            return _bucket_representative_log_cost(index, boundaries)
    return _bucket_representative_log_cost(len(probabilities) - 1, boundaries)


def predict_episode(
    episode: Episode,
    artifact: OurArtifact,
    *,
    cost_prediction_mode: Optional[str] = None,
) -> Tuple[Mapping[str, float], Mapping[str, float]]:
    raw = raw_feature_vector(episode, artifact.hash_bins)
    standardized = tuple(
        (value - mean) / scale
        for value, mean, scale in zip(raw, artifact.feature_mean, artifact.feature_scale)
    )
    scores = {
        model_id: min(1.0, max(0.0, _linear(artifact.score_heads[model_id], standardized)))
        for model_id in MODEL_IDS
    }
    mode = cost_prediction_mode if cost_prediction_mode is not None else artifact.cost_prediction_mode
    if mode == "bucket_classification":
        if not artifact.cost_bucket_boundaries:
            raise ProtocolError("artifact에 버킷 분류 데이터가 없어 bucket_classification을 쓸 수 없습니다.")
        costs = {
            model_id: math.exp(
                min(
                    50.0,
                    max(
                        -50.0,
                        _bucket_quantile_log_cost(
                            standardized,
                            artifact.cost_bucket_boundaries[model_id],
                            artifact.cost_bucket_heads[model_id],
                            artifact.cost_bucket_quantile[model_id],
                        ),
                    ),
                )
            )
            for model_id in MODEL_IDS
        }
    else:
        # log_cost_heads의 intercept에는 학습 단계에서 이미 분위수 보정치(Stage B+)가
        # 가산되어 있음 -- 런타임은 그대로 exp()만 적용
        costs = {
            model_id: math.exp(
                min(50.0, max(-50.0, _linear(artifact.log_cost_heads[model_id], standardized)))
            )
            for model_id in MODEL_IDS
        }
    light = costs[MODEL_IDS[0]]
    costs[MODEL_IDS[1]] = max(costs[MODEL_IDS[1]], light * (1.0 + 1e-12))
    costs[MODEL_IDS[2]] = max(costs[MODEL_IDS[2]], costs[MODEL_IDS[1]] * (1.0 + 1e-12))
    return scores, costs


def predict_rank_scores(episode: Episode, artifact: OurArtifact) -> Mapping[str, float]:
    """아이디어 ② 순위학습 점수. 학습 단계에서 각 모델의 head를 그 모델의
    실제 log-cost 분포(평균/표준편차)에 아핀 보정해뒀으므로, 여기서도
    log_cost_heads와 동일하게 exp()를 적용해야 light/ax31/think 세 모델의
    점수가 서로 비교 가능한(costs와 같은 절대 단위) 스케일이 된다. 보정은
    단조변환이라 pairwise 학습이 준 순서 자체는 그대로 보존된다."""
    if not artifact.rank_heads:
        raise ProtocolError("artifact에 순위학습 head가 없어 predict_rank_scores를 쓸 수 없습니다.")
    raw = raw_feature_vector(episode, artifact.hash_bins)
    standardized = tuple(
        (value - mean) / scale
        for value, mean, scale in zip(raw, artifact.feature_mean, artifact.feature_scale)
    )
    return {
        model_id: math.exp(
            min(50.0, max(-50.0, _linear(artifact.rank_heads[model_id], standardized)))
        )
        for model_id in MODEL_IDS
    }


# --- Stage C: 배치 Lagrangian 선택 (hash_regex와 동일 로직, 독립 구현) --------

def select_models(
    predicted_scores: Sequence[Mapping[str, float]],
    predicted_costs: Sequence[Mapping[str, float]],
    *,
    budget_multiplier: float,
    safety_ratio: float,
    predicted_rank_scores: Optional[Sequence[Mapping[str, float]]] = None,
    allowed_models: Optional[Sequence[str]] = None,
) -> Tuple[Tuple[str, ...], float]:
    """아이디어 ② 순위학습: predicted_rank_scores를 주면 문항별 모델 선택
    기준(penalty 항)만 순위 점수로 바꾸고, 예산 총합/cap 계산은 항상
    predicted_costs(절대값 예측)를 그대로 쓴다 -- 생략 시 기존 동작과 완전히
    동일(순위 항목도 costs를 그대로 사용)."""
    if len(predicted_scores) != len(predicted_costs) or not predicted_scores:
        raise ValueError("예측 score와 cost는 같은 길이의 비어 있지 않은 배열이어야 합니다.")
    if predicted_rank_scores is not None and len(predicted_rank_scores) != len(predicted_scores):
        raise ValueError("predicted_rank_scores는 predicted_scores와 길이가 같아야 합니다.")
    light_total = math.fsum(row[MODEL_IDS[0]] for row in predicted_costs)
    effective_ratio = max(1.0, budget_multiplier * safety_ratio)
    cap = light_total * effective_ratio
    ranking_rows = predicted_rank_scores if predicted_rank_scores is not None else predicted_costs
    # 등급별 후보 축소(allowed_models). 생략하면 기존 동작과 완전히 동일하다.
    # 타이브레이크는 후보 목록이 아니라 MODEL_IDS 기준을 유지해야 후보를 줄여도
    # 남은 모델 사이의 우선순위가 변하지 않는다.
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

    selected, total = choose(0.0)
    if total > cap:
        low, high = 0.0, 1.0
        selected, total = choose(high)
        while total > cap and high < 2**60:
            low, high = high, high * 2.0
            selected, total = choose(high)
        for _ in range(80):
            middle = (low + high) / 2.0
            candidate, candidate_total = choose(middle)
            if candidate_total <= cap:
                high = middle
                selected, total = candidate, candidate_total
            else:
                low = middle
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

    filled, total = choose(0.0)
    if total > cap:
        low, high = 0.0, 1.0
        filled, total = choose(high)
        while total > cap and high < 2**60:
            low, high = high, high * 2.0
            filled, total = choose(high)
        for _ in range(80):
            middle = (low + high) / 2.0
            candidate, candidate_total = choose(middle)
            if candidate_total <= cap:
                high = middle
                filled, total = candidate, candidate_total
            else:
                low = middle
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
    """symbolic-math x axk1-think 후보 집합에만 적용하는 중첩 서브 예산
    재선택. select_models/fill_ax31_upgrades와 동일한 이분탐색 구조를 이
    부분집합에만 적용해, 각 문항의 (예측점수, 예측비용) 값만으로 정렬되는
    order-invariant 축소를 수행한다 (입력 순서와 무관, 셔플해도 결과 동일).
    서브 예산 = 이 집합이 현재 쓰는 예측비용 합 x shrink_factor."""

    result = list(selected)
    if not subset_indices:
        return tuple(result)

    ax31_id, think_id = "ax31", "axk1-think"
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

    kept, total = choose(0.0)
    if total > cap:
        low, high = 0.0, 1.0
        kept, total = choose(high)
        while total > cap and high < 2**60:
            low, high = high, high * 2.0
            kept, total = choose(high)
        for _ in range(80):
            middle = (low + high) / 2.0
            candidate_kept, candidate_total = choose(middle)
            if candidate_total <= cap:
                high = middle
                kept, total = candidate_kept, candidate_total
            else:
                low = middle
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
    cost_prediction_mode: Optional[str] = None,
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
        predict_episode(episode, artifact, cost_prediction_mode=cost_prediction_mode)
        for episode in inputs.episodes
    ]
    scores = [item[0] for item in predictions]
    costs = [item[1] for item in predictions]
    # 아이디어 ② 순위학습: 명시적으로 지정하지 않으면 artifact에 rank_heads가
    # 있는지로 자동 판단한다 (cost_prediction_mode와 동일한 패턴) -- 그래야
    # 컨테이너/CLI처럼 이 인자를 넘기지 않는 호출부에서도 채택된 artifact의
    # 순위학습 head가 실제로 쓰인다.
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
        # symbolic-math x axk1-think 후보군에만 중첩 서브 예산을 적용해
        # 가성비가 낮은 문항만 ax31로 되돌린다 (B5 진단 결과 대응).
        light_total = math.fsum(row[MODEL_IDS[0]] for row in costs)
        subset_indices = [
            index
            for index, (episode, model_id) in enumerate(zip(inputs.episodes, selected))
            if model_id == "axk1-think" and extract_features(episode).main_type == "symbolic-math"
        ]
        selected = _shrink_symbolic_think_subset(
            selected, scores, costs, subset_indices,
            symbolic_think_shrink_factor, light_total,
        )
        # 절약된 예산을 다른 문항의 light->ax31 승격에 재사용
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
