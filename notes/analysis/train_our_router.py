# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""우리 파이프라인(15차원 dense + 분위수 비용보정 + bootstrap 안전마진) 학습.

train_hash_regex.py와 뼈대는 같지만 다음 두 곳이 다르다:
  - Stage B+: log-cost head의 OOF 잔차 분위수(모델별 tau)를 최종 intercept에
    가산 (light=0.55, ax31=0.60, axk1-think=0.65 -- axk1-think가 출력 변동이
    가장 커서 가장 보수적)
  - 안전계수: grid+Train self-check 대신, 예측치만으로 2,000회 재표집한
    예산비율 분포의 95th percentile이 한도의 90% 미만이 되는 지점을 채택
    (실제 outcomes를 안전계수 선택에 쓰지 않음 -- 배포 시점과 동일 조건)

실행 예 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  python notes/analysis/train_our_router.py `
    --input data/train/inputs-base.json `
    --outcomes data/train/outcomes.json `
    --validation-input data/dev/inputs-base.json `
    --validation-outcomes data/dev/outcomes.json `
    --artifact build/our-router/artifact.json `
    --report build/our-router/report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

from ossp_router import our_router
from ossp_router.protocol import (
    MODEL_IDS,
    TIERS,
    Decision,
    InputBatch,
    Outcome,
    OutcomeBatch,
    ProtocolError,
    RoutingPolicy,
    Submission,
    load_bundled_policy,
    load_input,
    load_outcomes,
    load_policy,
    parse_submission,
    policy_sha256,
    submission_to_dict,
)
from ossp_router.scoring import score_submissions


# 분위수 보정 -- axk1-think가 출력 변동이 가장 커서 가장 보수적
QUANTILE_TAU = {"ax31-light": 0.55, "ax31": 0.60, "axk1-think": 0.65}


def _require_numpy() -> None:
    if np is None:
        raise RuntimeError("학습에는 NumPy가 필요합니다.")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _outcome_cost(outcome: Outcome, policy: RoutingPolicy) -> float:
    from decimal import Decimal

    rates = policy.models[outcome.model_id]
    unit = Decimal(policy.token_unit)
    cost = (
        rates.fixed_cost
        + Decimal(outcome.input_tokens) * rates.input_token_rate / unit
        + Decimal(outcome.output_tokens) * rates.output_token_rate / unit
    )
    result = float(cost)
    if not math.isfinite(result) or result <= 0:
        raise ProtocolError("학습 outcome의 모델 비용은 0보다 커야 합니다.")
    return result


def _filter_outcomes_to_inputs(inputs: InputBatch, outcomes: OutcomeBatch) -> OutcomeBatch:
    """scoring.py의 엄격한 완전일치 검사를 통과하도록, inputs에 있는
    episode_id의 outcome만 남긴다 (라이선스 등으로 outcomes에만 존재하는
    여분 문항을 제거). scoring.py 자체는 건드리지 않는다."""
    keep_ids = {ep.episode_id for ep in inputs.episodes}
    filtered = tuple(o for o in outcomes.outcomes if o.episode_id in keep_ids)
    return OutcomeBatch(outcomes.schema_version, outcomes.challenge_id, outcomes.split, filtered)


def _training_matrix(
    inputs: InputBatch, outcomes: OutcomeBatch, policy: RoutingPolicy, hash_bins: int
) -> Tuple[Any, Any]:
    _require_numpy()
    if inputs.schema_version != outcomes.schema_version:
        raise ProtocolError("입력과 outcome의 schema_version이 다릅니다.")
    outcome_index = {
        (o.episode_id, o.model_id): o for o in outcomes.outcomes
    }
    expected = {
        (ep.episode_id, m) for ep in inputs.episodes for m in MODEL_IDS
    }
    missing = expected - set(outcome_index)
    if missing:
        raise ProtocolError(
            f"outcome 행렬에 입력 문항의 outcome이 누락되었습니다: {sorted(missing)[:10]} 외 {max(0, len(missing) - 10)}건"
        )
    matrix = np.asarray(
        [our_router.raw_feature_vector(ep, hash_bins) for ep in inputs.episodes],
        dtype=np.float64,
    )
    targets = []
    for episode in inputs.episodes:
        rows = [outcome_index[(episode.episode_id, m)] for m in MODEL_IDS]
        scores = [float(row.score) for row in rows]
        log_costs = [math.log(_outcome_cost(row, policy)) for row in rows]
        targets.append(scores + log_costs)
    return matrix, np.asarray(targets, dtype=np.float64)


def _fit_ridge(matrix: Any, targets: Any, alpha: float) -> Tuple[Any, Any, Any, Any]:
    _require_numpy()
    mean = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    standardized = (matrix - mean) / scale
    intercept = targets.mean(axis=0)
    centered = targets - intercept
    rows, columns = standardized.shape
    if rows <= columns:
        system = standardized @ standardized.T + alpha * np.eye(rows)
        coefficients = standardized.T @ np.linalg.solve(system, centered)
    else:
        system = standardized.T @ standardized + alpha * np.eye(columns)
        coefficients = np.linalg.solve(system, standardized.T @ centered)
    return mean, scale, intercept, coefficients


def _predict_ridge(matrix, mean, scale, intercept, coefficients):
    return (matrix - mean) / scale @ coefficients + intercept


def _fit_ridge_no_standardize(standardized: Any, targets: Any, alpha: float) -> Tuple[Any, Any]:
    """_fit_ridge와 동일한 정규방정식이지만 표준화를 다시 하지 않는다 -- 버킷
    분류 head를 메인 회귀와 정확히 같은 feature_mean/feature_scale로 학습해,
    predict_episode()가 한 번 표준화한 값을 두 head 모두에 그대로 재사용할 수
    있게 한다."""
    _require_numpy()
    intercept = targets.mean(axis=0)
    centered = targets - intercept
    rows, columns = standardized.shape
    if rows <= columns:
        system = standardized @ standardized.T + alpha * np.eye(rows)
        coefficients = standardized.T @ np.linalg.solve(system, centered)
    else:
        system = standardized.T @ standardized + alpha * np.eye(columns)
        coefficients = np.linalg.solve(system, standardized.T @ centered)
    return intercept, coefficients


def _fit_cost_buckets(
    standardized: Any,
    log_costs: Any,
    *,
    n_buckets: int,
    alpha: float,
) -> Tuple[Tuple[float, ...], List[Any]]:
    """아이디어 ①: 로그 비용을 등빈도 버킷으로 나누고, 버킷 원-핫을 릿지로
    회귀해 (버킷 수)개의 선형 head를 얻는다. 런타임은 head 점수에 softmax를
    적용해 확률분포를 만들고, 누적확률로 문항별 비용 분위수를 계산한다."""
    _require_numpy()
    quantiles = np.linspace(0.0, 1.0, n_buckets + 1)[1:-1]
    boundaries = np.quantile(log_costs, quantiles)
    labels = np.searchsorted(boundaries, log_costs, side="right")
    one_hot = np.zeros((len(log_costs), n_buckets), dtype=np.float64)
    one_hot[np.arange(len(log_costs)), labels] = 1.0
    intercept, coefficients = _fit_ridge_no_standardize(standardized, one_hot, alpha)
    heads = [
        our_router.LinearHead(
            intercept=float(intercept[index]),
            coefficients=tuple(float(v) for v in coefficients[:, index]),
        )
        for index in range(n_buckets)
    ]
    return tuple(float(b) for b in boundaries), heads


def _bucket_prediction_rows(
    standardized_matrix: Any,
    bucket_boundaries: Mapping[str, Sequence[float]],
    bucket_heads: Mapping[str, Sequence[Any]],
    bucket_quantile: Mapping[str, float],
) -> List[Mapping[str, float]]:
    """버킷 분류 head로 문항별 예측 비용을 계산 (our_router.predict_episode의
    버킷 경로와 동일한 수식) -- bootstrap 안전계수 탐색을 버킷 모드 전용으로
    다시 보정할 때, 릿지 예측이 아니라 이 값을 pred_costs로 써야 스케일
    미스매치가 생기지 않는다."""
    _require_numpy()
    rows: List[Mapping[str, float]] = []
    for i in range(standardized_matrix.shape[0]):
        standardized_row = standardized_matrix[i]
        cost_row: Dict[str, float] = {}
        for model_id in MODEL_IDS:
            log_cost = our_router._bucket_quantile_log_cost(
                standardized_row,
                bucket_boundaries[model_id],
                bucket_heads[model_id],
                bucket_quantile[model_id],
            )
            cost_row[model_id] = math.exp(min(50.0, max(-50.0, log_cost)))
        light = cost_row[MODEL_IDS[0]]
        cost_row[MODEL_IDS[1]] = max(cost_row[MODEL_IDS[1]], light * (1.0 + 1e-12))
        cost_row[MODEL_IDS[2]] = max(cost_row[MODEL_IDS[2]], cost_row[MODEL_IDS[1]] * (1.0 + 1e-12))
        rows.append(cost_row)
    return rows


def _fit_pairwise_rank_head(
    standardized: Any,
    log_costs: Any,
    *,
    pairs_per_episode: int,
    l2: float,
    iterations: int,
    learning_rate: float,
    seed: int,
) -> Any:
    """아이디어 ②: 절대값이 아니라 상대 순서만 맞추는 pairwise 순위 head.
    문항 i,j를 무작위로 짝지어 특징 차 (x_i - x_j)를 "비용이 더 큰 쪽이 항상
    양의 방향"이 되도록 부호를 맞춘 뒤, target=1의 로지스틱 회귀(RankNet과
    동일한 pairwise logistic loss)를 경사하강으로 푼다. intercept는 상대
    비교에서 의미가 없어 0으로 고정."""
    _require_numpy()
    n, d = standardized.shape
    rng = np.random.default_rng(seed)
    n_pairs = max(1, n * pairs_per_episode)
    idx_i = rng.integers(0, n, size=n_pairs)
    idx_j = rng.integers(0, n, size=n_pairs)
    diff_y = log_costs[idx_i] - log_costs[idx_j]
    keep = diff_y != 0
    idx_i, idx_j, diff_y = idx_i[keep], idx_j[keep], diff_y[keep]
    diff_x = standardized[idx_i] - standardized[idx_j]
    sign = np.sign(diff_y)
    diff_x = diff_x * sign[:, None]  # i가 항상 "더 비쌈" 방향이 되도록 정렬 (target=1 고정)

    weights = np.zeros(d, dtype=np.float64)
    m = len(diff_x)
    for _ in range(iterations):
        z = diff_x @ weights
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        grad = diff_x.T @ (p - 1.0) / max(1, m) + l2 * weights
        weights -= learning_rate * grad

    # 모델별로 완전히 독립적인 스케일로 수렴하면 select_models가 light/ax31/
    # think를 서로 비교할 수 없다 (기존 costs는 전부 같은 credits 단위지만,
    # 순위 점수는 원래 pairwise 손실만으로는 임의 스케일이다). 실제 log-cost
    # 분포의 평균/표준편차에 아핀 보정해 다른 모델과 비교 가능하게 만든다 --
    # 순서(ranking)는 단조변환이라 그대로 보존되고, 절대 크기만 맞춰진다.
    raw = standardized @ weights
    raw_std = float(raw.std())
    target_std = float(log_costs.std())
    scale = target_std / raw_std if raw_std > 1e-12 else 0.0
    shift = float(log_costs.mean()) - scale * float(raw.mean())
    calibrated_weights = weights * scale
    return our_router.LinearHead(intercept=shift, coefficients=tuple(float(v) for v in calibrated_weights))


def _rank_prediction_rows(
    standardized_matrix: Any, rank_heads: Mapping[str, Any]
) -> List[Mapping[str, float]]:
    _require_numpy()
    rows: List[Mapping[str, float]] = []
    for i in range(standardized_matrix.shape[0]):
        standardized_row = standardized_matrix[i]
        rows.append(
            {
                model_id: math.exp(
                    min(50.0, max(-50.0, our_router._linear(rank_heads[model_id], standardized_row)))
                )
                for model_id in MODEL_IDS
            }
        )
    return rows


def _oof_predictions(matrix, targets, *, folds: int, alpha: float):
    _require_numpy()
    rows = matrix.shape[0]
    predictions = np.empty_like(targets)
    fold_ids = np.arange(rows) % folds
    for fold in range(folds):
        validation = fold_ids == fold
        training = ~validation
        mean, scale, intercept, coefficients = _fit_ridge(
            matrix[training], targets[training], alpha
        )
        predictions[validation] = _predict_ridge(
            matrix[validation], mean, scale, intercept, coefficients
        )
    return predictions


def _select_alpha(matrix, targets, *, folds: int, candidates: Sequence[float]):
    _require_numpy()
    best = None
    diagnostics: Dict[str, float] = {}
    for alpha in candidates:
        predictions = _oof_predictions(matrix, targets, folds=folds, alpha=alpha)
        score_mse = float(
            np.mean((predictions[:, : len(MODEL_IDS)] - targets[:, : len(MODEL_IDS)]) ** 2)
        )
        cost_mse = float(
            np.mean((predictions[:, len(MODEL_IDS):] - targets[:, len(MODEL_IDS):]) ** 2)
        )
        objective = score_mse + 0.05 * cost_mse
        diagnostics[format(alpha, ".12g")] = objective
        if best is None or (objective, alpha) < best[0]:
            best = ((objective, alpha), alpha, predictions)
    assert best is not None
    return best[1], best[2], diagnostics


def _quantile(values: Sequence[float], tau: float) -> float:
    ordered = sorted(values)
    k = (len(ordered) - 1) * tau
    lower, upper = int(k), min(int(k) + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (k - lower)


def _cost_quantile_offsets(
    matrix, targets, *, folds: int, alpha: float
) -> Mapping[str, float]:
    """OOF log-cost 잔차의 모델별 tau 분위수를 계산 (Stage B+ 핵심)."""

    oof = _oof_predictions(matrix, targets, folds=folds, alpha=alpha)
    model_count = len(MODEL_IDS)
    offsets: Dict[str, float] = {}
    for index, model_id in enumerate(MODEL_IDS):
        column = model_count + index
        residuals = (targets[:, column] - oof[:, column]).tolist()
        offsets[model_id] = _quantile(residuals, QUANTILE_TAU[model_id])
    return offsets


def _prediction_rows(predictions) -> Tuple[Sequence[Mapping[str, float]], Sequence[Mapping[str, float]]]:
    scores = []
    costs = []
    model_count = len(MODEL_IDS)
    for row in predictions:
        score_row = {
            model_id: min(1.0, max(0.0, float(row[index])))
            for index, model_id in enumerate(MODEL_IDS)
        }
        cost_row = {
            model_id: math.exp(min(50.0, max(-50.0, float(row[model_count + index]))))
            for index, model_id in enumerate(MODEL_IDS)
        }
        light = cost_row[MODEL_IDS[0]]
        cost_row[MODEL_IDS[1]] = max(cost_row[MODEL_IDS[1]], light * (1.0 + 1e-12))
        cost_row[MODEL_IDS[2]] = max(cost_row[MODEL_IDS[2]], cost_row[MODEL_IDS[1]] * (1.0 + 1e-12))
        scores.append(score_row)
        costs.append(cost_row)
    return scores, costs


# --- bootstrap 안전마진 (실제 outcomes 미사용, 예측치만으로) -------------------

def _percentile(values: Sequence[float], pct: float) -> float:
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lower, upper = int(k), min(int(k) + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (k - lower)


def _bootstrap_ratio_distribution(
    scores: Sequence[Mapping[str, float]],
    costs: Sequence[Mapping[str, float]],
    *,
    budget_multiplier: float,
    safety_ratio: float,
    n_bootstrap: int,
    rng: random.Random,
    rank_scores: Optional[Sequence[Mapping[str, float]]] = None,
) -> List[float]:
    n = len(scores)
    indices = list(range(n))
    ratios = []
    for _ in range(n_bootstrap):
        sample = [rng.choice(indices) for _ in range(n)]
        _sel, ratio = our_router.select_models(
            [scores[i] for i in sample],
            [costs[i] for i in sample],
            budget_multiplier=budget_multiplier,
            safety_ratio=safety_ratio,
            predicted_rank_scores=(
                [rank_scores[i] for i in sample] if rank_scores is not None else None
            ),
        )
        ratios.append(ratio)
    return ratios


def _find_bootstrap_safety_ratio(
    scores: Sequence[Mapping[str, float]],
    costs: Sequence[Mapping[str, float]],
    *,
    budget_multiplier: float,
    n_bootstrap: int,
    pct: float,
    target_fraction: float,
    grid_size: int,
    rng: random.Random,
    progress_label: str = "",
    grid_low: Optional[float] = None,
    grid_high: Optional[float] = None,
    rank_scores: Optional[Sequence[Mapping[str, float]]] = None,
) -> float:
    minimum = 1.0 / budget_multiplier
    threshold = target_fraction * budget_multiplier
    low_bound = minimum if grid_low is None else grid_low
    high_bound = 1.0 if grid_high is None else grid_high
    best = low_bound
    start = time.time()
    for step in range(grid_size + 1):
        candidate = high_bound - (high_bound - low_bound) * step / grid_size
        dist = _bootstrap_ratio_distribution(
            scores, costs,
            budget_multiplier=budget_multiplier,
            safety_ratio=candidate,
            n_bootstrap=n_bootstrap,
            rng=rng,
            rank_scores=rank_scores,
        )
        value = _percentile(dist, pct)
        if progress_label:
            print(
                f"  [{progress_label}] grid {step + 1}/{grid_size + 1}  "
                f"candidate={candidate:.4f}  p{pct:.0f}={value:.4f}  threshold={threshold:.4f}  "
                f"elapsed={time.time() - start:.1f}s",
                flush=True,
            )
        if value < threshold:
            return candidate
        best = candidate
    return best


def _submission(inputs: InputBatch, policy: RoutingPolicy, tier: str, selected: Sequence[str]) -> Submission:
    submission = Submission(
        schema_version=inputs.schema_version,
        challenge_id=inputs.challenge_id,
        policy_id=policy.policy_id,
        split=inputs.split,
        tier=tier,
        decisions=tuple(
            Decision(ep.episode_id, m) for ep, m in zip(inputs.episodes, selected)
        ),
    )
    return parse_submission(submission_to_dict(submission))


def _score_one_tier(inputs, outcomes, policy, tier, selected):
    all_light = tuple(policy.light_model_id for _ in inputs.episodes)
    submissions = [
        _submission(inputs, policy, candidate, selected if candidate == tier else all_light)
        for candidate in TIERS
    ]
    return score_submissions(inputs, outcomes, submissions, policy)["tiers"][tier]


def _head_dict(intercept: float, coefficients) -> Mapping[str, Any]:
    return {
        "intercept": float(intercept),
        "coefficients": [float(v) for v in coefficients],
    }


def _artifact_dict(
    *, hash_bins, policy, mean, scale, intercept, coefficients,
    cost_offsets: Mapping[str, float], safety_ratios, training_summary,
    cost_prediction_mode: str,
    cost_bucket_boundaries: Mapping[str, Sequence[float]],
    cost_bucket_heads: Mapping[str, Sequence[Any]],
    cost_bucket_quantile: Mapping[str, float],
    rank_heads: Optional[Mapping[str, Any]] = None,
) -> Mapping[str, Any]:
    model_count = len(MODEL_IDS)
    score_heads = {
        model_id: _head_dict(intercept[index], coefficients[:, index])
        for index, model_id in enumerate(MODEL_IDS)
    }
    log_cost_heads = {}
    for index, model_id in enumerate(MODEL_IDS):
        col = model_count + index
        # Stage B+ : 분위수 보정치를 intercept에 가산 (런타임은 그대로 적용만)
        log_cost_heads[model_id] = _head_dict(
            intercept[col] + cost_offsets[model_id], coefficients[:, col]
        )
    result = {
        "artifact_type": our_router.ARTIFACT_TYPE,
        "schema_version": 1,
        "feature_version": our_router.FEATURE_VERSION,
        "hash_algorithm": "fnv1a64-signed-word-1-2",
        "hash_bins": hash_bins,
        "dense_feature_names": list(our_router.DENSE_FEATURE_NAMES),
        "model_ids": list(MODEL_IDS),
        "policy_id": policy.policy_id,
        "policy_sha256": policy_sha256(policy),
        "feature_mean": [float(v) for v in mean],
        "feature_scale": [float(v) for v in scale],
        "score_heads": score_heads,
        "log_cost_heads": log_cost_heads,
        "tier_safety_ratios": {tier: float(safety_ratios[tier]) for tier in TIERS},
        "training_summary": dict(training_summary),
        "cost_prediction_mode": cost_prediction_mode,
        "cost_bucket_boundaries": {
            model_id: [float(v) for v in cost_bucket_boundaries[model_id]]
            for model_id in MODEL_IDS
        },
        "cost_bucket_heads": {
            model_id: [_head_dict(h.intercept, h.coefficients) for h in cost_bucket_heads[model_id]]
            for model_id in MODEL_IDS
        },
        "cost_bucket_quantile": {
            model_id: float(cost_bucket_quantile[model_id]) for model_id in MODEL_IDS
        },
    }
    if rank_heads:
        result["rank_heads"] = {
            model_id: _head_dict(rank_heads[model_id].intercept, rank_heads[model_id].coefficients)
            for model_id in MODEL_IDS
        }
    return result


def _write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.chmod(0o644)
        os.replace(str(temporary), str(path))
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def train(
    *,
    input_path: Path,
    outcomes_path: Path,
    artifact_path: Path,
    report_path: Path,
    policy: RoutingPolicy,
    hash_bins: int,
    requested_folds: int,
    alpha_candidates: Sequence[float],
    n_bootstrap: int,
    percentile: float,
    target_fraction: Mapping[str, float],
    safety_grid_size: int,
    seed: int,
    validation_input_path: Optional[Path] = None,
    validation_outcomes_path: Optional[Path] = None,
    fast_bootstrap_search_override: Optional[Mapping[str, float]] = None,
    cost_buckets: int = 10,
    cost_prediction_mode: str = "ridge_regression",
    cost_bucket_quantile: Optional[Mapping[str, float]] = None,
    use_rank_scores: bool = False,
    rank_pairs_per_episode: int = 20,
    rank_l2: float = 1e-3,
    rank_iterations: int = 200,
    rank_learning_rate: float = 0.5,
) -> Mapping[str, Any]:
    _require_numpy()
    train_start = time.time()
    inputs = load_input(input_path)
    outcomes = load_outcomes(outcomes_path)
    if len(inputs.episodes) < 2:
        raise ValueError("학습에는 문항이 두 개 이상 필요합니다.")
    folds = min(requested_folds, len(inputs.episodes))
    rng = random.Random(seed)
    print(
        f"[진행] 입력 로드 완료: 문항 {len(inputs.episodes)}개, folds={folds}, "
        f"n_bootstrap={n_bootstrap}, safety_grid_size={safety_grid_size}, "
        f"target_fraction={dict(target_fraction)}  (경과 {time.time() - train_start:.1f}s)",
        flush=True,
    )

    matrix, targets = _training_matrix(inputs, outcomes, policy, hash_bins)
    print(f"[진행] 학습 행렬 구성 완료 (경과 {time.time() - train_start:.1f}s)", flush=True)
    alpha, oof_predictions, alpha_diagnostics = _select_alpha(
        matrix, targets, folds=folds, candidates=alpha_candidates
    )
    print(f"[진행] alpha 선택 완료: alpha={alpha} (경과 {time.time() - train_start:.1f}s)", flush=True)

    # Stage B+ : OOF 잔차 분위수 계산 (light=0.55, ax31=0.60, think=0.65)
    cost_offsets = _cost_quantile_offsets(matrix, targets, folds=folds, alpha=alpha)
    print(f"[진행] 분위수 비용보정 계산 완료 (경과 {time.time() - train_start:.1f}s)", flush=True)

    # 최종 계수: 전체 Train으로 재적합
    mean, scale, intercept, coefficients = _fit_ridge(matrix, targets, alpha)
    print(f"[진행] 최종 ridge 재적합 완료 (경과 {time.time() - train_start:.1f}s)", flush=True)

    # 아이디어 ① 버킷 분류 head -- 기존 릿지 log-cost head는 제거하지 않고 병존.
    # 메인 회귀와 동일한 feature_mean/feature_scale로 표준화해야 predict_episode()가
    # 한 번의 표준화 결과를 두 head 모두에 그대로 재사용할 수 있다.
    standardized_matrix = (matrix - mean) / scale
    resolved_bucket_quantile = dict(QUANTILE_TAU)
    if cost_bucket_quantile:
        resolved_bucket_quantile.update(cost_bucket_quantile)
    bucket_boundaries: Dict[str, Tuple[float, ...]] = {}
    bucket_heads: Dict[str, List[Any]] = {}
    model_count = len(MODEL_IDS)
    for index, model_id in enumerate(MODEL_IDS):
        log_cost_column = model_count + index
        boundaries, heads = _fit_cost_buckets(
            standardized_matrix, targets[:, log_cost_column],
            n_buckets=cost_buckets, alpha=alpha,
        )
        bucket_boundaries[model_id] = boundaries
        bucket_heads[model_id] = heads
    print(
        f"[진행] 버킷 분류 head 학습 완료 (cost_buckets={cost_buckets}, "
        f"cost_prediction_mode={cost_prediction_mode}, 경과 {time.time() - train_start:.1f}s)",
        flush=True,
    )

    # 아이디어 ② 순위학습 head -- 절대 비용 예측(릿지/버킷)은 그대로 두고,
    # Stage C의 penalty 항(누구를 먼저 업그레이드할지 정렬 기준)만 이 head로
    # 바꾼다. 예산 총합/cap 계산은 항상 절대 비용 예측을 그대로 쓴다.
    rank_heads: Dict[str, Any] = {}
    if use_rank_scores:
        for index, model_id in enumerate(MODEL_IDS):
            log_cost_column = model_count + index
            rank_heads[model_id] = _fit_pairwise_rank_head(
                standardized_matrix, targets[:, log_cost_column],
                pairs_per_episode=rank_pairs_per_episode, l2=rank_l2,
                iterations=rank_iterations, learning_rate=rank_learning_rate,
                seed=seed,
            )
        print(
            f"[진행] 순위학습 head 학습 완료 (pairs_per_episode={rank_pairs_per_episode}, "
            f"경과 {time.time() - train_start:.1f}s)",
            flush=True,
        )

    # bootstrap 안전마진: 예측치만 사용 (outcomes 미사용, 배포 조건과 동일)
    fitted_predictions = _predict_ridge(matrix, mean, scale, intercept, coefficients)
    # log-cost 열에 분위수 보정 반영한 뒤 score/cost 딕셔너리로 변환
    adjusted = fitted_predictions.copy()
    model_count = len(MODEL_IDS)
    for index, model_id in enumerate(MODEL_IDS):
        adjusted[:, model_count + index] += cost_offsets[model_id]
    pred_scores, pred_costs = _prediction_rows(adjusted)

    if cost_prediction_mode == "bucket_classification":
        # 이전 실패 원인(스케일 미스매치) 재발 방지: 안전계수를 릿지 비용이
        # 아니라 실제 런타임이 쓸 버킷 비용 예측으로 보정한다. 예측 score는
        # 그대로 릿지 head를 쓴다 (아이디어 ①은 비용 예측에만 적용).
        pred_costs = _bucket_prediction_rows(
            standardized_matrix, bucket_boundaries, bucket_heads, resolved_bucket_quantile
        )
        print(
            f"[진행] bootstrap 안전계수 탐색용 pred_costs를 버킷 분류 예측으로 교체 "
            f"(경과 {time.time() - train_start:.1f}s)",
            flush=True,
        )

    rank_scores_for_bootstrap = None
    if use_rank_scores:
        # 안전계수도 이 방식 전용으로 새로 탐색해야 한다 -- 실제 런타임이
        # penalty 항 정렬에 순위점수를 쓰므로, bootstrap도 같은 기준으로
        # select_models를 호출해야 스케일 미스매치가 생기지 않는다.
        rank_scores_for_bootstrap = _rank_prediction_rows(standardized_matrix, rank_heads)
        print(
            f"[진행] bootstrap 안전계수 탐색에 순위학습 점수 반영 "
            f"(경과 {time.time() - train_start:.1f}s)",
            flush=True,
        )

    safety_ratios: Dict[str, float] = {}
    for tier in TIERS:
        multiplier = float(policy.tiers[tier].budget_multiplier)
        minimum_safety_ratio = 1.0 / multiplier
        if tier == "fast" and fast_bootstrap_search_override is not None:
            # 실험 전용: fast의 0.8~0.89 중간 지점 정밀 탐색. balanced/premium은
            # 이 분기를 절대 타지 않고(tier=="fast" 조건) 기존 전역
            # n_bootstrap/safety_grid_size 경로를 그대로 사용하므로 영향 없음.
            override = fast_bootstrap_search_override
            print(
                f"[진행] [{tier}] 실험용 경계 탐색 시작 (target_fraction="
                f"{target_fraction[tier]}, grid=[{override['grid_low']:.4f}, "
                f"{override['grid_high']:.4f}], grid_size={int(override['grid_size'])}, "
                f"n_bootstrap={int(override['n_bootstrap'])}, 경과 {time.time() - train_start:.1f}s)",
                flush=True,
            )
            safety_ratios[tier] = _find_bootstrap_safety_ratio(
                pred_scores, pred_costs,
                budget_multiplier=multiplier,
                n_bootstrap=int(override["n_bootstrap"]),
                pct=percentile,
                target_fraction=target_fraction[tier],
                grid_size=int(override["grid_size"]),
                rng=rng,
                progress_label=tier,
                grid_low=override["grid_low"],
                grid_high=override["grid_high"],
                rank_scores=rank_scores_for_bootstrap,
            )
            print(
                f"[진행] [{tier}] 안전계수 확정(실험): {safety_ratios[tier]:.4f} "
                f"(경과 {time.time() - train_start:.1f}s)",
                flush=True,
            )
            continue
        if target_fraction[tier] * multiplier <= 1.0:
            # target_fraction*multiplier <= 1.0이면 threshold <= 1.0이 되는데,
            # select_models의 budget_ratio는 항상 1.0 이상(light 전용이 이론적
            # 하한)이라 percentile(dist, pct) < threshold 조건이 원리적으로
            # 만족될 수 없다 -- 실측으로도 grid/bootstrap 해상도와 무관하게
            # 매번 최솟값으로 수렴함을 확인함(fast target_fraction 0.65/0.70/
            # 0.75 스윕이 전부 동일 결과). 따라서 bootstrap 탐색을 생략하고
            # 이론적 최솟값(=light 전용 강제)을 바로 사용한다.
            safety_ratios[tier] = minimum_safety_ratio
            print(
                f"[진행] [{tier}] target_fraction={target_fraction[tier]}이 이론적 최솟값 조건을 "
                f"만족해 bootstrap 탐색 생략, safety_ratio={minimum_safety_ratio:.4f} 고정 "
                f"(경과 {time.time() - train_start:.1f}s)",
                flush=True,
            )
            continue
        print(
            f"[진행] [{tier}] bootstrap 안전계수 탐색 시작 "
            f"(target_fraction={target_fraction[tier]}, 경과 {time.time() - train_start:.1f}s)",
            flush=True,
        )
        safety_ratios[tier] = _find_bootstrap_safety_ratio(
            pred_scores, pred_costs,
            budget_multiplier=multiplier,
            n_bootstrap=n_bootstrap,
            pct=percentile,
            target_fraction=target_fraction[tier],
            grid_size=safety_grid_size,
            rng=rng,
            progress_label=tier,
            rank_scores=rank_scores_for_bootstrap,
        )
        print(
            f"[진행] [{tier}] 안전계수 확정: {safety_ratios[tier]:.4f} "
            f"(경과 {time.time() - train_start:.1f}s)",
            flush=True,
        )

    training_summary = {
        "num_episodes": len(inputs.episodes),
        "folds": folds,
        "ridge_alpha": alpha,
        "hash_bins": hash_bins,
        "cost_quantile_tau": QUANTILE_TAU,
        "cost_quantile_offsets": cost_offsets,
        "safety_method": "bootstrap-percentile",
        "safety_n_bootstrap": n_bootstrap,
        "safety_percentile": percentile,
        "safety_target_fraction": {tier: target_fraction[tier] for tier in TIERS},
        "fast_bootstrap_search_override": (
            dict(fast_bootstrap_search_override) if fast_bootstrap_search_override is not None else None
        ),
        "cost_buckets": cost_buckets,
        "cost_prediction_mode": cost_prediction_mode,
        "cost_bucket_quantile": resolved_bucket_quantile,
        "use_rank_scores": use_rank_scores,
        "rank_pairs_per_episode": rank_pairs_per_episode if use_rank_scores else None,
        "input_sha256": _file_sha256(input_path),
        "outcomes_sha256": _file_sha256(outcomes_path),
    }

    artifact_value = _artifact_dict(
        hash_bins=hash_bins, policy=policy, mean=mean, scale=scale,
        intercept=intercept, coefficients=coefficients,
        cost_offsets=cost_offsets, safety_ratios=safety_ratios,
        training_summary=training_summary,
        cost_prediction_mode=cost_prediction_mode,
        cost_bucket_boundaries=bucket_boundaries,
        cost_bucket_heads=bucket_heads,
        rank_heads=rank_heads if use_rank_scores else None,
        cost_bucket_quantile=resolved_bucket_quantile,
    )
    artifact = our_router.parse_artifact(artifact_value)
    print(f"[진행] artifact 구성 완료, Train self-check 시작 (경과 {time.time() - train_start:.1f}s)", flush=True)

    # Train self-check (참고용, 안전계수 선택엔 미사용)
    train_submissions = [
        our_router.make_submission(inputs, policy, artifact, tier, use_rank_scores=use_rank_scores).submission
        for tier in TIERS
    ]
    train_report = score_submissions(
        inputs, _filter_outcomes_to_inputs(inputs, outcomes), train_submissions, policy
    )
    print(f"[진행] Train self-check 완료 (경과 {time.time() - train_start:.1f}s)", flush=True)

    report: Dict[str, Any] = {
        "report_type": "ossp-our-router-training-v1",
        "policy_id": policy.policy_id,
        "policy_sha256": policy_sha256(policy),
        "training_summary": training_summary,
        "feature_dimension": matrix.shape[1],
        "alpha_objectives": alpha_diagnostics,
        "train_self_check": train_report,
    }

    if validation_input_path is not None and validation_outcomes_path is not None:
        val_inputs = load_input(validation_input_path)
        val_outcomes = load_outcomes(validation_outcomes_path)
        val_submissions = [
            our_router.make_submission(val_inputs, policy, artifact, tier, use_rank_scores=use_rank_scores).submission
            for tier in TIERS
        ]
        val_report = score_submissions(
            val_inputs, _filter_outcomes_to_inputs(val_inputs, val_outcomes), val_submissions, policy
        )
        report["validation_self_check"] = val_report
        training_summary["validation_num_episodes"] = len(val_inputs.episodes)
        training_summary["validation_input_sha256"] = _file_sha256(validation_input_path)
        training_summary["validation_outcomes_sha256"] = _file_sha256(validation_outcomes_path)
        print(f"[진행] Validation self-check 완료 (경과 {time.time() - train_start:.1f}s)", flush=True)

    _write_json_atomic(artifact_path, artifact_value)
    _write_json_atomic(report_path, report)
    print(f"[진행] artifact/report 저장 완료 (총 경과 {time.time() - train_start:.1f}s)", flush=True)
    return report


def _positive_float_list(value: str) -> Tuple[float, ...]:
    try:
        result = tuple(float(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("alpha 목록을 해석할 수 없습니다.") from exc
    if not result or any(not math.isfinite(item) or item <= 0 for item in result):
        raise argparse.ArgumentTypeError("alpha는 0보다 큰 유한한 수여야 합니다.")
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="우리 파이프라인 학습 스크립트")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--outcomes", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--validation-input", type=Path)
    parser.add_argument("--validation-outcomes", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--hash-bins", type=int, default=our_router.DEFAULT_HASH_BINS)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--alphas", type=_positive_float_list, default=_positive_float_list("0.1,1,10,100"))
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--percentile", type=float, default=95.0)
    parser.add_argument("--target-fraction", type=float, default=0.90)
    parser.add_argument("--target-fraction-fast", type=float, default=None,
                         help="fast tier 전용 target_fraction (미지정 시 --target-fraction 사용)")
    parser.add_argument("--target-fraction-balanced", type=float, default=None,
                         help="balanced tier 전용 target_fraction (미지정 시 --target-fraction 사용)")
    parser.add_argument("--target-fraction-premium", type=float, default=None,
                         help="premium tier 전용 target_fraction (미지정 시 --target-fraction 사용)")
    parser.add_argument("--safety-grid-size", type=int, default=61)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--fast-search-grid-low", type=float, default=None,
        help="실험용: fast tier에 한해 bootstrap 탐색을 강제 실행하고 안전계수 grid 하한을 이 값으로 좁힘 "
             "(--fast-search-grid-high와 함께 지정해야 함, balanced/premium에는 영향 없음)",
    )
    parser.add_argument(
        "--fast-search-grid-high", type=float, default=None,
        help="실험용: fast tier 안전계수 grid 상한 (--fast-search-grid-low와 함께 지정)",
    )
    parser.add_argument(
        "--fast-search-grid-size", type=int, default=None,
        help="실험용: fast tier 전용 grid_size (미지정 시 --safety-grid-size 사용)",
    )
    parser.add_argument(
        "--fast-search-n-bootstrap", type=int, default=None,
        help="실험용: fast tier 전용 n_bootstrap (미지정 시 --n-bootstrap 사용)",
    )
    parser.add_argument(
        "--cost-buckets", type=int, default=10, choices=(5, 8, 10),
        help="아이디어 ① 버킷 분류의 버킷 수 (기본 10)",
    )
    parser.add_argument(
        "--cost-prediction-mode", choices=("ridge_regression", "bucket_classification"),
        default="ridge_regression",
        help="artifact에 기록할 기본 비용 예측 방식 (기존 릿지 회귀 head는 항상 병존 생성됨)",
    )
    parser.add_argument(
        "--cost-bucket-quantile", type=float, default=None,
        help="버킷 분류 분위수 수준을 모델 전체에 동일하게 덮어씀 (미지정 시 기존 tau: "
             "light=0.55/ax31=0.60/think=0.65 그대로 사용)",
    )
    parser.add_argument(
        "--use-rank-scores", action="store_true",
        help="아이디어 ② 순위학습 head를 학습하고 Stage C 선택 기준으로 사용 (절대 비용 예측은 "
             "기존 릿지 회귀 그대로 유지, 안전계수도 이 방식 전용으로 새로 탐색됨)",
    )
    parser.add_argument("--rank-pairs-per-episode", type=int, default=20)
    parser.add_argument("--rank-l2", type=float, default=1e-3)
    parser.add_argument("--rank-iterations", type=int, default=200)
    parser.add_argument("--rank-learning-rate", type=float, default=0.5)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    target_fraction = {
        "fast": args.target_fraction_fast if args.target_fraction_fast is not None else args.target_fraction,
        "balanced": args.target_fraction_balanced if args.target_fraction_balanced is not None else args.target_fraction,
        "premium": args.target_fraction_premium if args.target_fraction_premium is not None else args.target_fraction,
    }
    fast_bootstrap_search_override = None
    if args.fast_search_grid_low is not None or args.fast_search_grid_high is not None:
        if args.fast_search_grid_low is None or args.fast_search_grid_high is None:
            print("오류: --fast-search-grid-low/--fast-search-grid-high는 함께 지정해야 합니다.", file=sys.stderr)
            return 2
        fast_bootstrap_search_override = {
            "grid_low": args.fast_search_grid_low,
            "grid_high": args.fast_search_grid_high,
            "grid_size": args.fast_search_grid_size if args.fast_search_grid_size is not None else args.safety_grid_size,
            "n_bootstrap": args.fast_search_n_bootstrap if args.fast_search_n_bootstrap is not None else args.n_bootstrap,
        }
    cost_bucket_quantile = None
    if args.cost_bucket_quantile is not None:
        cost_bucket_quantile = {model_id: args.cost_bucket_quantile for model_id in MODEL_IDS}
    try:
        policy = load_policy(args.policy) if args.policy else load_bundled_policy()
        report = train(
            input_path=args.input,
            outcomes_path=args.outcomes,
            artifact_path=args.artifact,
            report_path=args.report,
            policy=policy,
            hash_bins=args.hash_bins,
            requested_folds=args.folds,
            alpha_candidates=args.alphas,
            n_bootstrap=args.n_bootstrap,
            percentile=args.percentile,
            target_fraction=target_fraction,
            safety_grid_size=args.safety_grid_size,
            seed=args.seed,
            validation_input_path=args.validation_input,
            validation_outcomes_path=args.validation_outcomes,
            fast_bootstrap_search_override=fast_bootstrap_search_override,
            cost_buckets=args.cost_buckets,
            cost_prediction_mode=args.cost_prediction_mode,
            cost_bucket_quantile=cost_bucket_quantile,
            use_rank_scores=args.use_rank_scores,
            rank_pairs_per_episode=args.rank_pairs_per_episode,
            rank_l2=args.rank_l2,
            rank_iterations=args.rank_iterations,
            rank_learning_rate=args.rank_learning_rate,
        )
    except (OSError, ProtocolError, RuntimeError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    print(f"OK: artifact 생성 완료. Train self-check final_score={report['train_self_check']['final_score']}")
    if "validation_self_check" in report:
        print(f"     Dev(validation) final_score={report['validation_self_check']['final_score']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
