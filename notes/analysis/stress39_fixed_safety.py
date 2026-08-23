# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""stress39_our_router_check.py의 '안전계수 고정 + 순위학습 반영' 변형본.

원본과의 차이 (의도된 것만):

1. 안전계수를 재도출하지 않는다.
   원본은 시나리오마다 ridge를 재학습하고 bootstrap으로 안전계수를 새로
   구했다(fit_and_calibrate/find_safety_ratio). 이 변형본은 **채택된 아티팩트를
   그대로 쓰고**, 안전계수는 아티팩트 값 또는 --fast/--balanced/--premium
   인자로 주입한다. 따라서 --n-bootstrap/--grid-size/--folds는 없다.
   아티팩트 파일은 절대 수정하지 않는다 (메모리 상 dataclasses.replace만).

2. 순위학습(rank_heads)을 반드시 반영한다.
   원본의 evaluate_scenario는 select_models에 predicted_rank_scores를 넘기지
   않아 순위학습이 꺼진 상태를 검증했다. 이 변형본은 make_submission과 동일하게
   predict_rank_scores()를 계산해 넘긴다. 아티팩트에 rank_heads가 있는데 이
   배선이 빠지면 즉시 에러로 중단한다.

3. premium 경로를 make_submission과 완전히 동일하게 재현한다.
   원본은 fill_ax31_upgrades까지만 했고, 이후 추가된 symbolic-math x think
   중첩 서브예산 축소(_shrink_symbolic_think_subset)와 2차 fill이 빠져 있었다.
   이 변형본은 셋 다 수행한다. 실행 전에 dev 868문항 x 3등급에 대해
   our_router.make_submission()과 선택 결과가 100% 일치하는지 자체 검증한다.

4. simultaneous-worst 3건은 별도 집계한다.
   "선택된 모든 문항이 동시에 관측 최악 배수를 겪는다"는 이론적 상한이라
   구조상 통과 불가능한 진단 지표다. 채택 기준(초과 0건)에서 제외하고
   참고값으로만 보고한다.

시나리오 구성(111건)과 판정 로직은 그대로 유지한다. 다만 재학습이 없으므로
학습셋 조작이던 두 시나리오군의 의미가 아래와 같이 평가셋 조작으로 바뀐다
(건수와 라벨은 유지, 결과 표에도 같은 주석을 남긴다):
  - A 홀드아웃 16회: 절반으로 재학습하는 대신, 채택 아티팩트를 반대쪽 절반에
    평가한다 (구성비 변동 스트레스로만 남는다).
  - B3 tail-holdout: 폭주 문항을 학습에서 제외하는 대신, 채택 아티팩트를
    폭주 문항 집합에만 평가한다.
  - B4 leave-tail-out: 꼬리를 학습에서 빼는 대신, 꼬리를 평가셋에서 뺀다.

실행 예:
  PYTHONPATH=src python notes/analysis/stress39_fixed_safety.py \
    --train-input data/train/inputs-base.json \
    --train-outcomes data/train/outcomes.json \
    --dev-input data/dev/inputs-base.json \
    --artifact src/ossp_router/resources/our-router-artifact.v1.json \
    --fast 0.87 --balanced 0.81 --premium 0.80 \
    --label "(b) 권고" --out /tmp/stress_b.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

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
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "notes" / "analysis"))
import train_our_router  # noqa: E402  (_outcome_cost 재사용)


SIMULTANEOUS_PREFIX = "simultaneous-worst"


# ---------------------------------------------------------------------------
# 공용 준비물 (원본과 동일)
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


# ---------------------------------------------------------------------------
# make_submission()의 라우팅 코어 재현 (중복 episode_id 허용)
# ---------------------------------------------------------------------------

class Predictions:
    """episode_id -> (scores, costs, rank_scores, main_type) 캐시."""

    def __init__(self, inputs: InputBatch, artifact: our_router.OurArtifact) -> None:
        self.use_rank = bool(artifact.rank_heads)
        self.scores: Dict[str, Mapping[str, float]] = {}
        self.costs: Dict[str, Mapping[str, float]] = {}
        self.rank: Dict[str, Mapping[str, float]] = {}
        self.main_type: Dict[str, str] = {}
        for episode in inputs.episodes:
            s, c = our_router.predict_episode(episode, artifact)
            self.scores[episode.episode_id] = s
            self.costs[episode.episode_id] = c
            if self.use_rank:
                self.rank[episode.episode_id] = our_router.predict_rank_scores(episode, artifact)
            self.main_type[episode.episode_id] = heuristic.extract_features(episode).main_type


def route_batch(
    episode_ids_with_repeats: Sequence[str],
    predictions: Predictions,
    policy: RoutingPolicy,
    tier: str,
    safety_ratio: float,
    *,
    symbolic_think_shrink_factor: float = our_router.SYMBOLIC_THINK_SUBBUDGET_SHRINK,
) -> Tuple[Tuple[str, ...], float]:
    """our_router.make_submission()의 선택 로직을 그대로 재현한다.
    make_submission은 InputBatch를 요구해 중복 episode_id를 못 다루므로,
    동일 순서의 호출로 재구성한다 (dev 868문항 x 3등급 100% 일치 검증 대상)."""
    scores = [predictions.scores[eid] for eid in episode_ids_with_repeats]
    costs = [predictions.costs[eid] for eid in episode_ids_with_repeats]
    rank_scores = (
        [predictions.rank[eid] for eid in episode_ids_with_repeats]
        if predictions.use_rank
        else None
    )
    multiplier = float(policy.tiers[tier].budget_multiplier)
    selected, ratio = our_router.select_models(
        scores, costs,
        budget_multiplier=multiplier,
        safety_ratio=safety_ratio,
        predicted_rank_scores=rank_scores,
        allowed_models=our_router._TIER_ALLOWED_MODELS[tier],
    )
    if tier == "premium":
        fill_safety = our_router.PREMIUM_AX31_FILL_SAFETY_RATIO
        selected, ratio = our_router.fill_ax31_upgrades(
            selected, scores, costs,
            budget_multiplier=multiplier, safety_ratio=fill_safety,
        )
        light_total = math.fsum(row[MODEL_IDS[0]] for row in costs)
        subset_indices = [
            index
            for index, (eid, model_id) in enumerate(zip(episode_ids_with_repeats, selected))
            if model_id == "axk1-think" and predictions.main_type[eid] == "symbolic-math"
        ]
        selected = our_router._shrink_symbolic_think_subset(
            selected, scores, costs, subset_indices,
            symbolic_think_shrink_factor, light_total,
        )
        selected, ratio = our_router.fill_ax31_upgrades(
            selected, scores, costs,
            budget_multiplier=multiplier, safety_ratio=fill_safety,
        )
    return selected, ratio


def evaluate_scenario(
    episode_ids_with_repeats: Sequence[str],
    predictions: Predictions,
    outcome_index: Mapping[Tuple[str, str], Outcome],
    policy: RoutingPolicy,
    tier: str,
    safety_ratio: float,
) -> Mapping[str, object]:
    selected, predicted_ratio = route_batch(
        episode_ids_with_repeats, predictions, policy, tier, safety_ratio
    )
    multiplier = float(policy.tiers[tier].budget_multiplier)
    real = raw_score_batch(
        episode_ids_with_repeats, selected, outcome_index, policy, policy.light_model_id
    )
    budget_passed = real["budget_ratio"] <= multiplier
    return {
        "predicted_ratio": predicted_ratio,
        "real_budget_ratio": real["budget_ratio"],
        "budget_limit_ratio": multiplier,
        "budget_passed": budget_passed,
        "tier_score": real["quality_score"] if budget_passed else 0.0,
        "margin_left": multiplier - real["budget_ratio"],
        "overrun_pct": (real["budget_ratio"] / multiplier - 1.0) * 100.0,
        "tier": tier,
    }


# ---------------------------------------------------------------------------
# 자체 검증: make_submission()과 100% 일치하는가
# ---------------------------------------------------------------------------

def selfcheck_against_make_submission(
    dev_inputs: InputBatch,
    policy: RoutingPolicy,
    artifact: our_router.OurArtifact,
) -> bool:
    print("=== 자체 검증: route_batch vs our_router.make_submission (dev) ===")
    predictions = Predictions(dev_inputs, artifact)
    dev_ids = [ep.episode_id for ep in dev_inputs.episodes]
    all_ok = True
    for tier in TIERS:
        plan = our_router.make_submission(dev_inputs, policy, artifact, tier)
        reference = [d.model_id for d in plan.submission.decisions]
        mine, ratio = route_batch(dev_ids, predictions, policy, tier, artifact.tier_safety_ratios[tier])
        match = sum(1 for a, b in zip(reference, mine) if a == b)
        total = len(reference)
        ok = match == total and len(mine) == total
        all_ok = all_ok and ok
        print(
            f"  [{'OK' if ok else 'MISMATCH'}] tier={tier}: {match}/{total} 일치 "
            f"({100.0 * match / total:.2f}%), safety={artifact.tier_safety_ratios[tier]:.6f}, "
            f"predicted_ratio={ratio:.6f} (make_submission {plan.predicted_budget_ratio:.6f})"
        )
    return all_ok


# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-input", type=Path, required=True)
    parser.add_argument("--train-outcomes", type=Path, required=True)
    parser.add_argument("--dev-input", type=Path, required=True, help="자체 검증용 dev 입력")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--fast", type=float, help="fast 안전계수 주입 (미지정 시 아티팩트 값)")
    parser.add_argument("--balanced", type=float)
    parser.add_argument("--premium", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label", default="", help="결과 표에 붙일 라벨")
    parser.add_argument("--out", type=Path, help="결과 JSON 저장 경로")
    parser.add_argument(
        "--skip-selfcheck", action="store_true",
        help="자체 검증 생략 (진단용; 통상 사용 금지)",
    )
    args = parser.parse_args()

    policy = load_policy(args.policy) if args.policy else load_bundled_policy()
    artifact = our_router.load_artifact(args.artifact)

    # --- 안전계수 주입 (아티팩트 파일은 건드리지 않는다) ---------------------
    injected = dict(artifact.tier_safety_ratios)
    overrides = {"fast": args.fast, "balanced": args.balanced, "premium": args.premium}
    for tier, value in overrides.items():
        if value is not None:
            if not 0 < value <= 1:
                raise SystemExit(f"안전계수 {tier}={value} 는 0 초과 1 이하만 허용합니다.")
            injected[tier] = value
    artifact = replace(artifact, tier_safety_ratios=injected)

    print(f"아티팩트: {args.artifact}")
    print(f"안전계수(주입 후): " + ", ".join(f"{t}={injected[t]:.6f}" for t in TIERS))
    print(f"cost_prediction_mode={artifact.cost_prediction_mode}, "
          f"rank_heads={'있음' if artifact.rank_heads else '없음'}")
    if not artifact.rank_heads:
        raise SystemExit(
            "이 아티팩트에는 rank_heads가 없습니다. 순위학습이 꺼진 상태를 검증하게 되므로 중단합니다."
        )

    # --- 자체 검증 ----------------------------------------------------------
    if not args.skip_selfcheck:
        dev_inputs = load_input(args.dev_input)
        if not selfcheck_against_make_submission(dev_inputs, policy, artifact):
            print("\n자체 검증 실패: rank_scores 배선 또는 시나리오 구성이 어긋났습니다. 중단합니다.")
            return 2
        print("  -> 전 등급 100% 일치. 스트레스 테스트를 진행합니다.\n")

    # --- 준비 --------------------------------------------------------------
    inputs = load_input(args.train_input)
    outcomes = load_outcomes(args.train_outcomes)
    outcome_index = build_outcome_index(outcomes)
    all_ids = [ep.episode_id for ep in inputs.episodes]
    rng = random.Random(args.seed)
    predictions = Predictions(inputs, artifact)
    safety_of = artifact.tier_safety_ratios

    results: List[Dict[str, object]] = []

    def record(label: str, tier: str, r: Mapping[str, object]) -> None:
        results.append({"label": label, **r})
        flag = "FAIL" if not r["budget_passed"] else ("근접" if r["margin_left"] < 0.05 else "OK")
        print(f"  [{flag}] {label}: budget_ratio={r['real_budget_ratio']:.4f} "
              f"(한도 {r['budget_limit_ratio']:.4f})")

    # === A. 홀드아웃 16회 (재학습 없음 -> 평가 절반 구성비 스트레스) ==========
    print("=== A. 홀드아웃 16회 (8 바이트 위치 x 2 방향, 평가셋 절반) ===")
    for byte_pos in range(8):
        group0, group1 = byte_split(all_ids, byte_pos)
        for direction, eval_ids in enumerate([group1, group0]):
            for tier in TIERS:
                r = evaluate_scenario(eval_ids, predictions, outcome_index, policy, tier, safety_of[tier])
                record(f"holdout byte={byte_pos} dir={direction} tier={tier}", tier, r)

    # === B1. 구성비 왜곡 =====================================================
    print("\n=== B1. 구성비 왜곡 (유형별 3배 오버샘플 / 90% 제거) ===")
    types = sorted({predictions.main_type[eid] for eid in all_ids})
    for t in types:
        type_ids = [eid for eid in all_ids if predictions.main_type[eid] == t]
        other_ids = [eid for eid in all_ids if predictions.main_type[eid] != t]
        oversampled = other_ids + type_ids * 3
        undersampled = other_ids + type_ids[: max(1, len(type_ids) // 10)]
        for label_suffix, batch in [("3x오버", oversampled), ("90%제거", undersampled)]:
            for tier in TIERS:
                r = evaluate_scenario(batch, predictions, outcome_index, policy, tier, safety_of[tier])
                record(f"composition type={t} {label_suffix} tier={tier}", tier, r)

    # === B2. tail bootstrap 3회 ==============================================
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
            r = evaluate_scenario(batch, predictions, outcome_index, policy, tier, safety_of[tier])
            record(f"tail-bootstrap top{pct_tail}% tier={tier}", tier, r)

    # === B3. tail holdout 1회 (폭주 문항만 평가) ==============================
    print("\n=== B3. tail holdout 1회 (think 비용 상위 5% 집합만 평가) ===")
    think_cost_of = {eid: episode_cost(outcome_index[(eid, "axk1-think")], policy) for eid in all_ids}
    ranked_by_think = sorted(all_ids, key=lambda eid: think_cost_of[eid], reverse=True)
    monster_ids = ranked_by_think[: max(1, len(ranked_by_think) * 5 // 100)]
    for tier in TIERS:
        r = evaluate_scenario(monster_ids, predictions, outcome_index, policy, tier, safety_of[tier])
        record(f"tail-holdout monsters={len(monster_ids)} tier={tier}", tier, r)

    # === B4. leave-tail-out 2회 (꼬리를 평가셋에서 제외) =======================
    print("\n=== B4. leave-tail-out 2회 (비용 상위 1%/5% 평가셋 제외) ===")
    for pct_tail in (1, 5):
        excluded = set(ranked_ids[: max(1, len(ranked_ids) * pct_tail // 100)])
        keep_ids = [eid for eid in all_ids if eid not in excluded]
        for tier in TIERS:
            r = evaluate_scenario(keep_ids, predictions, outcome_index, policy, tier, safety_of[tier])
            record(f"leave-tail-out top{pct_tail}% tier={tier}", tier, r)

    # === B5. 동시 극단값 (진단 전용, 채택 기준 제외) ===========================
    print("\n=== B5. 동시 극단값 (진단 전용 -- 채택 기준에서 제외) ===")
    for tier in TIERS:
        multiplier = float(policy.tiers[tier].budget_multiplier)
        selected, _ = route_batch(all_ids, predictions, policy, tier, safety_of[tier])
        worst_ratio: Dict[str, float] = {}
        for model_id in ("ax31", "axk1-think"):
            worst_ratio[model_id] = max(
                episode_cost(outcome_index[(eid, model_id)], policy)
                / max(1e-12, predictions.costs[eid][model_id])
                for eid in all_ids
            )
        stressed_total, light_total = 0.0, 0.0
        for eid, model_id in zip(all_ids, selected):
            light_total += episode_cost(outcome_index[(eid, policy.light_model_id)], policy)
            if model_id == policy.light_model_id:
                stressed_total += episode_cost(outcome_index[(eid, model_id)], policy)
            else:
                stressed_total += predictions.costs[eid][model_id] * worst_ratio[model_id]
        stressed_ratio = stressed_total / light_total
        passed = stressed_ratio <= multiplier
        print(f"  [{'FAIL' if not passed else 'OK'}] {SIMULTANEOUS_PREFIX} tier={tier}: "
              f"worst_ratio(ax31)={worst_ratio['ax31']:.3f}, "
              f"worst_ratio(think)={worst_ratio['axk1-think']:.3f} -> "
              f"stressed_budget_ratio={stressed_ratio:.4f} (한도 {multiplier:.4f})")
        results.append({
            "label": f"{SIMULTANEOUS_PREFIX} tier={tier}",
            "tier": tier,
            "budget_passed": passed,
            "real_budget_ratio": stressed_ratio,
            "budget_limit_ratio": multiplier,
            "margin_left": multiplier - stressed_ratio,
            "overrun_pct": (stressed_ratio / multiplier - 1.0) * 100.0,
        })

    # === 총괄 ===============================================================
    core = [r for r in results if not str(r["label"]).startswith(SIMULTANEOUS_PREFIX)]
    diagnostic = [r for r in results if str(r["label"]).startswith(SIMULTANEOUS_PREFIX)]
    core_failed = [r for r in core if not r["budget_passed"]]
    core_near = [
        r for r in core
        if r["budget_passed"] and r["budget_limit_ratio"] - r["real_budget_ratio"] < 0.05
    ]
    diag_failed = [r for r in diagnostic if not r["budget_passed"]]

    print("\n=== 총괄" + (f" {args.label}" if args.label else "") + " ===")
    print(f"안전계수: " + ", ".join(f"{t}={injected[t]:.6f}" for t in TIERS))
    print(f"[채택 기준] 본 시나리오 {len(core)}건 중 초과 {len(core_failed)}건, "
          f"5%p 미만 여유(근접) {len(core_near)}건")
    print(f"[참고] {SIMULTANEOUS_PREFIX} {len(diagnostic)}건 중 초과 {len(diag_failed)}건 "
          f"(이론적 상한 -- 채택 기준 제외)")
    if core_failed:
        print("초과한 시나리오 (본 기준):")
        for r in core_failed:
            print(f"  - {r['label']}: budget_ratio={r['real_budget_ratio']:.4f} "
                  f"(한도 {r['budget_limit_ratio']:.4f}, 초과 {r['overrun_pct']:+.2f}%)")
    if core_near:
        print("근접(여유 5%p 미만) 시나리오:")
        for r in core_near:
            print(f"  - {r['label']}: budget_ratio={r['real_budget_ratio']:.4f} "
                  f"(한도 {r['budget_limit_ratio']:.4f})")

    if args.out:
        args.out.write_text(json.dumps({
            "label": args.label,
            "safety_ratios": injected,
            "core_total": len(core),
            "core_failed": len(core_failed),
            "core_near": len(core_near),
            "diagnostic_failed": len(diag_failed),
            "results": results,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n결과 저장: {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
