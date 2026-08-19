# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""1회성 진단: B5(동시 극단값)의 "max" 근거가 단일 이상치인지, 두꺼운 꼬리인지
   확인하고, max 대신 p99를 썼을 때 stressed_ratio가 얼마나 바뀌는지,
   그리고 canonical 정책이 symbolic-math x axk1-think 조합을 실제로 얼마나
   승격시키는지(노출량) 확인한다.

   재학습 없음 -- build/our-router/artifact.json을 그대로 사용.
   기존 our_router.py / train_our_router.py / stress39_our_router_check.py /
   diag_type_quantile_effect.py는 전혀 수정하지 않는다.

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\diag_b5_outlier_shape.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from ossp_router import heuristic, our_router
from ossp_router.protocol import MODEL_IDS, TIERS, load_bundled_policy, load_input, load_outcomes

ROOT = Path(__file__).resolve().parents[2]


def episode_cost(outcome, policy) -> float:
    rates = policy.models[outcome.model_id]
    unit = float(policy.token_unit)
    return (
        float(rates.fixed_cost)
        + outcome.input_tokens * float(rates.input_token_rate) / unit
        + outcome.output_tokens * float(rates.output_token_rate) / unit
    )


def percentile(values: List[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    k = (len(ordered) - 1) * (pct / 100.0)
    lower, upper = int(k), min(int(k) + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (k - lower)


def describe_tail(label: str, values: List[float]) -> None:
    p95 = percentile(values, 95.0)
    p99 = percentile(values, 99.0)
    vmax = max(values)
    exceed_p95 = [v for v in values if v > p95]
    top5 = sorted(values, reverse=True)[:5]
    print(f"  {label}: n={len(values)}  p95={p95:.3f}  p99={p99:.3f}  max={vmax:.3f}")
    print(f"    p95 초과 문항 수: {len(exceed_p95)} / {len(values)} "
          f"({100.0 * len(exceed_p95) / len(values):.1f}%)")
    print(f"    상위 5개 값: {[f'{v:.3f}' for v in top5]}")
    print(f"    max/p99 배율: {vmax / p99:.2f}x  (1.0에 가까우면 두꺼운 꼬리, 훨씬 크면 단일 이상치 성격)")


def main() -> int:
    policy = load_bundled_policy()
    inputs = load_input(ROOT / "data" / "train" / "inputs-base.json")
    outcomes = load_outcomes(ROOT / "data" / "train" / "outcomes.json")
    artifact = our_router.load_artifact(ROOT / "build" / "our-router" / "artifact.json")

    outcome_index = {(o.episode_id, o.model_id): o for o in outcomes.outcomes}
    type_by_id: Dict[str, str] = {}
    predictions: Dict[str, Tuple[Dict[str, float], Dict[str, float]]] = {}
    for episode in inputs.episodes:
        text = heuristic.episode_text(episode)
        type_by_id[episode.episode_id] = heuristic.classify_main_type(text)
        predictions[episode.episode_id] = our_router.predict_episode(episode, artifact)

    all_ids = [ep.episode_id for ep in inputs.episodes]

    ratios: Dict[Tuple[str, str], List[float]] = {}
    for eid in all_ids:
        t = type_by_id[eid]
        _scores, costs = predictions[eid]
        for model_id in MODEL_IDS:
            outcome = outcome_index[(eid, model_id)]
            real_cost = episode_cost(outcome, policy)
            predicted_cost = costs[model_id]
            ratio = real_cost / max(1e-12, predicted_cost)
            ratios.setdefault((t, model_id), []).append(ratio)

    # --- 1. symbolic-math x ax31-light 꼬리 모양 ------------------------------
    print("=== 1. symbolic-math x ax31-light (max=28.289 근거) ===")
    describe_tail("symbolic-math / ax31-light", ratios[("symbolic-math", "ax31-light")])

    # --- 2. axk1-think 상위 3유형 꼬리 모양 -----------------------------------
    print("\n=== 2. axk1-think 상위 3유형 (symbolic-math, word-problem, commonsense-mc) ===")
    for t in ("symbolic-math", "word-problem", "commonsense-mc"):
        describe_tail(f"{t} / axk1-think", ratios[(t, "axk1-think")])

    # --- 3. B5를 max 대신 p99로 재계산 (전역, 원래 B5와 동일하게 모델 단위) ---
    print("\n=== 3. B5 재계산: 전역 max vs 전역 p99 ===")
    global_max: Dict[str, float] = {}
    global_p99: Dict[str, float] = {}
    for model_id in ("ax31", "axk1-think"):
        all_vals: List[float] = []
        for t in set(type_by_id.values()):
            all_vals.extend(ratios.get((t, model_id), []))
        global_max[model_id] = max(all_vals)
        global_p99[model_id] = percentile(all_vals, 99.0)
        print(f"  {model_id}: global max={global_max[model_id]:.3f}  global p99={global_p99[model_id]:.3f}")

    print()
    tier_selection: Dict[str, List[str]] = {}
    for tier in TIERS:
        multiplier = float(policy.tiers[tier].budget_multiplier)
        safety = artifact.tier_safety_ratios[tier]
        scores_batch = [predictions[eid][0] for eid in all_ids]
        costs_batch = [predictions[eid][1] for eid in all_ids]
        selected, _ = our_router.select_models(
            scores_batch, costs_batch, budget_multiplier=multiplier, safety_ratio=safety
        )
        if tier == "premium":
            selected, _ = our_router.fill_ax31_upgrades(
                selected, scores_batch, costs_batch,
                budget_multiplier=multiplier,
                safety_ratio=our_router.PREMIUM_AX31_FILL_SAFETY_RATIO,
            )
        tier_selection[tier] = selected

        light_total = 0.0
        stressed_total_max = 0.0
        stressed_total_p99 = 0.0
        for eid, model_id in zip(all_ids, selected):
            light_total += episode_cost(outcome_index[(eid, policy.light_model_id)], policy)
            if model_id == policy.light_model_id:
                stressed_total_max += episode_cost(outcome_index[(eid, model_id)], policy)
                stressed_total_p99 += episode_cost(outcome_index[(eid, model_id)], policy)
            else:
                predicted_cost = predictions[eid][1][model_id]
                stressed_total_max += predicted_cost * global_max[model_id]
                stressed_total_p99 += predicted_cost * global_p99[model_id]

        ratio_max = stressed_total_max / light_total
        ratio_p99 = stressed_total_p99 / light_total
        print(
            f"  tier={tier:<9} 한도={multiplier:.4f}  "
            f"max기준 stressed_ratio={ratio_max:.4f} ({'PASS' if ratio_max <= multiplier else 'FAIL'})  "
            f"p99기준 stressed_ratio={ratio_p99:.4f} ({'PASS' if ratio_p99 <= multiplier else 'FAIL'})"
        )

    # --- 4. canonical 정책의 symbolic-math x axk1-think 실제 노출량 ----------
    print("\n=== 4. canonical 정책의 symbolic-math x axk1-think 노출량 (티어별) ===")
    symbolic_math_ids = {eid for eid in all_ids if type_by_id[eid] == "symbolic-math"}
    total_symbolic_math = len(symbolic_math_ids)
    for tier in TIERS:
        selected = tier_selection[tier]
        promoted = sum(
            1 for eid, model_id in zip(all_ids, selected)
            if eid in symbolic_math_ids and model_id == "axk1-think"
        )
        total_axk1_think = sum(1 for model_id in selected if model_id == "axk1-think")
        print(
            f"  tier={tier:<9} symbolic-math->axk1-think 승격 문항 수={promoted} / "
            f"symbolic-math 전체={total_symbolic_math} ({100.0 * promoted / total_symbolic_math:.1f}%)  |  "
            f"전체 문항 대비={100.0 * promoted / len(all_ids):.2f}%  |  "
            f"해당 티어 axk1-think 전체 선택 중 symbolic-math 비중="
            f"{(100.0 * promoted / total_axk1_think) if total_axk1_think else 0.0:.1f}% "
            f"(axk1-think 총 선택={total_axk1_think})"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
