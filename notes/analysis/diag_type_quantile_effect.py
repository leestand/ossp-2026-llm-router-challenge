# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""1회성 진단: (main_type x model_id)별 실제/예측 비용 비율 분포 확인 및
   유형별 분위수 보정을 적용했다면 B5(동시 극단값) 초과 폭이 어떻게
   바뀌었을지 근사 추정한다.

   재학습은 하지 않는다 -- 이미 학습된 build/our-router/artifact.json을
   그대로 사용해서 예측하고, stress39_our_router_check.py의 B5 로직
   (worst_ratio = 전역 max)을 유형별 max로 나눠서 재계산만 한다.
   기존 our_router.py / train_our_router.py / stress39_our_router_check.py는
   전혀 수정하지 않는다.

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\diag_type_quantile_effect.py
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
    types = sorted(set(type_by_id.values()))

    # --- 1~3. (main_type, model_id)별 비율 분포 -----------------------------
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

    print("=== (main_type x model_id) 실제/예측 비용 비율 분포 (24행 목표) ===")
    print(f"{'main_type':<16}{'model_id':<14}{'n':>6}{'p50':>8}{'p95':>8}{'max':>8}")
    type_model_p95: Dict[Tuple[str, str], float] = {}
    type_model_max: Dict[Tuple[str, str], float] = {}
    for t in types:
        for model_id in MODEL_IDS:
            values = ratios.get((t, model_id), [])
            if not values:
                print(f"{t:<16}{model_id:<14}{0:>6}{'N/A':>8}{'N/A':>8}{'N/A':>8}")
                continue
            p50 = percentile(values, 50.0)
            p95 = percentile(values, 95.0)
            vmax = max(values)
            type_model_p95[(t, model_id)] = p95
            type_model_max[(t, model_id)] = vmax
            print(f"{t:<16}{model_id:<14}{len(values):>6}{p50:>8.3f}{p95:>8.3f}{vmax:>8.3f}")

    print("\n=== symbolic-math / code-trace vs 나머지 유형 비교 (p95 기준) ===")
    for model_id in MODEL_IDS:
        others = [
            type_model_p95[(t, model_id)]
            for t in types
            if t not in ("symbolic-math", "code-trace") and (t, model_id) in type_model_p95
        ]
        others_avg = sum(others) / len(others) if others else float("nan")
        sm = type_model_p95.get(("symbolic-math", model_id), float("nan"))
        ct = type_model_p95.get(("code-trace", model_id), float("nan"))
        print(
            f"  {model_id:<14} symbolic-math p95={sm:.3f}  code-trace p95={ct:.3f}  "
            f"나머지 평균 p95={others_avg:.3f}  "
            f"(symbolic-math/나머지 배율={sm / others_avg:.2f}x, code-trace/나머지 배율={ct / others_avg:.2f}x)"
        )

    # --- 4. B5 재계산: 전역 worst_ratio vs 유형별 worst_ratio ----------------
    print("\n=== B5(동시 극단값) 재계산: 전역 worst_ratio vs 유형별(max) worst_ratio ===")
    global_worst_ratio: Dict[str, float] = {}
    for model_id in ("ax31", "axk1-think"):
        all_vals = []
        for t in types:
            all_vals.extend(ratios.get((t, model_id), []))
        global_worst_ratio[model_id] = max(all_vals)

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

        light_total = 0.0
        stressed_total_global = 0.0
        stressed_total_typed = 0.0
        for eid, model_id in zip(all_ids, selected):
            light_total += episode_cost(outcome_index[(eid, policy.light_model_id)], policy)
            if model_id == policy.light_model_id:
                stressed_total_global += episode_cost(outcome_index[(eid, model_id)], policy)
                stressed_total_typed += episode_cost(outcome_index[(eid, model_id)], policy)
            else:
                predicted_cost = predictions[eid][1][model_id]
                t = type_by_id[eid]
                stressed_total_global += predicted_cost * global_worst_ratio[model_id]
                type_worst = type_model_max.get((t, model_id), global_worst_ratio[model_id])
                stressed_total_typed += predicted_cost * type_worst

        stressed_ratio_global = stressed_total_global / light_total
        stressed_ratio_typed = stressed_total_typed / light_total
        passed_global = stressed_ratio_global <= multiplier
        passed_typed = stressed_ratio_typed <= multiplier
        print(
            f"  tier={tier:<9} 한도={multiplier:.4f}  "
            f"전역보정 stressed_ratio={stressed_ratio_global:.4f} ({'PASS' if passed_global else 'FAIL'})  "
            f"유형별보정 stressed_ratio={stressed_ratio_typed:.4f} ({'PASS' if passed_typed else 'FAIL'})  "
            f"초과폭 변화: {stressed_ratio_global - multiplier:.4f} -> {stressed_ratio_typed - multiplier:.4f}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
