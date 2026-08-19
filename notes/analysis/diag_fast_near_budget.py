# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""1회성 진단: Dev fast tier의 near_budget(budget_ratio=1.190) 원인이
   특정 main_type에 몰려있는지, 고르게 퍼져있는지 확인한다.

   현재 build/our-router/artifact.json (target=0.90, shrink=0.5 기본값)을
   그대로 사용 -- 재학습 없음. 코드 수정 없음, 진단 전용.

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\diag_fast_near_budget.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from ossp_router import heuristic, our_router
from ossp_router.protocol import MODEL_IDS, load_bundled_policy, load_input, load_outcomes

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
    artifact = our_router.load_artifact(ROOT / "build" / "our-router" / "artifact.json")
    dev_inputs = load_input(ROOT / "data" / "dev" / "inputs-base.json")
    dev_outcomes = load_outcomes(ROOT / "data" / "dev" / "outcomes.json")
    outcome_index = {(o.episode_id, o.model_id): o for o in dev_outcomes.outcomes}

    predictions = {ep.episode_id: our_router.predict_episode(ep, artifact) for ep in dev_inputs.episodes}
    type_by_id = {
        ep.episode_id: heuristic.classify_main_type(heuristic.episode_text(ep)) for ep in dev_inputs.episodes
    }

    plan = our_router.make_submission(dev_inputs, policy, artifact, "fast")
    selected_by_id = {d.episode_id: d.model_id for d in plan.submission.decisions}
    all_ids = [ep.episode_id for ep in dev_inputs.episodes]

    print(f"=== Fast tier 현재 상태: predicted_budget_ratio={plan.predicted_budget_ratio:.4f} ===")
    counts = {m: 0 for m in MODEL_IDS}
    for m in selected_by_id.values():
        counts[m] += 1
    print(f"  model_counts: {counts}")

    # --- 1) ax31 승격 문항의 main_type 분포 -----------------------------------
    ax31_ids = [eid for eid in all_ids if selected_by_id[eid] == "ax31"]
    print(f"\n=== 1) ax31 승격 문항({len(ax31_ids)}개) main_type 분포 ===")
    type_counts: Dict[str, int] = {}
    for eid in ax31_ids:
        t = type_by_id[eid]
        type_counts[t] = type_counts.get(t, 0) + 1
    for t, c in sorted(type_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {t:<16} {c:>4}개 ({100.0 * c / len(ax31_ids):.1f}%)")

    # --- 2) 실제/예측 비율 상위 10% 문항의 유형 분포 --------------------------
    ratios: List[Tuple[str, float]] = []
    for eid in ax31_ids:
        outcome = outcome_index[(eid, "ax31")]
        real_cost = episode_cost(outcome, policy)
        predicted_cost = predictions[eid][1]["ax31"]
        ratios.append((eid, real_cost / max(1e-12, predicted_cost)))
    ratios.sort(key=lambda kv: kv[1], reverse=True)
    top10pct_n = max(1, len(ratios) // 10)
    top10pct = ratios[:top10pct_n]
    print(f"\n=== 2) ax31 승격 문항 중 실제/예측 비율 상위 10% ({top10pct_n}개) 유형 분포 ===")
    top_type_counts: Dict[str, int] = {}
    for eid, ratio in top10pct:
        t = type_by_id[eid]
        top_type_counts[t] = top_type_counts.get(t, 0) + 1
    for t, c in sorted(top_type_counts.items(), key=lambda kv: -kv[1]):
        print(f"  {t:<16} {c:>4}개 ({100.0 * c / top10pct_n:.1f}%)")
    print(f"  상위 5개 문항: {[(eid, f'{r:.3f}', type_by_id[eid]) for eid, r in top10pct[:5]]}")

    # --- 3) B5류 계산 (fast tier, ax31 승격 문항 전부 동시 극단값) -----------
    print("\n=== 3) B5류 재계산: fast tier ax31 승격 문항이 동시에 worst_ratio를 맞으면 ===")
    # 전역 worst_ratio (모든 Dev 문항 대상, 유형 무관)
    global_observed = [
        episode_cost(outcome_index[(eid, "ax31")], policy) / max(1e-12, predictions[eid][1]["ax31"])
        for eid in all_ids
    ]
    global_worst_ratio = max(global_observed)

    # 유형별 worst_ratio (전체 Dev 문항 대상, 유형별 max)
    type_worst_ratio: Dict[str, float] = {}
    for t in set(type_by_id.values()):
        type_ids = [eid for eid in all_ids if type_by_id[eid] == t]
        if not type_ids:
            continue
        observed = [
            episode_cost(outcome_index[(eid, "ax31")], policy) / max(1e-12, predictions[eid][1]["ax31"])
            for eid in type_ids
        ]
        type_worst_ratio[t] = max(observed)

    light_total = sum(episode_cost(outcome_index[(eid, policy.light_model_id)], policy) for eid in all_ids)

    def stressed_ratio_using(worst_lookup) -> float:
        total = 0.0
        for eid in all_ids:
            model_id = selected_by_id[eid]
            if model_id == policy.light_model_id:
                total += episode_cost(outcome_index[(eid, model_id)], policy)
            else:
                predicted_cost = predictions[eid][1][model_id]
                total += predicted_cost * worst_lookup(eid)
        return total / light_total

    global_stressed = stressed_ratio_using(lambda eid: global_worst_ratio)
    typed_stressed = stressed_ratio_using(lambda eid: type_worst_ratio.get(type_by_id[eid], global_worst_ratio))

    multiplier = float(policy.tiers["fast"].budget_multiplier)
    print(f"  전역 worst_ratio(ax31) = {global_worst_ratio:.3f}")
    print(f"  유형별 worst_ratio(ax31): {[(t, round(v, 3)) for t, v in sorted(type_worst_ratio.items(), key=lambda kv: -kv[1])]}")
    print(
        f"  전역 기준 stressed_ratio={global_stressed:.4f} "
        f"({'PASS' if global_stressed <= multiplier else 'FAIL'}, 한도 {multiplier:.4f})"
    )
    print(
        f"  유형별 기준 stressed_ratio={typed_stressed:.4f} "
        f"({'PASS' if typed_stressed <= multiplier else 'FAIL'}, 한도 {multiplier:.4f})"
    )

    # --- 4) 결론 판정 (몰려있는지 vs 퍼져있는지) ------------------------------
    print("\n=== 4) 판정 ===")
    n_types_present = len([t for t, c in type_counts.items() if c > 0])
    max_share = max(type_counts.values()) / len(ax31_ids) if ax31_ids else 0.0
    dominant_type = max(type_counts.items(), key=lambda kv: kv[1])[0] if type_counts else None
    top_max_share = max(top_type_counts.values()) / top10pct_n if top10pct_n else 0.0
    top_dominant_type = max(top_type_counts.items(), key=lambda kv: kv[1])[0] if top_type_counts else None
    print(f"  ax31 승격 문항 분포: {n_types_present}개 유형에 걸쳐 있음, 최다 유형={dominant_type}({100*max_share:.1f}%)")
    print(f"  상위10% 비율 이상치 분포: 최다 유형={top_dominant_type}({100*top_max_share:.1f}%)")
    if max_share > 0.5 or top_max_share > 0.5:
        print("  -> 특정 1~2개 유형에 몰려있는 패턴으로 보임")
    else:
        print("  -> 여러 유형에 고르게 퍼져있는 패턴으로 보임")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
