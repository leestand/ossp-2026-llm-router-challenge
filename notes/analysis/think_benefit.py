"""Day-1 후속 — 안전 그룹으로 얻을 수 있는 최대 이득의 상한 (train only).

think_predict.py 가 안전 판정한 그룹에 대해, out-of-fold 로 선택된 문항을 think 로
바꿨을 때의 점수 이득과 비용을 잰다. 채택 기준 (6)(train final >= E-safe + 0.025)에
닿을 수 있는지를 보기 위한 것이다. **정책은 건드리지 않는다.**

선택 정의: 8분할 각각에서 그 문항이 평가쪽일 때 선택됐는지를 세어, 과반(>=5/8)이면 선택.
"""

from __future__ import annotations

import math
from collections import defaultdict

from think_predict import (
    FRACTIONS, LIGHT, AX31, THINK, feature_vector, fit_ridge, load_rows,
    predict, think_cost,
)

from ossp_router.heuristic import plan_models

SAFE = {("korean-reading", 0): 0.60, ("korean-reading", 1): 0.40,
        ("symbolic-math", 0): 0.10}


def selection_counts(rows, policy):
    chosen = defaultdict(int)
    seen = defaultdict(int)
    for byte_index in range(8):
        for side in (0, 1):
            train = [r for r in rows if r["digest"][byte_index] % 2 == side]
            evaluate = [r for r in rows if r["digest"][byte_index] % 2 != side]
            if not train or not evaluate:
                continue
            vectors = [feature_vector(r) for r in train]
            targets = [math.log1p(r["think_out"]) for r in train]
            weights = fit_ridge(vectors, targets)
            residuals = defaultdict(list)
            everything = []
            for row, vector, target in zip(train, vectors, targets):
                residual = target - predict(weights, vector)
                everything.append(residual)
                residuals[row["group"]].append(residual)
            global_q = max(everything)
            ratio = max(r["think_in"] / max(1, r["features"].character_count) for r in train)
            by_group = defaultdict(list)
            for row in evaluate:
                by_group[row["group"]].append(row)
            for group, members in by_group.items():
                if group not in SAFE:
                    continue
                quantile = (max(residuals[group]) if len(residuals[group]) >= 20
                            else global_q)
                scored = []
                for row in members:
                    bound = max(0.0, math.expm1(
                        predict(weights, feature_vector(row)) + quantile))
                    scored.append((think_cost(
                        policy, ratio * row["features"].character_count, bound), id(row), row))
                scored.sort(key=lambda item: item[0])
                count = int(len(scored) * SAFE[group])
                for _, _, row in scored[:count]:
                    chosen[id(row)] += 1
                for row in members:
                    seen[id(row)] += 1
    return chosen, seen


def main() -> int:
    rows, policy = load_rows()
    chosen, seen = selection_counts(rows, policy)

    plans = {}
    for tier in ("fast", "balanced", "premium"):
        features = [r["features"] for r in rows]
        plans[tier] = plan_models(features, policy, tier)

    light_total = sum(r[LIGHT][1] for r in rows)
    budget = light_total * 4.0
    current_cost = sum(r[model][1] for r, model in zip(rows, plans["premium"]))
    current_score = sum(r[model][0] for r, model in zip(rows, plans["premium"]))
    print(f"train all-light 총비용 {light_total:.3f} / premium 예산 {budget:.3f}")
    print(f"E-safe premium: 비용 {current_cost:.3f} ({current_cost / budget:.1%} 사용) "
          f"품질 {current_score / len(rows):.4f}")
    headroom_85 = budget * 0.85 - current_cost
    print(f"목표 85% 까지 남은 예산 {headroom_85:.3f} credits\n")

    print(f"{'그룹':<22}{'선택':>6}{'현재모델':>22}{'Δ점수합':>10}{'Δ비용합':>10}"
          f"{'점수/비용':>11}")
    print("-" * 84)
    total_gain = total_cost = 0.0
    for group in sorted(SAFE):
        picked = [r for r in rows if r["group"] == group and chosen[id(r)] * 2 >= seen[id(r)]
                  and seen[id(r)] > 0]
        if not picked:
            continue
        models = defaultdict(int)
        gain = cost = 0.0
        for row in picked:
            index = rows.index(row)
            current = plans["premium"][index]
            models[current] += 1
            gain += row[THINK][0] - row[current][0]
            cost += row[THINK][1] - row[current][1]
        total_gain += gain
        total_cost += cost
        mix = " ".join(f"{k.replace('ax31-light','light').replace('axk1-think','think')}×{v}"
                       for k, v in sorted(models.items()))
        print(f"{group[0] + ' L' + str(group[1]):<22}{len(picked):>6}{mix:>22}"
              f"{gain:>10.2f}{cost:>10.3f}{gain / cost if cost else 0:>11.1f}")

    print("-" * 84)
    print(f"{'합계':<22}{'':>6}{'':>22}{total_gain:>10.2f}{total_cost:>10.3f}")
    tier_gain = total_gain / len(rows)
    print(f"\npremium 품질 이득 {tier_gain:+.4f} → 최종 점수 이득 "
          f"0.3 × {tier_gain:.4f} = **{0.3 * tier_gain:+.4f}**")
    print(f"채택 기준 (6): +0.025 필요 → "
          f"{'통과 가능' if 0.3 * tier_gain >= 0.025 else '미달'}")
    print(f"예산: 추가비용 {total_cost:.3f} vs 85% 여유 {headroom_85:.3f} → "
          f"{'수용 가능' if total_cost <= headroom_85 else '초과'}"
          f" (사용률 {(current_cost + total_cost) / budget:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
