# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""동결 정책의 dev 예측 범위를 **train 데이터만으로** 산출한다.

공식 (실행 전 고정)
------------------
35종 스트레스 배치(양방향 16분할 + 구성비 왜곡 16 + tail 3)를 실제 plan_models 로
돌려 얻은 값으로:

    quality 예상 범위      = [ min(quality), max(quality) ]           35개 배치
    r 범위                 = [ min(r), max(r) ],  r = 실사용률/추정사용률
    budget_ratio 예상 범위 = train 사용률 x [min(r), max(r)] x 등급 배수
    final_score 예상 범위  = 가중합의 [최소, 최대]

dev 통계는 어떤 형태로도 쓰지 않는다.

사용법:
    PYTHONPATH=src:notes/analysis python3 notes/analysis/declare_range.py
"""

from __future__ import annotations

import hashlib
from decimal import Decimal, localcontext
from pathlib import Path

from preregistered_ab import (
    TIERS,
    TIER_TARGET,
    group_key,
    install_refit,
    install_shipped,
    load_rows,
    run_batch,
    scenarios,
)

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    rows, policy = load_rows()
    install_shipped("A")
    base = {tier: run_batch(rows, policy, tier) for tier in TIERS}

    span = {tier: {"quality": [], "r": []} for tier in TIERS}
    for _label, fit, evaluate_rows in scenarios(rows):
        if fit is None:
            install_shipped("A")
            usable = evaluate_rows
        else:
            bounds, weight = install_refit(fit, "A")
            usable = [
                r
                for r in evaluate_rows
                if r["type"] in bounds and group_key(r["features"]) in weight
            ]
        if not usable:
            continue
        for tier in TIERS:
            result = run_batch(usable, policy, tier)
            if result is None:
                continue
            span[tier]["quality"].append(result["quality"])
            span[tier]["r"].append(result["r"])
    install_shipped("A")

    with localcontext() as context:
        context.prec = 80
        print("=== 동결 정책 코드 지문 ===")
        for name in ("src/ossp_router/heuristic.py", "src/ossp_router/routing_tables.py"):
            digest = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            print(f"  {name}: {digest}")

        print(f"\n=== train 기준값 ===")
        print(f"{'등급':<10}{'quality':>10}{'사용률':>10}{'배수':>7}")
        print("-" * 38)
        for tier in TIERS:
            print(f"{tier:<10}{base[tier]['quality']:>10.4f}"
                  f"{base[tier]['usage']:>10.1%}"
                  f"{policy.tiers[tier].budget_multiplier:>7}")

        print(f"\n=== train-only 예측 범위 (35종 스트레스 배치, n={len(span['fast']['quality'])}) ===")
        print(f"{'등급':<10}{'quality 범위':>22}{'r 범위':>18}{'budget_ratio 범위':>24}")
        print("-" * 76)
        low_final = Decimal(0)
        high_final = Decimal(0)
        for tier in TIERS:
            qualities = sorted(span[tier]["quality"])
            ratios = sorted(span[tier]["r"])
            multiplier = policy.tiers[tier].budget_multiplier
            usage = base[tier]["usage"]
            low_ratio = usage * ratios[0] * multiplier
            high_ratio = usage * ratios[-1] * multiplier
            weight = policy.tiers[tier].weight
            low_final += qualities[0] * weight
            high_final += qualities[-1] * weight
            print(
                f"{tier:<10}{f'{qualities[0]:.4f} ~ {qualities[-1]:.4f}':>22}"
                f"{f'{ratios[0]:.3f} ~ {ratios[-1]:.3f}':>18}"
                f"{f'{low_ratio:.3f} ~ {high_ratio:.3f}':>24}"
            )
        print(f"\nfinal_score 예상 범위: {low_final:.4f} ~ {high_final:.4f}")
        print(f"near_budget 임계 (배수 x 0.95): "
              + ", ".join(
                  f"{tier} {policy.tiers[tier].budget_multiplier * policy.budget_warning_ratio:.4f}"
                  for tier in TIERS
              ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
