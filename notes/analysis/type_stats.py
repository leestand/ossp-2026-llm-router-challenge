# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""유형별 비용·점수 통계 (오프라인 분석 전용).

outcomes.json(정답지)을 읽으므로 라우터 런타임 코드에 포함시키면 안 된다.
비용식은 src/ossp_router/scoring.py._cost 와 동일하게 Decimal로 계산한다.

사용법:
    PYTHONPATH=src python3 notes/analysis/type_stats.py train
    PYTHONPATH=src python3 notes/analysis/type_stats.py dev
"""

from __future__ import annotations

import json
import sys
from decimal import Decimal, localcontext
from pathlib import Path

from ossp_router.protocol import load_bundled_policy

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("ax31-light", "ax31", "axk1-think")
LABEL_FILE = {"train": "train_labels.json", "dev": "dev_labels_fixed.json"}


def load_rows(split: str):
    """episode_id -> {model_id: (score, cost)} 와 라벨을 합쳐 반환."""

    policy = load_bundled_policy()
    unit = Decimal(policy.token_unit)
    raw = json.loads((ROOT / "data" / split / "outcomes.json").read_text("utf-8"))
    labels = json.loads(
        (ROOT / "notes" / LABEL_FILE[split]).read_text("utf-8")
    )

    rows = []
    for episode in raw["episodes"]:
        entry = {"episode_id": episode["episode_id"]}
        for model_id in MODELS:
            record = episode["models"][model_id]
            rates = policy.models[model_id]
            cost = (
                rates.fixed_cost
                + Decimal(record["input_tokens"]) * rates.input_token_rate / unit
                + Decimal(record["output_tokens"]) * rates.output_token_rate / unit
            )
            entry[model_id] = (Decimal(record["score"]), cost)
        label = labels.get(episode["episode_id"])
        entry["main_type"] = label[0] if label else "(라벨없음)"
        rows.append(entry)
    return rows, policy


def main(split: str) -> int:
    rows, policy = load_rows(split)
    n_total = len(rows)

    by_type: dict[str, list] = {}
    for row in rows:
        by_type.setdefault(row["main_type"], []).append(row)

    with localcontext() as context:
        context.prec = 80

        totals = {
            model_id: sum((r[model_id][1] for r in rows), Decimal(0))
            for model_id in MODELS
        }
        scores = {
            model_id: sum((r[model_id][0] for r in rows), Decimal(0))
            for model_id in MODELS
        }
        light_total = totals["ax31-light"]

        print(f"=== {split} 전체 ({n_total} 문항) ===")
        for model_id in MODELS:
            print(
                f"  all-{model_id:<11} 평균점수 {scores[model_id] / n_total:.4f}"
                f"   총비용 {totals[model_id]:.3f}"
                f"   비용비 {totals[model_id] / light_total:.3f}x"
            )
        print()
        print("  등급별 예산 (all-light 비용 x 배수):")
        for tier in ("fast", "balanced", "premium"):
            multiplier = policy.tiers[tier].budget_multiplier
            limit = light_total * multiplier
            print(
                f"    {tier:<9} {limit:>8.3f} credits"
                f"   (여유 {limit - light_total:>7.3f})"
                f"   85% 목표 {limit * Decimal('0.85'):>8.3f}"
                f"   88% 목표 {limit * Decimal('0.88'):>8.3f}"
            )
        print()

        header = (
            f"{'유형':<16}{'n':>5}"
            f"{'light':>8}{'ax31':>8}{'think':>8}"
            f"{'ax31효율':>10}{'think효율':>10}"
            f"{'light단가':>11}{'ax31단가':>10}{'think단가':>11}"
            f"{'ax31Δ총액':>11}"
        )
        print(header)
        print("-" * 110)

        # ax31 효율이 높은 순으로 정렬해 업그레이드 우선순위를 바로 읽게 한다.
        summary = []
        for main_type, group in by_type.items():
            count = len(group)
            mean_score = {
                model_id: sum((r[model_id][0] for r in group), Decimal(0)) / count
                for model_id in MODELS
            }
            mean_cost = {
                model_id: sum((r[model_id][1] for r in group), Decimal(0)) / count
                for model_id in MODELS
            }
            delta_cost_ax31 = mean_cost["ax31"] - mean_cost["ax31-light"]
            delta_cost_think = mean_cost["axk1-think"] - mean_cost["ax31-light"]
            eff_ax31 = (
                (mean_score["ax31"] - mean_score["ax31-light"]) / delta_cost_ax31
                if delta_cost_ax31 > 0
                else Decimal(0)
            )
            eff_think = (
                (mean_score["axk1-think"] - mean_score["ax31-light"])
                / delta_cost_think
                if delta_cost_think > 0
                else Decimal(0)
            )
            summary.append(
                (
                    eff_ax31,
                    main_type,
                    count,
                    mean_score,
                    mean_cost,
                    eff_think,
                    delta_cost_ax31 * count,
                )
            )

        for (
            eff_ax31,
            main_type,
            count,
            mean_score,
            mean_cost,
            eff_think,
            delta_total_ax31,
        ) in sorted(summary, reverse=True, key=lambda item: item[0]):
            width = 16 - (len(main_type.encode("utf-8")) - len(main_type)) // 2
            print(
                f"{main_type:<{width}}{count:>5}"
                f"{mean_score['ax31-light']:>8.3f}"
                f"{mean_score['ax31']:>8.3f}"
                f"{mean_score['axk1-think']:>8.3f}"
                f"{eff_ax31:>10.1f}{eff_think:>10.1f}"
                f"{mean_cost['ax31-light']:>11.5f}"
                f"{mean_cost['ax31']:>10.5f}"
                f"{mean_cost['axk1-think']:>11.5f}"
                f"{delta_total_ax31:>11.4f}"
            )

    print()
    print("* 효율 = (평균점수 증가) / (문항당 평균비용 증가)  — 클수록 먼저 올릴 가치")
    print("* ax31Δ총액 = 이 유형 전체를 ax31로 올릴 때 추가되는 총 credits")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "train"))
