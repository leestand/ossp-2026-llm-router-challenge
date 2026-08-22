# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""유형 -> 모델 정책을 오프라인으로 평가한다 (정책 설계용).

유형은 라벨이 아니라 **이식된 분류기**(ossp_router.heuristic)로 정한다.
따라서 분류기 오차까지 반영된, 실제 라우터와 동일한 결과가 나온다.

사용법:
    PYTHONPATH=src python3 notes/analysis/eval_policy.py train
    PYTHONPATH=src python3 notes/analysis/eval_policy.py train dev   # 최종 검증용
"""

from __future__ import annotations

import json
import sys
from decimal import Decimal, localcontext
from pathlib import Path

from ossp_router.heuristic import (
    CODE_TRACE,
    COMMONSENSE_MC,
    COMPETITION_MATH,
    KOREAN_READING,
    LOGIC_PUZZLE,
    LONG_CONTEXT,
    SYMBOLIC_MATH,
    WORD_PROBLEM,
    classify_main_type,
)
from ossp_router.protocol import load_bundled_policy

ROOT = Path(__file__).resolve().parents[2]
LIGHT, AX31, THINK = "ax31-light", "ax31", "axk1-think"

# 설계안: train 예산 85% 이내에서 유형 통째 승격
POLICY = {
    "fast": {
        KOREAN_READING: AX31,
        COMMONSENSE_MC: LIGHT,
        SYMBOLIC_MATH: LIGHT,
        CODE_TRACE: LIGHT,
        LOGIC_PUZZLE: LIGHT,
        WORD_PROBLEM: LIGHT,
        LONG_CONTEXT: LIGHT,
        COMPETITION_MATH: LIGHT,
    },
    "balanced": {
        KOREAN_READING: AX31,
        COMMONSENSE_MC: AX31,
        SYMBOLIC_MATH: AX31,
        CODE_TRACE: AX31,
        LOGIC_PUZZLE: AX31,
        WORD_PROBLEM: AX31,
        LONG_CONTEXT: LIGHT,
        COMPETITION_MATH: LIGHT,
    },
    "premium": {
        KOREAN_READING: AX31,
        COMMONSENSE_MC: THINK,
        SYMBOLIC_MATH: AX31,
        CODE_TRACE: AX31,
        LOGIC_PUZZLE: AX31,
        WORD_PROBLEM: AX31,
        LONG_CONTEXT: AX31,
        COMPETITION_MATH: LIGHT,
    },
}


def load(split: str):
    policy = load_bundled_policy()
    unit = Decimal(policy.token_unit)
    episodes = json.loads(
        (ROOT / "data" / "materialized" / split / "inputs.json").read_text("utf-8")
    )["episodes"]
    outcomes = json.loads(
        (ROOT / "data" / split / "outcomes.json").read_text("utf-8")
    )["episodes"]
    by_id = {item["episode_id"]: item["models"] for item in outcomes}

    rows = []
    for episode in episodes:
        text = episode.get("prompt")
        if text is None:
            text = "\n".join(m["content"] for m in episode["messages"])
        models = by_id[episode["episode_id"]]
        entry = {"main_type": classify_main_type(text)}
        for model_id in (LIGHT, AX31, THINK):
            record = models[model_id]
            rates = policy.models[model_id]
            entry[model_id] = (
                Decimal(record["score"]),
                rates.fixed_cost
                + Decimal(record["input_tokens"]) * rates.input_token_rate / unit
                + Decimal(record["output_tokens"]) * rates.output_token_rate / unit,
            )
        rows.append(entry)
    return rows, policy


def main(splits) -> int:
    for split in splits:
        rows, policy = load(split)
        n = len(rows)
        with localcontext() as context:
            context.prec = 80
            light_total = sum((r[LIGHT][1] for r in rows), Decimal(0))
            print(f"=== {split} ({n} 문항) — all-light 비용 {light_total:.3f} ===")
            print(
                f"{'등급':<10}{'점수':>9}{'all-light대비':>14}"
                f"{'비용':>10}{'한도':>10}{'사용률':>9}{'비고':>10}"
            )
            print("-" * 74)
            final = Decimal(0)
            for tier in ("fast", "balanced", "premium"):
                assign = POLICY[tier]
                cost = sum((r[assign[r["main_type"]]][1] for r in rows), Decimal(0))
                points = sum(
                    (r[assign[r["main_type"]]][0] for r in rows), Decimal(0)
                )
                quality = points / n
                limit = light_total * policy.tiers[tier].budget_multiplier
                usage = cost / limit
                passed = cost <= limit
                base = sum((r[LIGHT][0] for r in rows), Decimal(0)) / n
                final += (quality if passed else Decimal(0)) * policy.tiers[
                    tier
                ].weight
                note = "OK" if usage <= Decimal("0.85") else (
                    "85%초과" if passed else "예산초과!"
                )
                print(
                    f"{tier:<10}{quality:>9.4f}{quality - base:>+14.4f}"
                    f"{cost:>10.3f}{limit:>10.3f}{usage:>8.1%}{note:>10}"
                )
            print(f"{'final_score':<10}{final:>9.4f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:] or ["train"]))
