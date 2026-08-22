# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""fast 승격 유형을 train 데이터만으로 반사실 재도출한다.

배경
----
현행 fast 정책(한글 지문 독해 우선 승격)은 train 효율뿐 아니라 **dev에서 관측한
드리프트**를 근거로 골랐다: "산술은 dev에서 1.94배 비싸지고 한글은 1.00배로 안정적"이
선택 이유였다. dev를 본 뒤의 선택이므로 독립 검증이라 부를 수 없다.

이 스크립트는 dev 통계(1.94x, 한글 무드리프트, 오라클 상한)를 **일절 쓰지 않고**
train 내부 반복 분할만으로 같은 결정을 다시 내린다.

사전 고정 기준 (실행 전에 확정, 결과를 보고 바꾸지 않는다)
--------------------------------------------------------
1. 불안정성 측정: 프롬프트 내용 sha256의 바이트 k(0~31)로 train을 반씩 나눠
   A로 유형별 문항당 업그레이드 차액을 추정하고 B에서 실측한다. 양방향으로
   측정하므로 유형당 64회. 지표는
       r = (B 실측 차액) / (A 추정 차액)
   집계는 **최악값 max(r)** 과 **p95(r)** 만 쓴다. 평균은 쓰지 않는다.
   표본이 한쪽에서 5문항 미만인 유형·분할은 제외한다.
2. 보수적 비용: 유형 전체를 ax31로 올릴 때의 비용을
       보수적 차액 = (train 전체 문항당 차액) x n x max(r)
   로 잡는다. 즉 추정기가 최악으로 빗나간 경우를 가정한다.
3. 효율: (train 전체 점수 이득) / (보수적 차액).
4. 선택: fast 목표 사용률 0.85 기준 여유
       headroom = light_total x (1.25 x 0.85 - 1)
   안에서 보수적 차액 합이 headroom 이하가 되도록 점수 이득을 최대화하는
   유형 부분집합을 고른다 (8개 유형 전수 탐색).
5. 판정: 선택된 집합이 비어 있으면 fast는 all-light로 후퇴한다.

사용법:
    PYTHONPATH=src python3 notes/analysis/train_only_fast.py
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from itertools import combinations
from pathlib import Path

from ossp_router.heuristic import classify_main_type
from ossp_router.protocol import load_bundled_policy

ROOT = Path(__file__).resolve().parents[2]
LIGHT, AX31 = "ax31-light", "ax31"
MIN_SAMPLES = 5
SPLIT_BYTES = range(32)
FAST_MULTIPLIER = Decimal("1.25")
FAST_TARGET = Decimal("0.85")


def load_train():
    policy = load_bundled_policy()
    unit = Decimal(policy.token_unit)
    episodes = json.loads(
        (ROOT / "data/materialized/train/inputs.json").read_text("utf-8")
    )["episodes"]
    outcomes = {
        item["episode_id"]: item["models"]
        for item in json.loads(
            (ROOT / "data/train/outcomes.json").read_text("utf-8")
        )["episodes"]
    }
    rows = []
    for episode in episodes:
        text = episode.get("prompt")
        if text is None:
            text = "\n".join(m["content"] for m in episode["messages"])
        models = outcomes[episode["episode_id"]]
        row = {
            "type": classify_main_type(text),
            "digest": hashlib.sha256(text.encode("utf-8")).digest(),
        }
        for model_id in (LIGHT, AX31):
            record = models[model_id]
            rates = policy.models[model_id]
            row[model_id] = (
                Decimal(record["score"]),
                rates.fixed_cost
                + Decimal(record["input_tokens"]) * rates.input_token_rate / unit
                + Decimal(record["output_tokens"]) * rates.output_token_rate / unit,
            )
        rows.append(row)
    return rows


def mean_delta(rows):
    """문항당 업그레이드 차액 (light -> ax31)."""

    count = Decimal(len(rows))
    return sum((r[AX31][1] - r[LIGHT][1] for r in rows), Decimal(0)) / count


def instability(rows):
    """유형별 r = B실측/A추정 의 최악값과 p95. 평균은 쓰지 않는다."""

    families = sorted({row["type"] for row in rows})
    samples: dict = {family: [] for family in families}
    with localcontext() as context:
        context.prec = 80
        for index in SPLIT_BYTES:
            half_a = [r for r in rows if r["digest"][index] % 2 == 0]
            half_b = [r for r in rows if r["digest"][index] % 2 == 1]
            for fit, check in ((half_a, half_b), (half_b, half_a)):
                for family in families:
                    left = [r for r in fit if r["type"] == family]
                    right = [r for r in check if r["type"] == family]
                    if len(left) < MIN_SAMPLES or len(right) < MIN_SAMPLES:
                        continue
                    estimated = mean_delta(left)
                    if estimated <= 0:
                        continue
                    samples[family].append(mean_delta(right) / estimated)
    summary = {}
    for family, values in samples.items():
        if not values:
            continue
        ordered = sorted(values)
        summary[family] = {
            "n_checks": len(ordered),
            "max": ordered[-1],
            "p95": ordered[int(len(ordered) * 0.95) - 1 if len(ordered) > 1 else 0],
        }
    return summary


def main() -> int:
    rows = load_train()
    families = sorted({row["type"] for row in rows})
    summary = instability(rows)

    with localcontext() as context:
        context.prec = 80
        light_total = sum((r[LIGHT][1] for r in rows), Decimal(0))
        headroom = light_total * (FAST_MULTIPLIER * FAST_TARGET - 1)

        stats = {}
        for family in families:
            group = [r for r in rows if r["type"] == family]
            count = len(group)
            delta_total = sum(
                (r[AX31][1] - r[LIGHT][1] for r in group), Decimal(0)
            )
            gain_total = sum(
                (r[AX31][0] - r[LIGHT][0] for r in group), Decimal(0)
            )
            worst = summary.get(family, {}).get("max", Decimal(1))
            conservative = delta_total * worst
            stats[family] = {
                "n": count,
                "delta": delta_total,
                "worst_r": worst,
                "p95_r": summary.get(family, {}).get("p95", Decimal(1)),
                "checks": summary.get(family, {}).get("n_checks", 0),
                "conservative": conservative,
                "gain": gain_total,
                "efficiency": gain_total / conservative if conservative > 0 else Decimal(0),
            }

        print(f"=== train {len(rows)}문항 | all-light 비용 {light_total:.3f} ===")
        print(f"fast 여유 (목표 {FAST_TARGET} x 배수 {FAST_MULTIPLIER}): {headroom:.4f} credits\n")

        print("=== 유형별 업그레이드 차액의 불안정성 (train 내부 분할만, 평균 미사용) ===")
        print(f"{'유형':<20}{'n':>5}{'검사':>6}{'max(r)':>9}{'p95(r)':>9}"
              f"{'차액':>10}{'보수적차액':>12}{'효율':>9}")
        print("-" * 82)
        for family in sorted(stats, key=lambda f: -stats[f]["efficiency"]):
            s = stats[family]
            print(f"{family:<20}{s['n']:>5}{s['checks']:>6}{s['worst_r']:>9.3f}"
                  f"{s['p95_r']:>9.3f}{s['delta']:>10.4f}{s['conservative']:>12.4f}"
                  f"{s['efficiency']:>9.1f}")

        # 사전 고정 기준 4: 전수 탐색으로 이득 최대화
        best = (Decimal(0), ())
        for size in range(len(families) + 1):
            for subset in combinations(families, size):
                cost = sum((stats[f]["conservative"] for f in subset), Decimal(0))
                if cost > headroom:
                    continue
                gain = sum((stats[f]["gain"] for f in subset), Decimal(0))
                if gain > best[0]:
                    best = (gain, subset)

        print(f"\n=== 사전 고정 기준으로 선택된 fast 승격 유형 ===")
        if not best[1]:
            print("  없음 -> fast는 all-light로 후퇴")
        for family in best[1]:
            s = stats[family]
            print(f"  {family:<20} n={s['n']:<5} 보수적차액 {s['conservative']:.4f}"
                  f"  이득 {s['gain']:.1f}점")
        used = sum((stats[f]["conservative"] for f in best[1]), Decimal(0))
        print(f"  보수적 비용 합 {used:.4f} / 여유 {headroom:.4f}"
              f"  (여유의 {used / headroom:.1%})")
        print(f"  train 점수 이득 {best[0] / len(rows):+.4f}")

        print("\n=== 참고: 각 유형 단독 선택 시 ===")
        print(f"{'유형':<20}{'보수적차액':>12}{'여유내':>8}{'이득(점수)':>12}")
        print("-" * 54)
        for family in sorted(stats, key=lambda f: -stats[f]["gain"]):
            s = stats[family]
            fits = "예" if s["conservative"] <= headroom else "아니오"
            print(f"{family:<20}{s['conservative']:>12.4f}{fits:>8}"
                  f"{s['gain'] / len(rows):>+12.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
