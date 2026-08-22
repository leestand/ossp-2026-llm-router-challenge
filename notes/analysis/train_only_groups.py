# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""현행 그룹 단위 fast 정책을 train 데이터만으로 반사실 재도출한다.

`train_only_fast.py`는 단계 2의 **유형 단위** 결정을 재도출했다. 현행 정책은
**그룹(유형 x 길이 구간) 단위**이므로 층위를 맞춰 같은 보수적 기준을 다시 적용한다.

사전 고정 기준 (실행 전 확정)
---------------------------
1. 불안정성: 프롬프트 sha256 바이트 k(0~31)로 반분할, 양방향 -> 그룹당 최대 64회.
       r = (B 실측 문항당 차액) / (A 추정 문항당 차액)
   집계는 **max(r)** 과 p95(r)만. 평균 금지. 한쪽 표본 5문항 미만이면 그 회차 제외.
2. **측정 불가 그룹은 승격 후보에서 제외한다.** r을 잴 수 없다는 것은 안전을
   입증할 수 없다는 뜻이므로, 보수적으로 light를 유지한다.
3. 보수적 비용: 그룹 전체 차액 x max(r).
4. 효율: (train 점수 이득) / (보수적 비용).
5. 선택: 효율 내림차순 그리디(런타임과 동일한 방식)로, 보수적 비용 누계가
       headroom = light_total x (배수 x 목표 - 1)
   을 넘지 않는 동안 승격한다.
6. 선택 결과가 비면 그 등급은 all-light로 후퇴한다.

사용법:
    PYTHONPATH=src python3 notes/analysis/train_only_groups.py
"""

from __future__ import annotations

from decimal import Decimal, localcontext

from train_only_fast import AX31, LIGHT, MIN_SAMPLES, SPLIT_BYTES, load_train

from ossp_router import routing_tables
from ossp_router.protocol import load_bundled_policy

TIER_TARGET = {
    "fast": Decimal("0.85"),
    "balanced": Decimal("0.80"),
    "premium": Decimal("0.85"),
}


def group_of(row):
    bounds = routing_tables.LENGTH_BOUNDS.get(row["type"])
    if bounds is None:
        return None
    low, high = bounds
    chars = row["chars"]
    return (row["type"], 0 if chars <= low else (1 if chars <= high else 2))


def mean_delta(rows):
    count = Decimal(len(rows))
    return sum((r[AX31][1] - r[LIGHT][1] for r in rows), Decimal(0)) / count


def instability(rows):
    groups = sorted({group_of(r) for r in rows})
    samples = {key: [] for key in groups}
    with localcontext() as context:
        context.prec = 80
        for index in SPLIT_BYTES:
            half_a = [r for r in rows if r["digest"][index] % 2 == 0]
            half_b = [r for r in rows if r["digest"][index] % 2 == 1]
            for fit, check in ((half_a, half_b), (half_b, half_a)):
                by_fit, by_check = {}, {}
                for row in fit:
                    by_fit.setdefault(group_of(row), []).append(row)
                for row in check:
                    by_check.setdefault(group_of(row), []).append(row)
                for key in groups:
                    left, right = by_fit.get(key, []), by_check.get(key, [])
                    if len(left) < MIN_SAMPLES or len(right) < MIN_SAMPLES:
                        continue
                    estimated = mean_delta(left)
                    if estimated <= 0:
                        continue
                    samples[key].append(mean_delta(right) / estimated)
    summary = {}
    for key, values in samples.items():
        if not values:
            continue
        ordered = sorted(values)
        summary[key] = {
            "checks": len(ordered),
            "max": ordered[-1],
            "p95": ordered[int(len(ordered) * 0.95) - 1 if len(ordered) > 1 else 0],
        }
    return summary


def main() -> int:
    rows = load_train()
    for row in rows:
        row.setdefault("chars", None)
    # load_train 은 chars 를 담지 않으므로 여기서 다시 계산한다.
    import hashlib
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    episodes = json.loads(
        (root / "data/materialized/train/inputs.json").read_text("utf-8")
    )["episodes"]
    chars_by_digest = {}
    for episode in episodes:
        text = episode.get("prompt")
        if text is None:
            text = "\n".join(m["content"] for m in episode["messages"])
        chars_by_digest[hashlib.sha256(text.encode("utf-8")).digest()] = len(text)
    for row in rows:
        row["chars"] = chars_by_digest[row["digest"]]

    policy = load_bundled_policy()
    summary = instability(rows)

    with localcontext() as context:
        context.prec = 80
        light_total = sum((r[LIGHT][1] for r in rows), Decimal(0))
        members = {}
        for row in rows:
            members.setdefault(group_of(row), []).append(row)

        stats = {}
        for key, group in members.items():
            delta = sum((r[AX31][1] - r[LIGHT][1] for r in group), Decimal(0))
            gain = sum((r[AX31][0] - r[LIGHT][0] for r in group), Decimal(0))
            info = summary.get(key)
            if info is None or delta <= 0 or gain <= 0:
                stats[key] = {"n": len(group), "measurable": False}
                continue
            conservative = delta * info["max"]
            stats[key] = {
                "n": len(group),
                "measurable": True,
                "checks": info["checks"],
                "max_r": info["max"],
                "p95_r": info["p95"],
                "delta": delta,
                "conservative": conservative,
                "gain": gain,
                "efficiency": gain / conservative,
            }

        print(f"=== train {len(rows)}문항 | all-light {light_total:.3f} ===\n")
        print("=== 그룹별 불안정성 (train 내부 64회 분할, 평균 미사용) ===")
        print(f"{'그룹':<24}{'n':>5}{'검사':>6}{'max(r)':>9}{'p95(r)':>9}"
              f"{'차액':>10}{'보수적':>10}{'효율':>9}")
        print("-" * 82)
        measurable = [k for k in stats if stats[k]["measurable"]]
        for key in sorted(measurable, key=lambda k: -stats[k]["efficiency"]):
            s = stats[key]
            print(f"{key[0] + ' L' + str(key[1]):<24}{s['n']:>5}{s['checks']:>6}"
                  f"{s['max_r']:>9.3f}{s['p95_r']:>9.3f}{s['delta']:>10.4f}"
                  f"{s['conservative']:>10.4f}{s['efficiency']:>9.1f}")
        unmeasurable = [k for k in stats if not stats[k]["measurable"]]
        if unmeasurable:
            print("\n측정 불가 -> 승격 후보 제외 (기준 2):")
            for key in sorted(unmeasurable):
                print(f"   {key[0]} L{key[1]}  n={stats[key]['n']}")

        print("\n=== 보수적 기준으로 재도출한 등급별 승격 ===")
        for tier in ("fast", "balanced", "premium"):
            headroom = light_total * (
                policy.tiers[tier].budget_multiplier * TIER_TARGET[tier] - 1
            )
            used = Decimal(0)
            picked = []
            for key in sorted(measurable, key=lambda k: -stats[k]["efficiency"]):
                cost = stats[key]["conservative"]
                if used + cost <= headroom:
                    used += cost
                    picked.append(key)
            gain = sum((stats[k]["gain"] for k in picked), Decimal(0))
            print(f"\n[{tier}] 여유 {headroom:.4f} | 보수적 사용 {used:.4f}"
                  f" ({used / headroom:.1%}) | 그룹 {len(picked)}개"
                  f" | train 점수 이득 {gain / len(rows):+.4f}")
            if tier == "fast":
                for key in picked:
                    print(f"     {key[0]} L{key[1]}  n={stats[key]['n']}"
                          f"  max(r) {stats[key]['max_r']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
