"""단계 3 설계: 유형 x 길이 구간 그룹 배낭 정책의 상수를 train에서 산출한다.

- 길이 구간 경계는 유형별 train 3분위수(33%/67%)로 정한다. 임의 숫자를 쓰지 않는다.
- 그룹별 비용 배수는 단가가 아니라 **train 실측 평균 비용비**로 잡는다.
  (단가 기반 배수는 think를 6.565x로 보지만 실제는 23x다.)
- 승격 후보는 '점수이득 / 추정비용증가'로 정렬한 고정 리스트 -> 순서 불변.

사용법:
    PYTHONPATH=src python3 notes/analysis/design_groups.py
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from pathlib import Path
from statistics import quantiles

from ossp_router.heuristic import classify_main_type
from ossp_router.protocol import load_bundled_policy

ROOT = Path(__file__).resolve().parents[2]
LIGHT, AX31, THINK = "ax31-light", "ax31", "axk1-think"
TARGETS = (AX31, THINK)
SAFETY = Decimal("0.85")
# 등급별 목표 사용률. balanced는 홀드아웃 최악값이 92.2%로 가장 빡빡해 80%로 낮춘다.
TIER_SAFETY = {
    "fast": Decimal("0.85"),
    "balanced": Decimal("0.80"),
    "premium": Decimal("0.85"),
}


def load(split: str):
    policy = load_bundled_policy()
    unit = Decimal(policy.token_unit)
    episodes = json.loads(
        (ROOT / "data" / "materialized" / split / "inputs.json").read_text("utf-8")
    )["episodes"]
    outcomes = {
        item["episode_id"]: item["models"]
        for item in json.loads(
            (ROOT / "data" / split / "outcomes.json").read_text("utf-8")
        )["episodes"]
    }
    rows = []
    for episode in episodes:
        text = episode.get("prompt")
        if text is None:
            text = "\n".join(m["content"] for m in episode["messages"])
        models = outcomes[episode["episode_id"]]
        entry = {
            "type": classify_main_type(text),
            "chars": len(text),
            "digest": hashlib.sha256(text.encode("utf-8")).digest(),
        }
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


def bucket_bounds(rows):
    """유형별 길이 3분위 경계 (train에서만 산출)."""

    bounds = {}
    by_type = {}
    for row in rows:
        by_type.setdefault(row["type"], []).append(row["chars"])
    for main_type, lengths in by_type.items():
        if len(lengths) >= 3:
            cuts = quantiles(lengths, n=3, method="inclusive")
            bounds[main_type] = (int(cuts[0]), int(cuts[1]))
        else:
            bounds[main_type] = (0, 0)
    return bounds


def group_of(row, bounds):
    low, high = bounds[row["type"]]
    index = 0 if row["chars"] <= low else (1 if row["chars"] <= high else 2)
    return (row["type"], index)


def _upper_quantile(values, fraction=Decimal("0.75")):
    """그룹 내 상위 분위수 (보수적 배수용). 표본이 작아도 동작한다."""

    ordered = sorted(values)
    index = int(fraction * (len(ordered) - 1))
    return ordered[index]


def calibrate(rows, bounds, conservative=(), fraction=Decimal("0.75")):
    """그룹별 상수: light 평균비용, 모델별 비용배수, 모델별 점수이득.

    conservative 에 든 모델은 평균 대신 그룹 내 p75 비용으로 배수를 잡는다.
    """

    groups = {}
    for row in rows:
        groups.setdefault(group_of(row, bounds), []).append(row)
    table = {}
    with localcontext() as context:
        context.prec = 80
        for key, members in groups.items():
            count = Decimal(len(members))
            light_cost = sum((m[LIGHT][1] for m in members), Decimal(0)) / count
            light_score = sum((m[LIGHT][0] for m in members), Decimal(0)) / count
            entry = {"n": len(members), "light_cost": light_cost, "mult": {LIGHT: Decimal(1)},
                     "gain": {LIGHT: Decimal(0)}}
            for model_id in TARGETS:
                if model_id in conservative:
                    cost = _upper_quantile(
                        [m[model_id][1] for m in members], fraction
                    )
                else:
                    cost = sum((m[model_id][1] for m in members), Decimal(0)) / count
                score = sum((m[model_id][0] for m in members), Decimal(0)) / count
                entry["mult"][model_id] = cost / light_cost
                entry["gain"][model_id] = score - light_score
            table[key] = entry
    return table


def holdout(
    rows,
    policy,
    conservative=(),
    think_types=None,
    fraction=Decimal("0.75"),
    split_byte=0,
    quiet=False,
):
    """train을 내용 해시로 반씩 갈라 A로 보정하고 B에서 평가한다.

    split_byte 를 바꾸면 같은 규칙으로 다른 반분할을 얻는다 (안정성 확인용).
    """

    half_a = [r for r in rows if r["digest"][split_byte] % 2 == 0]
    half_b = [r for r in rows if r["digest"][split_byte] % 2 == 1]
    bounds_a = bucket_bounds(half_a)
    table_a = calibrate(half_a, bounds_a, conservative, fraction)
    order_a = candidates(table_a, think_types)
    known = [r for r in half_b if r["type"] in bounds_a
             and group_of(r, bounds_a) in table_a]

    if not quiet:
        print(f"보정 A {len(half_a)}문항 -> 평가 B {len(half_b)}문항 "
              f"(그룹 상수가 있는 {len(known)}문항 평가)")
        if conservative:
            print(f"보수적 배수 적용 모델: {', '.join(conservative)}")
        print(f"{'등급':<10}{'추정사용률':>12}{'실사용률':>10}{'차이(%p)':>11}{'판정':>10}")
        print("-" * 53)

    details = {}
    gaps = {}
    with localcontext() as context:
        context.prec = 80
        for tier in ("fast", "balanced", "premium"):
            result = simulate(known, bounds_a, table_a, order_a, tier, policy)
            gap = (result["usage"] - result["est_usage"]) * 100
            # 통과 기준: 실제가 추정을 넘어선 폭이 여유 15%p의 절반(7.5%p) 이하
            verdict = "통과" if gap <= Decimal("7.5") else "재검사필요"
            gaps[tier] = (gap, result["usage"])
            if not quiet:
                print(f"{tier:<10}{result['est_usage']:>12.1%}{result['usage']:>10.1%}"
                      f"{gap:>+11.1f}{verdict:>10}")

            # 그룹별 추정 대비 실제 비용 오차
            errors = []
            for key, members in result["members"].items():
                model_id = result["counts"][key]
                if model_id == LIGHT:
                    continue
                entry = table_a[key]
                estimated = entry["light_cost"] * entry["mult"][model_id] * len(members)
                actual = sum((m[model_id][1] for m in members), Decimal(0))
                errors.append((actual - estimated, key, model_id, len(members)))
            details[tier] = sorted(errors, reverse=True)[:3]
    return gaps if quiet else details


def report_group_errors(details, policy, limit_by_tier):
    print("\n=== 추정 대비 실제 비용이 가장 많이 빗나간 그룹 (평가 절반 B) ===")
    print(f"{'등급':<10}{'그룹':<22}{'모델':>12}{'n':>5}{'초과분':>10}{'한도대비':>10}")
    print("-" * 69)
    for tier, rows_ in details.items():
        for excess, key, model_id, count in rows_:
            share = excess / limit_by_tier[tier] * 100
            print(f"{tier:<10}{key[0] + ' L' + str(key[1]):<22}{model_id:>12}"
                  f"{count:>5}{excess:>+10.3f}{share:>+9.1f}%p")


def candidates(table, think_types=None):
    """(그룹, 목표모델) 후보를 효율 내림차순 고정 리스트로.

    think_types 가 주어지면 그 유형에서만 think 승격을 허용한다.
    """

    items = []
    for key, entry in table.items():
        for model_id in TARGETS:
            if (
                model_id == THINK
                and think_types is not None
                and key[0] not in think_types
            ):
                continue
            delta_mult = entry["mult"][model_id] - Decimal(1)
            gain = entry["gain"][model_id]
            if delta_mult <= 0 or gain <= 0:
                continue
            # 문항당 이득 / 문항당 추정 비용증가 -> 그룹 크기와 무관한 상수
            efficiency = gain / (entry["light_cost"] * delta_mult)
            items.append((efficiency, key, model_id))
    # 효율 내림차순, 동률은 그룹명으로 결정적 정렬
    items.sort(key=lambda item: (-item[0], str(item[1]), item[2]))
    return items


def simulate(rows, bounds, table, order, tier, policy, verbose=False):
    """추정 비용으로 승격을 결정하고, 실제 비용/점수로 결과를 평가한다."""

    with localcontext() as context:
        context.prec = 80
        members = {}
        for row in rows:
            members.setdefault(group_of(row, bounds), []).append(row)
        chosen = {key: LIGHT for key in members}

        # 추정 baseline: 그룹 light 평균비용 x 문항수
        est_base = sum(
            (table[key]["light_cost"] * len(items) for key, items in members.items()),
            Decimal(0),
        )
        cap = (
            est_base
            * policy.tiers[tier].budget_multiplier
            * TIER_SAFETY[tier]
        )
        est_cost = est_base
        applied = []
        for _, key, model_id in order:
            if key not in members:
                continue
            current = chosen[key]
            delta_mult = table[key]["mult"][model_id] - table[key]["mult"][current]
            if delta_mult <= 0:
                continue
            delta = table[key]["light_cost"] * delta_mult * len(members[key])
            if est_cost + delta <= cap:
                est_cost += delta
                chosen[key] = model_id
                applied.append((key, model_id))

        true_cost = sum(
            (m[chosen[key]][1] for key, items in members.items() for m in items),
            Decimal(0),
        )
        true_points = sum(
            (m[chosen[key]][0] for key, items in members.items() for m in items),
            Decimal(0),
        )
        light_cost = sum((r[LIGHT][1] for r in rows), Decimal(0))
        limit = light_cost * policy.tiers[tier].budget_multiplier
        if verbose:
            for key, model_id in applied:
                print(f"      {key[0]:<17}L{key[1]}  n={table[key]['n']:<4} -> {model_id}")
        return {
            "quality": true_points / len(rows),
            "true_cost": true_cost,
            "limit": limit,
            "usage": true_cost / limit,
            "est_usage": est_cost / (est_base * policy.tiers[tier].budget_multiplier),
            "counts": chosen,
            "members": members,
        }


def main() -> int:
    rows, policy = load("train")
    bounds = bucket_bounds(rows)
    table = calibrate(rows, bounds)
    order = candidates(table)

    print("=== 유형별 길이 구간 경계 (train 33%/67% 분위수, 문자 수) ===")
    print(f"{'유형':<20}{'n':>6}{'L0 <=':>10}{'L1 <=':>10}{'L2':>10}")
    print("-" * 58)
    for main_type in sorted(bounds):
        low, high = bounds[main_type]
        total = sum(e["n"] for k, e in table.items() if k[0] == main_type)
        print(f"{main_type:<20}{total:>6}{low:>10}{high:>10}{'초과':>10}")

    print("\n=== 승격 후보 상위 14개 (효율 = 문항당 점수이득 / 문항당 비용증가) ===")
    print(f"{'#':>3}  {'그룹':<21}{'목표':>12}{'n':>5}{'효율':>9}{'그룹총비용':>12}{'그룹총이득':>11}")
    print("-" * 76)
    for index, (efficiency, key, model_id) in enumerate(order[:14], 1):
        entry = table[key]
        delta = entry["light_cost"] * (entry["mult"][model_id] - 1) * entry["n"]
        gain = entry["gain"][model_id] * entry["n"]
        print(
            f"{index:>3}  {key[0] + ' L' + str(key[1]):<21}{model_id:>12}"
            f"{entry['n']:>5}{efficiency:>9.1f}{delta:>12.3f}{gain:>11.1f}"
        )

    print("\n=== train 시뮬레이션 (추정비용으로 결정, 실제비용으로 평가) ===")
    print(f"{'등급':<10}{'점수':>9}{'실사용률':>10}{'추정사용률':>12}{'실비용':>10}{'한도':>10}{'승격그룹':>10}")
    print("-" * 72)
    base = sum((r[LIGHT][0] for r in rows), Decimal(0)) / len(rows)
    final = Decimal(0)
    for tier in ("fast", "balanced", "premium"):
        result = simulate(rows, bounds, table, order, tier, policy)
        upgraded = sum(1 for v in result["counts"].values() if v != LIGHT)
        final += result["quality"] * policy.tiers[tier].weight
        print(
            f"{tier:<10}{result['quality']:>9.4f}{result['usage']:>10.1%}"
            f"{result['est_usage']:>12.1%}{result['true_cost']:>10.3f}"
            f"{result['limit']:>10.3f}{upgraded:>7}/{len(result['counts'])}"
        )
    print(f"{'final':<10}{final:>9.4f}   (all-light {base:.4f}, 단계2 정책 0.6528)")

    print("\n=== 등급별 승격 내역 ===")
    for tier in ("fast", "balanced", "premium"):
        print(f"  [{tier}]")
        simulate(rows, bounds, table, order, tier, policy, verbose=True)

    # 위 표의 '추정=실제'는 train으로 보정해 train에서 평가한 in-sample 결과다.
    # 새 데이터에서의 오차는 반분할 홀드아웃으로만 볼 수 있다.
    with localcontext() as context:
        context.prec = 80
        light_total = sum((r[LIGHT][1] for r in rows), Decimal(0))
        limits = {
            tier: light_total * policy.tiers[tier].budget_multiplier
            for tier in ("fast", "balanced", "premium")
        }
    print("\n=== 홀드아웃 검증: 평균 배수 ===")
    details = holdout(rows, policy)
    report_group_errors(details, policy, limits)

    print("\n=== 홀드아웃 검증: think만 p75 보수적 배수 ===")
    details_c = holdout(rows, policy, conservative=(THINK,))
    report_group_errors(details_c, policy, limits)

    print("\n=== 홀드아웃 검증: ax31 전용 (think 금지) ===")
    holdout(rows, policy, think_types=set())

    print("\n=== 홀드아웃 검증: think는 상식 객관식에만 + p75 배수 ===")
    details_d = holdout(
        rows, policy, conservative=(THINK,), think_types={"commonsense-mc"}
    )
    report_group_errors(details_d, policy, limits)

    print("\n=== 최종안 후보의 train 성능 (think=상식만, p75) ===")
    table_c = calibrate(rows, bounds, conservative=(THINK,))
    order_c = candidates(table_c, think_types={"commonsense-mc"})
    final = Decimal(0)
    print(f"{'등급':<10}{'점수':>9}{'실사용률':>10}{'실비용':>10}{'한도':>10}")
    print("-" * 49)
    for tier in ("fast", "balanced", "premium"):
        result = simulate(rows, bounds, table_c, order_c, tier, policy)
        final += result["quality"] * policy.tiers[tier].weight
        print(f"{tier:<10}{result['quality']:>9.4f}{result['usage']:>10.1%}"
              f"{result['true_cost']:>10.3f}{result['limit']:>10.3f}")
    print(f"{'final':<10}{final:>9.4f}   (단계2 정책 0.6528)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
