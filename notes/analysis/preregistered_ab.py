"""A/B 사전 등록 실험 — fast 승격 구성을 실험이 결정한다.

판정 규칙 (실행 전 동결. 결과를 보고 바꾸지 않는다)
--------------------------------------------------
A = 현행 정책 (routing_tables 그대로)
B = A 의 _UPGRADE_ORDER 에서 ('symbolic-math', 0) -> ax31 항목을 제거한 것.
    fast 는 다음 후보인 commonsense-mc L1 을 집게 된다. 전역 변경이므로
    balanced/premium 선택도 함께 바뀔 수 있다.

A 가 아래 두 검증을 **모두** 통과하면 A 유지. 하나라도 실패하면 B 채택.

검증 1  실제 plan_models 로 35종 스트레스 배치를 돌려 동결 기준을 재확인한다.
        r = 실사용률 / 추정사용률,  통과 조건: 목표사용률 x max(r) < 1  (세 등급 모두)

검증 2  동시 극단값. fast 가 base train 배치에서 고른 **모든** 그룹에 각자의
        train 내부 max(r) 을 **동시에** 적용한 보수적 상한 비용이
        fast 예산(1.25 x all-light)의 100% 이하여야 한다.
        symbolic-math L0 단독 적용 케이스도 별도로 기록한다.

35종 배치 = 양방향 16분할 홀드아웃 + 유형 구성비 왜곡 16 + tail bootstrap 3.
홀드아웃 배치는 절반으로 상수를 다시 보정한 뒤 나머지 절반을 평가한다
(heuristic 의 모듈 전역을 갈아끼우되, 계획 자체는 실제 plan_models 가 수행한다).

사용법:
    PYTHONPATH=src:notes/analysis python3 notes/analysis/preregistered_ab.py
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from pathlib import Path

import design_groups
from design_groups import (
    admissible_order, bucket_bounds, calibrate, group_instability, upgrade_order,
)
from train_only_groups import instability

from ossp_router import heuristic, routing_tables
from ossp_router.heuristic import extract_features, group_key, plan_models
from ossp_router.protocol import load_bundled_policy, load_input

ROOT = Path(__file__).resolve().parents[2]
LIGHT, AX31, THINK = "ax31-light", "ax31", "axk1-think"
TIERS = ("fast", "balanced", "premium")
DROPPED = (("symbolic-math", 0), LIGHT, AX31)

TIER_TARGET = {
    "fast": Decimal("0.85"),
    "balanced": Decimal("0.80"),
    "premium": Decimal("0.85"),
}


def load_rows():
    policy = load_bundled_policy()
    unit = Decimal(policy.token_unit)
    batch = load_input(ROOT / "data/materialized/train/inputs.json")
    outcomes = {
        item["episode_id"]: item["models"]
        for item in json.loads(
            (ROOT / "data/train/outcomes.json").read_text("utf-8")
        )["episodes"]
    }
    rows = []
    for episode in batch.episodes:
        text = (
            episode.prompt
            if episode.prompt is not None
            else "\n".join(m.content for m in episode.messages or ())
        )
        features = extract_features(episode)
        row = {
            "features": features,
            "type": features.main_type,
            "chars": features.character_count,
            "digest": hashlib.sha256(text.encode("utf-8")).digest(),
        }
        models = outcomes[episode.episode_id]
        for model_id in (LIGHT, AX31, THINK):
            record = models[model_id]
            rates = policy.models[model_id]
            row[model_id] = (
                Decimal(record["score"]),
                rates.fixed_cost
                + Decimal(record["input_tokens"]) * rates.input_token_rate / unit
                + Decimal(record["output_tokens"]) * rates.output_token_rate / unit,
            )
        rows.append(row)
    return rows, policy


def install(bounds, weight, multiplier, order, variant):
    """heuristic 의 상수를 갈아끼운다. 계획은 실제 plan_models 가 수행한다."""

    if variant == "B":
        order = tuple(item for item in order if item != DROPPED)
    heuristic._LENGTH_BOUNDS = bounds
    heuristic._GROUP_WEIGHT = weight
    heuristic._GROUP_COST_MULTIPLIER = multiplier
    heuristic._UPGRADE_ORDER = order


def install_shipped(variant):
    install(
        routing_tables.LENGTH_BOUNDS,
        routing_tables.GROUP_WEIGHT,
        routing_tables.GROUP_COST_MULTIPLIER,
        routing_tables.UPGRADE_ORDER,
        variant,
    )


def install_refit(fit_rows, variant):
    bounds = bucket_bounds(fit_rows)
    table = calibrate(fit_rows, bounds)
    weight = {key: entry["weight"] for key, entry in table.items()}
    multiplier = {
        key: {AX31: entry["mult"][AX31]} for key, entry in table.items()
    }
    install(bounds, weight, multiplier, upgrade_order(table), variant)
    return bounds, weight


def run_batch(rows, policy, tier):
    """실제 plan_models 를 돌리고 추정/실제 사용률을 함께 낸다."""

    features = [row["features"] for row in rows]
    models = plan_models(features, policy, tier)
    keys = [group_key(item) for item in features]
    with localcontext() as context:
        context.prec = 80
        est_cost = 0
        est_base = 0
        for key, model_id in zip(keys, models):
            if key not in heuristic._GROUP_WEIGHT:
                continue
            weight = heuristic._GROUP_WEIGHT[key]
            est_base += weight * heuristic._MULT_SCALE
            est_cost += weight * (
                heuristic._MULT_SCALE
                if model_id == LIGHT
                else heuristic._GROUP_COST_MULTIPLIER[key][model_id]
            )
        if est_base == 0:
            return None
        est_usage = Decimal(est_cost) / (
            Decimal(est_base) * policy.tiers[tier].budget_multiplier
        )
        true_cost = sum((r[m][1] for r, m in zip(rows, models)), Decimal(0))
        points = sum((r[m][0] for r, m in zip(rows, models)), Decimal(0))
        light = sum((r[LIGHT][1] for r in rows), Decimal(0))
        limit = light * policy.tiers[tier].budget_multiplier
        usage = true_cost / limit
    chosen = sorted({(k, m) for k, m in zip(keys, models) if m != LIGHT})
    return {
        "est_usage": est_usage,
        "usage": usage,
        "r": usage / est_usage if est_usage > 0 else Decimal(0),
        "quality": points / len(rows),
        "cost": true_cost,
        "limit": limit,
        "chosen": chosen,
    }


def scenarios(rows):
    """(라벨, 보정용 rows 또는 None, 평가용 rows) 35종."""

    out = []
    for index in range(8):
        half_a = [r for r in rows if r["digest"][index] % 2 == 0]
        half_b = [r for r in rows if r["digest"][index] % 2 == 1]
        out.append((f"split{index}:A->B", half_a, half_b))
        out.append((f"split{index}:B->A", half_b, half_a))
    for family in sorted({r["type"] for r in rows}):
        out.append(
            (f"x3:{family}", None, rows + [r for r in rows if r["type"] == family] * 2)
        )
        out.append(
            (
                f"drop:{family}",
                None,
                [r for i, r in enumerate(rows) if r["type"] != family or i % 10 == 0],
            )
        )
    for fraction, factor in ((10, 3), (5, 5), (2, 9)):
        top = sorted(rows, key=lambda r: r[AX31][1], reverse=True)[
            : max(1, len(rows) // fraction)
        ]
        out.append((f"tail:top{100 // fraction}%x{factor}", None, rows + top * factor))
    return out


def check_one(rows, policy, variant):
    """검증 1: 35종 배치에서 등급별 max(r)."""

    worst = {tier: (Decimal(0), "") for tier in TIERS}
    quality = {}
    for label, fit, evaluate_rows in scenarios(rows):
        if fit is None:
            install_shipped(variant)
            usable = evaluate_rows
        else:
            bounds, weight = install_refit(fit, variant)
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
            if result["r"] > worst[tier][0]:
                worst[tier] = (result["r"], label)
    install_shipped(variant)
    for tier in TIERS:
        quality[tier] = run_batch(rows, policy, tier)
    return worst, quality


def check_two(rows, policy, variant, group_max_r, tier="fast"):
    """검증 2: 해당 등급이 고른 모든 그룹에 각자의 max(r)을 동시 적용한 상한."""

    install_shipped(variant)
    result = run_batch(rows, policy, tier)
    with localcontext() as context:
        context.prec = 80
        light = sum((r[LIGHT][1] for r in rows), Decimal(0))
        limit = light * policy.tiers[tier].budget_multiplier
        total = light
        detail = []
        for key, model_id in result["chosen"]:
            members = [r for r in rows if group_key(r["features"]) == key]
            delta = sum(
                (r[model_id][1] - r[LIGHT][1] for r in members), Decimal(0)
            )
            factor = group_max_r.get(key, {}).get("max", Decimal(1))
            total += delta * factor
            detail.append((key, len(members), delta, factor, delta * factor))
        ratio = total / limit
        solo = {}
        for key, _n, delta, factor, _scaled in detail:
            solo[key] = (light + delta * factor + sum(
                d for k, _n2, d, _f, _s in detail if k != key
            )) / limit
    return {"ratio": ratio, "detail": detail, "limit": limit, "solo": solo}


def install_exclusions():
    """vNext2 의 승격 자격 박탈을 재보정에도 동일하게 적용한다.

    배제는 배치마다 다시 정하는 값이 아니라 정책의 일부다. 전체 train 에서 한 번
    정하고, 홀드아웃·구성비·tail 재보정은 모두 같은 집합을 쓴다.
    """

    rows, policy, _digests = design_groups.load("train")
    bounds = bucket_bounds(rows)
    table = calibrate(rows, bounds)
    max_r = group_instability(rows, bounds)
    _order, dropped = admissible_order(
        upgrade_order(table), table, rows, bounds, policy, max_r
    )
    design_groups._EXCLUDED_GROUPS = frozenset(key for key, _w, _r in dropped)
    return design_groups._EXCLUDED_GROUPS


def main() -> int:
    excluded = install_exclusions()
    print(f"승격 자격 박탈 {len(excluded)}그룹: "
          f"{sorted(excluded) if excluded else '없음'}\n")
    rows, policy = load_rows()
    print("=== 그룹별 train 내부 max(r) 산출 (64회 분할) ===")
    group_max_r = instability(rows)
    print(f"측정된 그룹 {len(group_max_r)}개\n")

    verdicts = {}
    for variant in ("A", "B"):
        print(f"{'=' * 62}\n=== 변형 {variant} ===")
        worst, quality = check_one(rows, policy, variant)
        print("\n[검증 1] 35종 스트레스 배치, 실제 plan_models")
        print(f"{'등급':<10}{'목표':>7}{'max(r)':>9}{'목표xmax(r)':>13}{'최악사례':>18}{'판정':>8}")
        print("-" * 67)
        ok_one = True
        for tier in TIERS:
            value, label = worst[tier]
            projected = TIER_TARGET[tier] * value
            passed = projected < 1
            ok_one = ok_one and passed
            print(f"{tier:<10}{TIER_TARGET[tier]:>7.2f}{value:>9.4f}{projected:>13.4f}"
                  f"{label:>18}{'통과' if passed else '실패':>8}")

        print("\n[base train 성능]")
        print(f"{'등급':<10}{'점수':>9}{'사용률':>10}{'승격그룹':>9}")
        print("-" * 40)
        final = Decimal(0)
        for tier in TIERS:
            result = quality[tier]
            final += result["quality"] * policy.tiers[tier].weight
            print(f"{tier:<10}{result['quality']:>9.4f}{result['usage']:>10.1%}"
                  f"{len(result['chosen']):>9}")
        print(f"{'final':<10}{final:>9.4f}")
        print("  fast 선택:", ", ".join(f"{k[0]} L{k[1]}" for k, _m in quality["fast"]["chosen"]))

        two = check_two(rows, policy, variant, group_max_r)
        ok_two = two["ratio"] <= 1
        print("\n[검증 2] fast 선택 그룹에 각자 max(r) 동시 적용")
        print(f"{'그룹':<24}{'n':>5}{'실차액':>10}{'max(r)':>9}{'보수적차액':>12}")
        print("-" * 60)
        for key, count, delta, factor, scaled in two["detail"]:
            print(f"{key[0] + ' L' + str(key[1]):<24}{count:>5}{delta:>10.4f}"
                  f"{factor:>9.3f}{scaled:>12.4f}")
        print(f"  동시 적용 상한 / fast 예산 = {two['ratio']:.1%}"
              f"  -> {'통과' if ok_two else '실패'}")
        for key, ratio in sorted(two["solo"].items()):
            print(f"     ({key[0]} L{key[1]} 단독 max 적용 시 {ratio:.1%})")

        verdicts[variant] = (ok_one, ok_two, final)

    ok_one, ok_two, _final = verdicts["A"]
    print(f"\n{'=' * 62}")
    print("=== 사전 등록 판정 ===")
    print(f"  A 검증1 {'통과' if ok_one else '실패'} / 검증2 {'통과' if ok_two else '실패'}")
    if ok_one and ok_two:
        print("  -> 규칙에 따라 A(현행) 유지. 상수 재생성 없음.")
    else:
        print("  -> 규칙에 따라 B 채택. symbolic-math L0 제거 후 전체 상수 재생성 필요.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
