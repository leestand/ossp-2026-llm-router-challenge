"""단계 3 정책(E-safe) 설계·검증·상수 생성 — 한 번 실행으로 전부 재현된다.

이 스크립트가 하는 일:
  1. 유형별 길이 3분위 경계와 그룹별 비용/점수 상수를 train에서 산출
  2. 승격 후보를 **증분 효율**로 정렬 (light->ax31->think 체인을 올바르게 처리)
  3. 스트레스 검증: 양방향 16분할 홀드아웃 / 유형 구성비 왜곡 / tail bootstrap
  4. 동결된 판정 기준 적용:  목표사용률 x max(r) < 1,  r = 실사용률/추정사용률
  5. 통과 시 src/ossp_router/routing_tables.py 를 생성 (데이터 SHA·분류기 지문 포함)

정책은 E-safe다: think 모델은 어느 등급에서도 쓰지 않는다. 근거는 3.의 결과와
heavy tail(think 출력 토큰 중앙값 1,571 / 최대 130,504)이다.

사용법:
    PYTHONPATH=src python3 notes/analysis/design_groups.py            # 검증만
    PYTHONPATH=src python3 notes/analysis/design_groups.py --emit     # 상수 생성까지
"""

from __future__ import annotations

import hashlib
import inspect
import json
import re
import sys
from decimal import Decimal, localcontext
from pathlib import Path
from statistics import quantiles

from ossp_router import heuristic
from ossp_router.heuristic import UNKNOWN, classify_main_type
from ossp_router.protocol import load_bundled_policy

ROOT = Path(__file__).resolve().parents[2]
LIGHT, AX31, THINK = "ax31-light", "ax31", "axk1-think"
MODELS = (LIGHT, AX31, THINK)
TIERS = ("fast", "balanced", "premium")

WEIGHT_SCALE = 10 ** 9
MULT_SCALE = 10 ** 6

# E-safe: think 금지. 등급별 목표 사용률.
ALLOWED_MODELS = (LIGHT, AX31)
TIER_TARGET = {
    "fast": Decimal("0.85"),
    "balanced": Decimal("0.80"),
    "premium": Decimal("0.85"),
}


# --------------------------------------------------------------------------
# 데이터


def load(split):
    policy = load_bundled_policy()
    unit = Decimal(policy.token_unit)
    inputs_path = ROOT / "data" / "materialized" / split / "inputs.json"
    outcomes_path = ROOT / "data" / split / "outcomes.json"
    inputs_raw = inputs_path.read_bytes()
    outcomes_raw = outcomes_path.read_bytes()
    episodes = json.loads(inputs_raw)["episodes"]
    outcomes = {
        item["episode_id"]: item["models"]
        for item in json.loads(outcomes_raw)["episodes"]
    }

    rows = []
    for episode in episodes:
        text = episode.get("prompt")
        if text is None:
            text = "\n".join(m["content"] for m in episode["messages"])
        models = outcomes[episode["episode_id"]]
        row = {
            "id": episode["episode_id"],
            "type": classify_main_type(text),
            "chars": len(text),
            "digest": hashlib.sha256(text.encode("utf-8")).digest(),
        }
        for model_id in MODELS:
            record = models[model_id]
            rates = policy.models[model_id]
            row[model_id] = (
                Decimal(record["score"]),
                rates.fixed_cost
                + Decimal(record["input_tokens"]) * rates.input_token_rate / unit
                + Decimal(record["output_tokens"]) * rates.output_token_rate / unit,
            )
        rows.append(row)
    digests = {
        "inputs_sha256": hashlib.sha256(inputs_raw).hexdigest(),
        "outcomes_sha256": hashlib.sha256(outcomes_raw).hexdigest(),
    }
    return rows, policy, digests


# --------------------------------------------------------------------------
# 그룹 정의와 보정


def bucket_bounds(rows):
    """유형별 길이 3분위 경계."""

    lengths = {}
    for row in rows:
        if row["type"] == UNKNOWN:
            continue  # 값을 매길 수 없는 유형은 그룹을 만들지 않는다 (light 고정)
        lengths.setdefault(row["type"], []).append(row["chars"])
    bounds = {}
    for main_type, values in lengths.items():
        if len(values) >= 3:
            cuts = quantiles(values, n=3, method="inclusive")
            bounds[main_type] = (int(cuts[0]), int(cuts[1]))
        else:
            bounds[main_type] = (0, 0)
    return bounds


def group_of(row, bounds):
    if row["type"] not in bounds:
        return None  # UNKNOWN. planner 도 group_key 가 None 이면 light 로 둔다.
    low, high = bounds[row["type"]]
    chars = row["chars"]
    return (row["type"], 0 if chars <= low else (1 if chars <= high else 2))


def calibrate(rows, bounds):
    """그룹별 상수: light 평균비용(정수 스케일), 모델별 비용배수, 모델별 평균점수."""

    members = {}
    for row in rows:
        key = group_of(row, bounds)
        if key is None:
            continue
        members.setdefault(key, []).append(row)
    table = {}
    with localcontext() as context:
        context.prec = 80
        for key, group in members.items():
            count = Decimal(len(group))
            light_cost = sum((r[LIGHT][1] for r in group), Decimal(0)) / count
            entry = {
                "n": len(group),
                "weight": int((light_cost * WEIGHT_SCALE).to_integral_value()),
                "mult": {LIGHT: MULT_SCALE},
                "score": {},
            }
            for model_id in MODELS:
                cost = sum((r[model_id][1] for r in group), Decimal(0)) / count
                entry["score"][model_id] = (
                    sum((r[model_id][0] for r in group), Decimal(0)) / count
                )
                if model_id != LIGHT:
                    entry["mult"][model_id] = int(
                        (cost / light_cost * MULT_SCALE).to_integral_value()
                    )
            table[key] = entry
    return table


# 승격 자격을 박탈당한 그룹. main 이 전체 train 에서 한 번 정하고, 이후 모든 재보정
# (홀드아웃·구성비·tail stress)이 같은 집합을 쓴다. UPGRADE_ORDER 는 출하되는 상수이므로
# 배제는 배치마다 다시 계산되는 값이 아니라 정책의 일부다.
_EXCLUDED_GROUPS = frozenset()


def upgrade_order(table, allowed=ALLOWED_MODELS):
    """승격 후보를 **증분 효율** 내림차순 고정 리스트로.

    체인(light->ax31->think)에서 두 번째 전환은 light 기준이 아니라 직전 모델 기준으로
    효율을 재야 한다. 여기서는 각 그룹의 승격 사슬을 따라가며 증분을 계산한다.
    """

    chain = [m for m in (LIGHT, AX31, THINK) if m in allowed]
    items = []
    with localcontext() as context:
        context.prec = 80
        for key, entry in table.items():
            if key in _EXCLUDED_GROUPS:
                continue
            for previous, target in zip(chain, chain[1:]):
                delta_mult = entry["mult"][target] - entry["mult"][previous]
                gain = entry["score"][target] - entry["score"][previous]
                if delta_mult <= 0 or gain <= 0:
                    continue
                # 문항당 이득 / 문항당 추정 비용증가 (그룹 크기와 무관)
                efficiency = gain / (
                    Decimal(entry["weight"]) * Decimal(delta_mult) / MULT_SCALE
                )
                items.append((efficiency, key, previous, target))
    items.sort(key=lambda item: (-item[0], str(item[1]), item[3]))
    return tuple((key, previous, target) for _e, key, previous, target in items)


# --------------------------------------------------------------------------
# 계획기 — 런타임 heuristic.plan_models 와 동일한 정수 연산


def plan(counts, table, order, budget_multiplier, target):
    """그룹별 선택 모델과 추정 사용률을 반환."""

    chosen = {key: LIGHT for key in counts}
    cost = sum(table[key]["weight"] * MULT_SCALE * n for key, n in counts.items())
    baseline = cost
    cap = int(Decimal(baseline) * budget_multiplier * target)
    for key, previous, model_id in order:
        if key not in counts or chosen[key] != previous:
            continue
        delta = (
            table[key]["weight"]
            * (table[key]["mult"][model_id] - table[key]["mult"][previous])
            * counts[key]
        )
        if cost + delta <= cap:
            cost += delta
            chosen[key] = model_id
    with localcontext() as context:
        context.prec = 80
        est_usage = Decimal(cost) / (Decimal(baseline) * budget_multiplier)
    return chosen, est_usage


def evaluate(rows, bounds, table, order, tier, policy):
    """추정으로 계획하고 실제 비용/점수로 평가."""

    counts = {}
    for row in rows:
        key = group_of(row, bounds)
        if key in table:
            counts[key] = counts.get(key, 0) + 1
    chosen, est_usage = plan(
        counts, table, order, policy.tiers[tier].budget_multiplier, TIER_TARGET[tier]
    )
    with localcontext() as context:
        context.prec = 80
        true_cost = Decimal(0)
        points = Decimal(0)
        light_cost = Decimal(0)
        for row in rows:
            key = group_of(row, bounds)
            model_id = chosen.get(key, LIGHT)
            true_cost += row[model_id][1]
            points += row[model_id][0]
            light_cost += row[LIGHT][1]
        limit = light_cost * policy.tiers[tier].budget_multiplier
        usage = true_cost / limit
        ratio = usage / est_usage if est_usage > 0 else Decimal(0)
    return {
        "chosen": chosen,
        "quality": points / len(rows),
        "true_cost": true_cost,
        "limit": limit,
        "usage": usage,
        "est_usage": est_usage,
        "r": ratio,
    }


# --------------------------------------------------------------------------
# 스트레스 검증


def _fit_and_check(fit_rows, eval_rows, policy, label, results):
    """fit_rows로 상수를 만들고 eval_rows에서 r을 잰다."""

    bounds = bucket_bounds(fit_rows)
    table = calibrate(fit_rows, bounds)
    order = upgrade_order(table)
    usable = [
        row
        for row in eval_rows
        if row["type"] in bounds and group_of(row, bounds) in table
    ]
    if not usable:
        return
    for tier in TIERS:
        outcome = evaluate(usable, bounds, table, order, tier, policy)
        results.setdefault(tier, []).append((outcome["r"], label, outcome["usage"]))


def stress_holdout(rows, policy, results):
    """양방향 16분할: digest[k]%2 로 8분할, 각각 A->B 와 B->A."""

    for index in range(8):
        half_a = [r for r in rows if r["digest"][index] % 2 == 0]
        half_b = [r for r in rows if r["digest"][index] % 2 == 1]
        _fit_and_check(half_a, half_b, policy, f"split{index}:A->B", results)
        _fit_and_check(half_b, half_a, policy, f"split{index}:B->A", results)


def stress_composition(rows, policy, results):
    """유형 구성비 왜곡: 한 유형을 3배 과대표집 / 90% 제거."""

    bounds = bucket_bounds(rows)
    table = calibrate(rows, bounds)
    order = upgrade_order(table)
    families = sorted({row["type"] for row in rows})
    for family in families:
        for label, skewed in (
            (
                f"x3:{family}",
                [r for r in rows] + [r for r in rows if r["type"] == family] * 2,
            ),
            (
                f"drop:{family}",
                [
                    r
                    for i, r in enumerate(rows)
                    if r["type"] != family or i % 10 == 0
                ],
            ),
        ):
            for tier in TIERS:
                outcome = evaluate(skewed, bounds, table, order, tier, policy)
                results.setdefault(tier, []).append(
                    (outcome["r"], label, outcome["usage"])
                )


def stress_unknown_share(rows, policy, results):
    """미지 유형 비중 stress: 배치의 일부가 어느 규칙에도 안 걸리는 경우.

    vNext 의 핵심 시나리오다. UNKNOWN 은 추정 기준선에서 빠지고 실제 예산 분모에는
    들어가므로 실사용률이 내려가야 정상이다(안전한 방향). 가정하지 않고 잰다.
    """

    bounds = bucket_bounds(rows)
    table = calibrate(rows, bounds)
    order = upgrade_order(table)
    for share, cut in ((10, 25), (30, 76), (50, 127)):
        skewed = [
            dict(row, type=UNKNOWN) if row["digest"][3] < cut else row
            for row in rows
        ]
        label = f"unknown:{share}%"
        for tier in TIERS:
            outcome = evaluate(skewed, bounds, table, order, tier, policy)
            results.setdefault(tier, []).append(
                (outcome["r"], label, outcome["usage"])
            )


def stress_tail(rows, policy, results):
    """비용 상위 문항 과대표집 (heavy tail)."""

    bounds = bucket_bounds(rows)
    table = calibrate(rows, bounds)
    order = upgrade_order(table)
    for fraction, factor in ((10, 3), (5, 5), (2, 9)):
        cutoff = sorted(rows, key=lambda r: r[AX31][1], reverse=True)
        top = cutoff[: max(1, len(rows) // fraction)]
        skewed = list(rows) + top * factor
        label = f"tail:top{100 // fraction}%x{factor}"
        for tier in TIERS:
            outcome = evaluate(skewed, bounds, table, order, tier, policy)
            results.setdefault(tier, []).append(
                (outcome["r"], label, outcome["usage"])
            )


# --------------------------------------------------------------------------
# 동시 극단값을 사전 제약으로 (vNext2)


def group_instability(rows, bounds):
    """그룹별 train 내부 max(r). train_only_groups 의 절차를 그대로 쓴다.

    프롬프트 sha256 바이트 k(0~31)로 반분할하고 양방향, 그룹당 최대 64회.
    r = (평가쪽 문항당 차액) / (보정쪽 문항당 차액). 한쪽 표본 5문항 미만이면 제외.
    집계는 max 만. 평균은 쓰지 않는다.
    """

    def mean_delta(members):
        return sum(
            (r[AX31][1] - r[LIGHT][1] for r in members), Decimal(0)
        ) / Decimal(len(members))

    samples = {}
    with localcontext() as context:
        context.prec = 80
        for index in range(32):
            half_a = [r for r in rows if r["digest"][index] % 2 == 0]
            half_b = [r for r in rows if r["digest"][index] % 2 == 1]
            for fit, check in ((half_a, half_b), (half_b, half_a)):
                by_fit, by_check = {}, {}
                for row in fit:
                    key = group_of(row, bounds)
                    if key is not None:
                        by_fit.setdefault(key, []).append(row)
                for row in check:
                    key = group_of(row, bounds)
                    if key is not None:
                        by_check.setdefault(key, []).append(row)
                for key, left in by_fit.items():
                    right = by_check.get(key, [])
                    if len(left) < 5 or len(right) < 5:
                        continue
                    estimated = mean_delta(left)
                    if estimated <= 0:
                        continue
                    samples.setdefault(key, []).append(mean_delta(right) / estimated)
    return {key: max(values) for key, values in samples.items() if values}


def simultaneous_ratio(chosen, deltas, light_total, tier, policy, max_r):
    """검증 2 의 계산식 그대로: all-light + sum(그룹 실차액 x 그 그룹의 max r)."""

    with localcontext() as context:
        context.prec = 80
        total = light_total
        for key, model_id in chosen.items():
            if model_id == LIGHT:
                continue
            total += deltas[(key, model_id)] * max_r[key]
        return total / (light_total * policy.tiers[tier].budget_multiplier)


def admissible_order(candidates, table, rows, bounds, policy, max_r):
    """동시 극단 상한이 예산 100%를 넘게 만드는 그룹의 승격 자격을 박탈한다.

    새 임계값은 없다. 동결된 검증 2(등급이 고른 **모든** 그룹에 각자의 train 내부
    max(r)을 동시에 적용한 상한 <= 예산 100%)를, 사후 판정이 아니라 순서를 만들 때의
    제약으로 옮겨 적용할 뿐이다.

    상한은 각 항이 음이 아니라 집합에 대해 단조 증가하므로, "사다리의 모든 도달 가능한
    접두사"를 검사하는 것은 각 등급의 **실현 선택 집합**을 검사하는 것과 동치다.
    검사는 세 등급 전부에 대해 한다. UPGRADE_ORDER 는 등급 공용이기 때문이다.

    max(r)을 잴 수 없는 그룹도 제외한다. 상한을 정의할 수 없다는 뜻이고,
    train_only_groups 가 이미 동결해 둔 원칙("측정 불가 그룹은 승격 후보에서 제외")이다.
    """

    counts = {}
    for row in rows:
        key = group_of(row, bounds)
        if key in table:
            counts[key] = counts.get(key, 0) + 1
    deltas = {}
    with localcontext() as context:
        context.prec = 80
        light_total = sum((r[LIGHT][1] for r in rows), Decimal(0))
        for key in counts:
            members = [r for r in rows if group_of(r, bounds) == key]
            for model_id in MODELS:
                if model_id == LIGHT:
                    continue
                deltas[(key, model_id)] = sum(
                    (r[model_id][1] - r[LIGHT][1] for r in members), Decimal(0)
                )

    order, dropped = [], []
    for item in candidates:
        key = item[0]
        if key not in max_r:
            dropped.append((key, "측정 불가", None))
            continue
        trial = tuple(order) + (item,)
        worst = None
        for tier in TIERS:
            chosen, _est = plan(
                counts, table, trial,
                policy.tiers[tier].budget_multiplier, TIER_TARGET[tier],
            )
            ratio = simultaneous_ratio(
                chosen, deltas, light_total, tier, policy, max_r
            )
            if ratio > 1 and (worst is None or ratio > worst[1]):
                worst = (tier, ratio)
        if worst is None:
            order.append(item)
        else:
            dropped.append((key, worst[0], worst[1]))
    return tuple(order), dropped


# --------------------------------------------------------------------------
# 상수 생성


def classifier_fingerprint():
    """분류 규칙이 바뀌면 값이 달라지는 지문."""

    parts = [
        inspect.getsource(heuristic.classify_main_type),
        inspect.getsource(heuristic._looks_like_word_problem),
    ]
    # 이름 끝을 열거하는 대신 컴파일된 패턴을 전부 담는다. 규칙을 하나 더 추가했을 때
    # 지문이 조용히 그대로 남는 일을 막는다.
    for name in dir(heuristic):
        if not name.startswith("_"):
            continue
        value = getattr(heuristic, name)
        if isinstance(value, re.Pattern):
            parts.append(f"{name}={value.pattern}")
    parts.append(f"_LONG_CONTEXT_CHARS={heuristic._LONG_CONTEXT_CHARS}")
    parts.append(f"_ASK_PREFIXES={heuristic._ASK_PREFIXES}")
    return hashlib.sha256("".join(parts).encode("utf-8")).hexdigest()


def emit(bounds, table, order, digests, path):
    lines = [
        '"""Routing tables generated from the public training split.',
        "",
        "DO NOT EDIT BY HAND. Regenerate with:",
        "    PYTHONPATH=src python3 notes/analysis/design_groups.py --emit",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        f"SOURCE_INPUTS_SHA256 = {digests['inputs_sha256']!r}",
        f"SOURCE_OUTCOMES_SHA256 = {digests['outcomes_sha256']!r}",
        f"CLASSIFIER_FINGERPRINT = {classifier_fingerprint()!r}",
        "",
        "WEIGHT_SCALE = 10 ** 9",
        "MULT_SCALE = 10 ** 6",
        "",
        "LENGTH_BOUNDS = {",
    ]
    for main_type in sorted(bounds):
        low, high = bounds[main_type]
        lines.append(f"    {main_type!r}: ({low}, {high}),")
    lines += ["}", "", "GROUP_WEIGHT = {"]
    for key in sorted(table):
        lines.append(f"    ({key[0]!r}, {key[1]}): {table[key]['weight']},")
    lines += ["}", "", "GROUP_COST_MULTIPLIER = {"]
    for key in sorted(table):
        entry = ", ".join(
            f"{model!r}: {table[key]['mult'][model]}"
            for model in ALLOWED_MODELS
            if model != LIGHT
        )
        lines.append(f"    ({key[0]!r}, {key[1]}): {{{entry}}},")
    lines += ["}", "", "UPGRADE_ORDER = ("]
    for key, previous, target in order:
        lines.append(f"    (({key[0]!r}, {key[1]}), {previous!r}, {target!r}),")
    lines += [")", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------


def main(argv) -> int:
    global _EXCLUDED_GROUPS

    rows, policy, digests = load("train")
    bounds = bucket_bounds(rows)
    table = calibrate(rows, bounds)

    # vNext2: 동시 극단값을 사후 판정이 아니라 순서 생성의 사전 제약으로 적용한다.
    max_r = group_instability(rows, bounds)
    order, dropped = admissible_order(
        upgrade_order(table), table, rows, bounds, policy, max_r
    )
    _EXCLUDED_GROUPS = frozenset(key for key, _why, _ratio in dropped)

    print("=== 승격 자격 박탈 (동시 극단 상한 > 예산 100%) ===")
    if not dropped:
        print("  없음")
    for key, why, ratio in dropped:
        name = f"{key[0]} L{key[1]}"
        factor = max_r.get(key)
        shown = f"max(r)={factor:.3f}" if factor is not None else "max(r) 없음"
        if ratio is None:
            print(f"  {name:<22}{shown:>18}   {why}")
        else:
            print(f"  {name:<22}{shown:>18}   {why} 등급에서 {ratio:.1%}")
    print()

    print(f"=== 그룹 정의 (train {len(rows)}문항, 유형별 33%/67% 분위수) ===")
    print(f"{'유형':<20}{'n':>6}{'L0 <=':>9}{'L1 <=':>9}")
    print("-" * 46)
    for main_type in sorted(bounds):
        low, high = bounds[main_type]
        total = sum(e["n"] for k, e in table.items() if k[0] == main_type)
        print(f"{main_type:<20}{total:>6}{low:>9}{high:>9}")

    print(f"\n=== 승격 후보 (증분 효율 내림차순, {len(order)}개) ===")
    print(f"{'#':>3}  {'그룹':<22}{'전환':>18}{'n':>5}")
    print("-" * 52)
    for index, (key, previous, target) in enumerate(order, 1):
        label = f"{previous.split('-')[-1]}->{target.split('-')[-1]}"
        print(
            f"{index:>3}  {key[0] + ' L' + str(key[1]):<22}{label:>18}"
            f"{table[key]['n']:>5}"
        )

    print("\n=== train 성능 (E-safe: think 금지) ===")
    print(f"{'등급':<10}{'점수':>9}{'사용률':>10}{'비용':>10}{'한도':>10}")
    print("-" * 49)
    final = Decimal(0)
    for tier in TIERS:
        outcome = evaluate(rows, bounds, table, order, tier, policy)
        final += outcome["quality"] * policy.tiers[tier].weight
        print(
            f"{tier:<10}{outcome['quality']:>9.4f}{outcome['usage']:>10.1%}"
            f"{outcome['true_cost']:>10.3f}{outcome['limit']:>10.3f}"
        )
    print(f"{'final':<10}{final:>9.4f}")

    print("\n=== 스트레스 검증 ===")
    results: dict = {}
    stress_holdout(rows, policy, results)
    stress_composition(rows, policy, results)
    stress_unknown_share(rows, policy, results)
    stress_tail(rows, policy, results)

    print(f"기준: 목표사용률 x max(r) < 1,  r = 실사용률 / 추정사용률")
    print(f"{'등급':<10}{'목표':>7}{'max(r)':>9}{'목표xmax(r)':>13}{'최악사례':>22}{'판정':>8}")
    print("-" * 71)
    passed = True
    for tier in TIERS:
        worst_r, label, _usage = max(results[tier], key=lambda item: item[0])
        projected = TIER_TARGET[tier] * worst_r
        ok = projected < 1
        passed = passed and ok
        print(
            f"{tier:<10}{TIER_TARGET[tier]:>7.2f}{worst_r:>9.4f}"
            f"{projected:>13.4f}{label:>22}{'통과' if ok else '실패':>8}"
        )
    print(f"검증 횟수: 등급당 {len(results['fast'])}회")

    if "--emit" in argv:
        if not passed:
            print("\n검증 실패 — 상수를 생성하지 않습니다.")
            return 1
        target_path = ROOT / "src" / "ossp_router" / "routing_tables.py"
        emit(bounds, table, order, digests, target_path)
        print(f"\n상수 생성: {target_path.relative_to(ROOT)}")
        print(f"  inputs  sha256 {digests['inputs_sha256'][:16]}...")
        print(f"  outcomes sha256 {digests['outcomes_sha256'][:16]}...")
        print(f"  분류기 지문     {classifier_fingerprint()[:16]}...")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
