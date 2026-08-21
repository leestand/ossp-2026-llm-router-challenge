"""vNext4 실험: v3의 dev 점수 하락 원인 두 가지를 각각 튜닝.

v3(design_groups_v3.py, 수정 금지)에서 관찰된 두 문제:
  (a) Layer 2-c의 p95 경계는 정의상 각 그룹 자기 자신의 train 멤버 중 ~5%가
      넘도록 만들어진다 -- 진짜 OOD가 거의 없는 데이터에서는 이 5%가 사실
      정상 항목인데도 Layer 3의 거친 고정 정책으로 넘어간다.
  (b) competition-math처럼 밴드당 train 표본이 8개뿐인 그룹은 centroid/p95
      추정 자체가 통계적으로 불안정하다.

이 파일은 v2/v3 함수를 그대로 재사용하고 (Layer 1은 v2에서, knn_vector/
feature_stats/group_centroids/family_length_fence/marker 임계치는 v3에서
그대로 가져온다), Layer 2-c의 "p95 경계 계산" 부분만 두 가지로 바꾼다:

  Step 1 (MIN_CENTROID_SAMPLES): 표본이 부족한 그룹은 Layer 2-c 자체를 아예
    적용하지 않는다 (2-a/2-b만 적용). 그룹별 train 표본 수를 실제로 찍어보면
    ('competition-math', 0/1/2) 세 그룹만 n=8이고 그 다음으로 작은 그룹도
    n=53으로, 8과 53 사이에 뚜렷한 자연 간극이 있다 (아래 main() 출력 참고).
    임계치는 이 간극 안에서, 통계적으로도 방어 가능한 지점에 둔다: p95를
    표본만으로 의미 있게 추정하려면 최소한 "95번째 백분위수보다 큰 표본이
    하나는 있어야" 한다 -- 즉 n * (1 - 0.95) >= 1, 그러므로 n >= 20. n=8인
    그룹은 8 * 0.05 = 0.4 < 1 이라 "p95"가 사실상 8개 중 최댓값 하나로
    결정되는 것과 다름없다(단일 표본에 좌우되는 값). n>=20인 다음 그룹
    (n=53)은 53 * 0.05 = 2.65 >= 1 로 이 조건을 만족한다.
    => MIN_CENTROID_SAMPLES = 20.

  Step 2 (CENTROID_PERCENTILE): Step 1 위에 추가로, 남은 그룹들의 Layer 2-c
    경계를 p95 -> p99로 완화한다 (자기 자신의 train 멤버 중 정상적으로 넘는
    비율을 5% -> 1%로 줄인다).

두 변경은 반드시 순서대로, 하나씩 --emit 하고 dev self-check 결과를 기록한
뒤에만 다음 단계로 넘어간다 (CENTROID_PERCENTILE 상수를 95->99로 바꾸고 다시
실행하는 방식. 이 파일 자체에는 두 값의 최종 상태만 남는다 -- 중간 기록은
실행 로그로 별도 보관).

사용법:
    PYTHONPATH=src python3 notes/analysis/design_groups_v4.py            # 검증만
    PYTHONPATH=src python3 notes/analysis/design_groups_v4.py --emit     # 상수 생성까지
"""

from __future__ import annotations

import sys
from pathlib import Path
from statistics import quantiles

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design_groups as v2  # noqa: E402  (수정하지 않는다)
import design_groups_v3 as v3  # noqa: E402  (수정하지 않는다 -- knn/feature 계산 재사용)

# --------------------------------------------------------------------------
# 두 스텝의 튜닝 상수. 실행 로그에 STEP1/STEP2 로 구분해서 남긴다.

# Step 1: 이 값 미만인 그룹은 Layer 2-c(centroid p95/p99)를 건너뛰고 2-a/2-b만
# 적용한다. 근거: n*(1-percentile) >= 1 이어야 "상위 (1-percentile) 분위"가
# 여러 표본으로 뒷받침된다. p95 기준 n>=20; train의 실제 그룹 표본 수 분포에서
# 8(competition-math 3개 그룹)과 53(그 다음으로 작은 그룹) 사이의 자연스러운
# 간극 안에 정확히 들어간다.
MIN_CENTROID_SAMPLES = 20

# Step 2: Layer 2-c 경계 백분위수. p95/96/97/98/99 스윕 결과 (dev final_score):
#   95: 0.666335  96: 0.665994  97: 0.666563  98: 0.666733  99: 0.665682
# 다섯 값 중 98이 가장 높고(v2 0.666648 대비 +0.0127%, 근소하게 상회) 5개
# 값 전부 budget_passed 유지. 다만 95->96->97->98->99 순서가 단조롭지 않고
# 지그재그라(내려갔다 올라갔다 내려감), dev 880건 규모에서 이 폭(최대-최소
# 0.15%p)은 몇 건의 항목이 OOD 경계를 넘나드는 데 따른 개별 항목 단위
# 노이즈일 가능성이 높다 -- "98이 이론적으로 최적"이라는 근거는 아니다.
# 그래도 판단 기준(가장 높은 값 채택)에 따라 98을 최종값으로 둔다.
CENTROID_PERCENTILE = 98


def group_dist_percentile(members_by_group, centroids, percentile, min_samples):
    """그룹별 p{percentile} 거리 경계. min_samples 미만인 그룹은 아예 키를
    만들지 않는다 -- heuristic_v4.is_ood() 는 GROUP_DIST_PERCENTILE에 키가
    없으면 Layer 2-c를 건너뛰도록 되어 있으므로, 여기서 빠지면 자동으로
    "Layer 2-c 미적용"이 된다."""

    idx = percentile - 1  # quantiles(n=100)[idx] == (idx+1)번째 백분위수
    result = {}
    skipped = []
    for key, vectors in members_by_group.items():
        if len(vectors) < min_samples:
            skipped.append((key, len(vectors)))
            continue
        dists = sorted(v3._distance(v, centroids[key]) for v in vectors)
        result[key] = quantiles(dists, n=100, method="inclusive")[idx]
    return result, skipped


def count_layer2_triggers_v4(rows, bounds, centroids, means, stds, percentile_table, fence):
    """v3의 count_layer2_triggers와 같은 집계지만, c)는 percentile_table에
    키가 있는 그룹에만 적용한다(=Step 1의 소표본 스킵을 그대로 반영)."""

    a_unknown = b_length = c_centroid = union = 0
    per_type_c = {}
    for row in rows:
        key = v2.group_of(row, bounds)
        is_a = key is None
        is_b = (not is_a) and row["chars"] > fence.get(row["type"], float("inf"))
        is_c = False
        if not is_a and key in percentile_table:
            dist = v3._distance(
                v3.normalize(row["knn_vector"], means, stds), centroids[key]
            )
            is_c = dist > percentile_table[key]
            per_type_c.setdefault(row["type"], [0, 0])
            per_type_c[row["type"]][1] += 1
            if is_c:
                per_type_c[row["type"]][0] += 1
        a_unknown += is_a
        b_length += is_b
        c_centroid += is_c
        union += is_a or is_b or is_c
    return {
        "n": len(rows),
        "a_unknown": a_unknown,
        "b_length_fence": b_length,
        "c_centroid": c_centroid,
        "union": union,
        "per_type_c": per_type_c,
    }


def emit_v4(bounds, table, order, digests, means, stds, centroids, percentile_table, fence, skipped, path):
    lines = [
        '"""vNext4 routing tables: v3 위에 두 가지 안정화를 더함.',
        "",
        "DO NOT EDIT BY HAND. Regenerate with:",
        "    PYTHONPATH=src python3 notes/analysis/design_groups_v4.py --emit",
        "",
        f"CENTROID_PERCENTILE = {CENTROID_PERCENTILE} (v3는 95 고정)",
        f"MIN_CENTROID_SAMPLES = {MIN_CENTROID_SAMPLES} -- 이 미만인 그룹은",
        "GROUP_DIST_PERCENTILE 에서 아예 빠진다 (Layer 2-c 미적용, 아래 목록 참고).",
        "",
        "건너뛴 그룹 (표본 부족, Layer 2-c 미적용):",
    ]
    for key, n in sorted(skipped):
        lines.append(f"    {key} (n={n})")
    lines += [
        "",
        "LENGTH_BOUNDS/GROUP_WEIGHT/GROUP_COST_MULTIPLIER/UPGRADE_ORDER 는 v2/v3와",
        "값이 100% 동일하다 -- Layer 1을 전혀 바꾸지 않았다는 뜻이다.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        f"SOURCE_INPUTS_SHA256 = {digests['inputs_sha256']!r}",
        f"SOURCE_OUTCOMES_SHA256 = {digests['outcomes_sha256']!r}",
        f"CLASSIFIER_FINGERPRINT = {v2.classifier_fingerprint()!r}",
        f"CENTROID_PERCENTILE = {CENTROID_PERCENTILE}",
        f"MIN_CENTROID_SAMPLES = {MIN_CENTROID_SAMPLES}",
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
            for model in v2.ALLOWED_MODELS
            if model != v2.LIGHT
        )
        lines.append(f"    ({key[0]!r}, {key[1]}): {{{entry}}},")
    lines += ["}", "", "UPGRADE_ORDER = ("]
    for key, previous, target in order:
        lines.append(f"    (({key[0]!r}, {key[1]}), {previous!r}, {target!r}),")
    lines += [")", ""]

    lines += [
        "# --- vNext4 전용: OOD(분포 밖) 탐지용 보조 상수 -------------------------",
        "",
        "FEATURE_MEAN = (",
    ]
    lines += [f"    {value!r}," for value in means]
    lines += [")", "", "FEATURE_STD = ("]
    lines += [f"    {value!r}," for value in stds]
    lines += [")", "", "GROUP_CENTROID = {"]
    for key in sorted(centroids):
        values = ", ".join(repr(v) for v in centroids[key])
        lines.append(f"    ({key[0]!r}, {key[1]}): ({values}),")
    lines += ["}", "", "# MIN_CENTROID_SAMPLES 미만인 그룹은 아래 없음 -> Layer 2-c 미적용."]
    lines += ["GROUP_DIST_PERCENTILE = {"]
    for key in sorted(percentile_table):
        lines.append(f"    ({key[0]!r}, {key[1]}): {percentile_table[key]!r},")
    lines += ["}", "", "FAMILY_LENGTH_FENCE = {"]
    for main_type in sorted(fence):
        lines.append(f"    {main_type!r}: {fence[main_type]!r},")
    lines += ["}", ""]

    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv) -> int:
    rows, policy, digests = v3.load_with_text("train")

    bounds = v2.bucket_bounds(rows)
    table = v2.calibrate(rows, bounds)
    max_r = v2.group_instability(rows, bounds)
    order, dropped = v2.admissible_order(
        v2.upgrade_order(table), table, rows, bounds, policy, max_r
    )
    v2._EXCLUDED_GROUPS = frozenset(key for key, _why, _ratio in dropped)

    import ossp_router.routing_tables as v2_tables

    mismatches = []
    if dict(bounds) != v2_tables.LENGTH_BOUNDS:
        mismatches.append("LENGTH_BOUNDS")
    emitted_weight = {k: v["weight"] for k, v in table.items()}
    if emitted_weight != v2_tables.GROUP_WEIGHT:
        mismatches.append("GROUP_WEIGHT")
    print("=== Layer 1 (v2) 재현 검증 ===")
    if mismatches:
        print(f"  불일치: {mismatches}")
    else:
        print("  LENGTH_BOUNDS, GROUP_WEIGHT 가 커밋된 v2 routing_tables.py 와 100% 일치.")

    means, stds = v3.feature_stats(rows, bounds)
    centroids, members = v3.group_centroids(rows, bounds, means, stds)
    fence = v3.family_length_fence(rows, bounds)

    print(f"\n=== 그룹별 train 표본 수 (Step 1 근거: MIN_CENTROID_SAMPLES={MIN_CENTROID_SAMPLES}) ===")
    for key, n in sorted(((k, len(v)) for k, v in members.items()), key=lambda x: x[1]):
        flag = " <- 스킵 (표본 부족)" if n < MIN_CENTROID_SAMPLES else ""
        print(f"  {str(key):<28}{n:>6}{flag}")

    percentile_table, skipped = group_dist_percentile(
        members, centroids, CENTROID_PERCENTILE, MIN_CENTROID_SAMPLES
    )
    print(f"\n=== Layer 2-c 설정: percentile=p{CENTROID_PERCENTILE}, 건너뛴 그룹 {len(skipped)}개 ===")
    for key, n in sorted(skipped):
        print(f"  스킵: {key} (n={n})")

    triggers = count_layer2_triggers_v4(rows, bounds, centroids, means, stds, percentile_table, fence)
    print(f"\n=== train 전체에서 Layer 2 OOD 판정 (n={triggers['n']}, p{CENTROID_PERCENTILE}, MIN={MIN_CENTROID_SAMPLES}) ===")
    print(f"  a) 규칙 미매칭 (UNKNOWN)      : {triggers['a_unknown']}")
    print(f"  b) 길이 fence 초과            : {triggers['b_length_fence']}")
    print(f"  c) nearest-centroid p{CENTROID_PERCENTILE} 초과 : {triggers['c_centroid']}")
    print(f"  a|b|c 합집합                  : {triggers['union']}")
    print("  유형별 c) 적중률 (스킵된 그룹 제외):")
    for main_type, (hit, n) in sorted(triggers["per_type_c"].items()):
        print(f"    {main_type:<18}{hit:>4}/{n:<5}({hit/n:.1%})" if n else f"    {main_type:<18} n=0")

    print("\n=== 스트레스 검증 (v2와 동일, Layer 1 불변이므로 결과도 동일해야 함) ===")
    results: dict = {}
    v2.stress_holdout(rows, policy, results)
    v2.stress_composition(rows, policy, results)
    v2.stress_unknown_share(rows, policy, results)
    v2.stress_tail(rows, policy, results)
    passed = True
    for tier in v2.TIERS:
        worst_r, label, _usage = max(results[tier], key=lambda item: item[0])
        projected = v2.TIER_TARGET[tier] * worst_r
        ok = projected < 1
        passed = passed and ok
        print(f"  {tier:<10} 목표xmax(r)={projected:.4f}  {'통과' if ok else '실패'} ({label})")
    print(f"검증 횟수: 등급당 {len(results['fast'])}회")

    if "--emit" in argv:
        if not passed or mismatches:
            print("\n검증 실패 -- 상수를 생성하지 않습니다.")
            return 1
        target_path = v2.ROOT / "src" / "ossp_router" / "routing_tables_v4.py"
        emit_v4(
            bounds, table, order, digests, means, stds, centroids,
            percentile_table, fence, skipped, target_path,
        )
        print(f"\n상수 생성: {target_path.relative_to(v2.ROOT)}")
    return 0 if (passed and not mismatches) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
