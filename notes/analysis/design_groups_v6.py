"""vNext6 실험: v5(개별 항목 점수 예측)의 실패 이후, 예측을 아예 없앤다.

v5는 OOD 항목마다 K=3 그룹을 가중평균해서 "이 항목의 예상 점수/비용"을 새로
예측했다 -- MAE(0.30)가 실제 신호(0.05~0.2)보다 커서 dev에서도 train에서도
v4보다 나빠졌다(원인 분석은 report_v5 관련 기록 참고).

v6는 예측을 하지 않는다. 대신 최초 diff(design_groups.diff)에 있던 가장
단순한 아이디어로 돌아간다 -- OOD 항목을 가장 가까운 그룹 "1개"에 통째로
편입시켜서, 그 그룹에 이미 검증되어 있는 UPGRADE_ORDER를 그대로 따르게
한다. 새 통계도, 새 가중치도 없다. Layer 1/Layer 2(OOD 판정: v4와 동일한
MIN_CENTROID_SAMPLES=20, CENTROID_PERCENTILE=98)도 전혀 바꾸지 않는다 --
바뀌는 건 "OOD로 판정된 다음 어느 그룹의 UPGRADE_ORDER를 적용받는지"뿐이다.

이 결과로 heuristic_v6.py의 plan_models()는 v2.heuristic.plan_models() /
heuristic_v4.py의 Layer 1 루프와 구조가 완전히 같아진다 -- 유일한 차이는
"그룹이 없는(None) 항목은 배제"가 아니라 "그�룹이 없으면 가장 가까운 그룹으로
대체"라는 점뿐이다. 즉 별도의 Layer 3 서브배치/예산 계산이 통째로 필요 없어
진다 -- 모든 항목이 (실제 그룹이든 재배정된 그룹이든) 하나의 배치, 하나의
UPGRADE_ORDER, 하나의 예산 루프를 공유한다.

이 파일은 v4와 완전히 같은 상수(LENGTH_BOUNDS/GROUP_WEIGHT/
GROUP_COST_MULTIPLIER/UPGRADE_ORDER/FEATURE_MEAN/STD/GROUP_CENTROID/
GROUP_DIST_PERCENTILE/FAMILY_LENGTH_FENCE)를 그대로 재생성한다. v5의
GROUP_SCORE 같은 신규 예측용 상수는 없다 -- 예측을 안 하기 때문이다.

사용법:
    PYTHONPATH=src python3 notes/analysis/design_groups_v6.py            # 검증만
    PYTHONPATH=src python3 notes/analysis/design_groups_v6.py --emit     # 상수 생성까지
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design_groups as v2  # noqa: E402  (수정하지 않는다)
import design_groups_v3 as v3  # noqa: E402  (수정하지 않는다)
import design_groups_v4 as v4  # noqa: E402  (수정하지 않는다 -- MIN_CENTROID_SAMPLES/CENTROID_PERCENTILE 재사용)


def _is_ood_row(row, bounds, centroids, means, stds, percentile_table, fence):
    key = v2.group_of(row, bounds)
    if key is None:
        return True
    if row["chars"] > fence.get(row["type"], float("inf")):
        return True
    if key in percentile_table:
        dist = v3._distance(v3.normalize(row["knn_vector"], means, stds), centroids[key])
        if dist > percentile_table[key]:
            return True
    return False


def _nearest_single_group(row, centroids, means, stds, group_keys):
    v = v3.normalize(row["knn_vector"], means, stds)
    best_key, best_dist = None, None
    for g in group_keys:
        d = v3._distance(v, centroids[g])
        if best_dist is None or d < best_dist:
            best_key, best_dist = g, d
    return best_key, best_dist


def report_reassignment(rows, bounds, centroids, means, stds, percentile_table, fence):
    """OOD로 판정된 train 항목이 재배정되는 그룹의 분포 -- 새 통계 없이
    기존 24그룹 중 어디로 흡수되는지 확인."""

    group_keys = sorted(centroids)
    ood_rows = [
        r for r in rows
        if _is_ood_row(r, bounds, centroids, means, stds, percentile_table, fence)
    ]
    from collections import Counter

    dest = Counter()
    same_as_own = 0
    for row in ood_rows:
        own_key = v2.group_of(row, bounds)
        nearest_key, _d = _nearest_single_group(row, centroids, means, stds, group_keys)
        dest[nearest_key] += 1
        if own_key is not None and nearest_key == own_key:
            same_as_own += 1

    print(f"\n=== train OOD {len(ood_rows)}건이 재배정되는 그룹 (nearest 1개) ===")
    for key, n in dest.most_common():
        print(f"  {str(key):<28}{n:>4}")
    print(
        f"  (참고: {same_as_own}/{len(ood_rows)}건은 재배정 후에도 원래 자기 그룹과"
        f" 여전히 같다 -- OOD 판정이 '자기 그룹 안에서 멀다'는 뜻이지, 다른 그룹이"
        f" 더 가깝다는 뜻은 아닌 경우가 많다는 것을 보여준다.)"
    )


def emit_v6(bounds, table, order, digests, means, stds, centroids, percentile_table, fence, skipped, path):
    lines = [
        '"""vNext6 routing tables: v4와 값이 100% 동일 (예측용 신규 상수 없음).',
        "",
        "DO NOT EDIT BY HAND. Regenerate with:",
        "    PYTHONPATH=src python3 notes/analysis/design_groups_v6.py --emit",
        "",
        "v5와 달리 GROUP_SCORE가 없다 -- v6는 OOD 항목의 점수/비용을 예측하지",
        "않고, 가장 가까운 그룹 하나에 통째로 편입시켜 그 그룹의 UPGRADE_ORDER를",
        "그대로 따르게 한다 (heuristic_v6.py 참고).",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        f"SOURCE_INPUTS_SHA256 = {digests['inputs_sha256']!r}",
        f"SOURCE_OUTCOMES_SHA256 = {digests['outcomes_sha256']!r}",
        f"CLASSIFIER_FINGERPRINT = {v2.classifier_fingerprint()!r}",
        f"CENTROID_PERCENTILE = {v4.CENTROID_PERCENTILE}",
        f"MIN_CENTROID_SAMPLES = {v4.MIN_CENTROID_SAMPLES}",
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
        "# --- vNext3/4/6 전용: OOD(분포 밖) 탐지용 보조 상수 (v4와 동일) --------",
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
    lines += ["}", "", "GROUP_DIST_PERCENTILE = {"]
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
    percentile_table, skipped = v4.group_dist_percentile(
        members, centroids, v4.CENTROID_PERCENTILE, v4.MIN_CENTROID_SAMPLES
    )
    print(
        f"\n=== Layer 2 (v4 그대로): percentile=p{v4.CENTROID_PERCENTILE}, "
        f"MIN_CENTROID_SAMPLES={v4.MIN_CENTROID_SAMPLES} ==="
    )

    report_reassignment(rows, bounds, centroids, means, stds, percentile_table, fence)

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
        target_path = v2.ROOT / "src" / "ossp_router" / "routing_tables_v6.py"
        emit_v6(
            bounds, table, order, digests, means, stds, centroids,
            percentile_table, fence, skipped, target_path,
        )
        print(f"\n상수 생성: {target_path.relative_to(v2.ROOT)}")
    return 0 if (passed and not mismatches) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
