"""vNext5 실험: v4(3-layer OOD, 고정 정책 Layer 3)의 Layer 3만 교체.

v4(design_groups_v4.py, 수정 금지)는 OOD로 판정된 항목에 code/math marker
임계치만으로 tier별 고정 정책을 적용했다. 이 파일은 Layer 1/Layer 2(OOD 판정
자체, MIN_CENTROID_SAMPLES=20 / CENTROID_PERCENTILE=98, v4에서 확정된 값 그대로
재사용)는 전혀 건드리지 않고, "OOD로 빠진 다음에 어떤 모델을 고르는지"만
바꾼다: 가장 가까운 K개 그룹의 calibrate() 통계(비용/점수)를 거리 역수로
가중평균해서 그 항목의 "가상 그룹 프로파일"을 만들고, 그 tier의 예산 제약
안에서 나머지 항목들과 똑같은 증분효율 그리디 방식(v2.upgrade_order/
design_groups.plan()과 동일한 공식)으로 승격 여부를 결정한다.

## K(이웃 그룹 개수)와 가중치 함수 근거 (아래 main() 출력에서 재현됨)

train의 OOD 46건(v4 기준) 각각에 대해 24개 그룹 centroid까지의 정규화 거리를
전부 재보면:
  d(1위,2위) gap 중앙값 = 0.208
  d(2위,3위) gap 중앙값 = 0.047  <- 2위와 3위가 거의 붙어있다
  d(3위,4위) gap 중앙값 = 0.136  <- 3위 다음엔 다시 크게 벌어진다
즉 2위와 3위 사이에는 자연스러운 경계가 없고(간극이 제일 작다), 3위와 4위
사이에서 뚜렷한 간극이 생긴다 -- "가장 가까운 그룹들의 군집"은 크기 2가 아니라
3에서 자연스럽게 끊긴다. K=2로 끊으면 3위(2위와 사실상 동급으로 가까운
그룹)를 근거 없이 버리는 셈이다. 그래서 K=3을 쓴다.

가중치 함수(1/d vs 1/d^2)는 train의 실제 outcome(ax31 vs light 점수차·비용비)
과 비교해서 어느 쪽이 더 잘 맞는지로 정했다: 예측된 (score_ax31-score_light)
와 예측된 cost_mult(ax31/light)를 실제값과 비교한 MAE가 1/d 쪽이 K=2,K=3
양쪽 모두에서 1/d^2보다 낮았다(아래 main() 출력 참고). 그래서 1/d를 쓴다.

K_NEAREST = 3, WEIGHT_POWER = 1 로 확정.

사용법:
    PYTHONPATH=src python3 notes/analysis/design_groups_v5.py            # 검증만
    PYTHONPATH=src python3 notes/analysis/design_groups_v5.py --emit     # 상수 생성까지
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design_groups as v2  # noqa: E402  (수정하지 않는다)
import design_groups_v3 as v3  # noqa: E402  (수정하지 않는다)
import design_groups_v4 as v4  # noqa: E402  (수정하지 않는다 -- MIN_CENTROID_SAMPLES/CENTROID_PERCENTILE 재사용)

LIGHT, AX31 = v2.LIGHT, v2.AX31
K_NEAREST = 3
WEIGHT_POWER = 1


# --------------------------------------------------------------------------
# K / 가중치 함수 근거 진단 (train)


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


def _blend_from_row(row, table, centroids, means, stds, group_keys, k, power):
    v = v3.normalize(row["knn_vector"], means, stds)
    dists = sorted(((v3._distance(v, centroids[g]), g) for g in group_keys), key=lambda x: x[0])
    nearest = dists[:k]
    weights = [1.0 / (max(d, 1e-9) ** power) for d, _ in nearest]
    total = sum(weights)
    weights = [w / total for w in weights]
    weight_hat = sum(w * table[g]["weight"] for w, (_, g) in zip(weights, nearest))
    mult_hat = sum(w * table[g]["mult"][AX31] for w, (_, g) in zip(weights, nearest))
    score_light = sum(w * float(table[g]["score"][LIGHT]) for w, (_, g) in zip(weights, nearest))
    score_ax31 = sum(w * float(table[g]["score"][AX31]) for w, (_, g) in zip(weights, nearest))
    return weight_hat, mult_hat, score_light, score_ax31


def report_k_and_weight_choice(rows, bounds, table, centroids, means, stds, percentile_table, fence):
    ood_rows = [
        r for r in rows
        if _is_ood_row(r, bounds, centroids, means, stds, percentile_table, fence)
    ]
    group_keys = sorted(centroids)

    print(f"\n=== K/가중치 근거 1: OOD train {len(ood_rows)}건의 centroid 거리 gap ===")
    gaps = {"d2-d1": [], "d3-d2": [], "d4-d3": []}
    for row in ood_rows:
        v = v3.normalize(row["knn_vector"], means, stds)
        d = sorted(v3._distance(v, centroids[g]) for g in group_keys)
        gaps["d2-d1"].append(d[1] - d[0])
        gaps["d3-d2"].append(d[2] - d[1])
        gaps["d4-d3"].append(d[3] - d[2])
    for label, vals in gaps.items():
        print(f"  {label:<8} 중앙값={statistics.median(vals):.4f}  평균={statistics.mean(vals):.4f}")

    print(f"\n=== K/가중치 근거 2: 예측 vs 실제 outcome MAE (K x power 스윕) ===")
    print(f"{'K':>3}{'power':>7}{'gain MAE':>12}{'cost_mult MAE':>16}")
    for k in (2, 3):
        for power in (1, 2):
            gain_errs, cost_errs = [], []
            for row in ood_rows:
                weight_hat, mult_hat, score_light, score_ax31 = _blend_from_row(
                    row, table, centroids, means, stds, group_keys, k, power
                )
                predicted_gain = score_ax31 - score_light
                true_gain = float(row[AX31][0]) - float(row[LIGHT][0])
                gain_errs.append(abs(predicted_gain - true_gain))
                predicted_cost_mult = mult_hat / v2.MULT_SCALE
                true_cost_mult = float(row[AX31][1]) / float(row[LIGHT][1])
                cost_errs.append(abs(predicted_cost_mult - true_cost_mult))
            print(
                f"{k:>3}{power:>7}{statistics.mean(gain_errs):>12.4f}"
                f"{statistics.mean(cost_errs):>16.4f}"
                f"{'  <- 채택' if (k, power) == (K_NEAREST, WEIGHT_POWER) else ''}"
            )


# --------------------------------------------------------------------------
# 상수 생성 (v4와 동일한 Layer1/Layer2 + 신규 GROUP_SCORE)


def emit_v5(bounds, table, order, digests, means, stds, centroids, percentile_table, fence, skipped, path):
    lines = [
        '"""vNext5 routing tables: v4 Layer 1/2 그대로 + Layer 3용 GROUP_SCORE 추가.',
        "",
        "DO NOT EDIT BY HAND. Regenerate with:",
        "    PYTHONPATH=src python3 notes/analysis/design_groups_v5.py --emit",
        "",
        f"K_NEAREST = {K_NEAREST}, WEIGHT_POWER = {WEIGHT_POWER} (근거는",
        "design_groups_v5.py 모듈 docstring/report_k_and_weight_choice 참고)",
        "",
        "LENGTH_BOUNDS/GROUP_WEIGHT/GROUP_COST_MULTIPLIER/UPGRADE_ORDER/",
        "FEATURE_MEAN/STD/GROUP_CENTROID/GROUP_DIST_PERCENTILE/FAMILY_LENGTH_FENCE",
        "는 v4(MIN_CENTROID_SAMPLES=20, CENTROID_PERCENTILE=98)와 100% 동일하다.",
        "이 파일에만 있는 새 상수는 GROUP_SCORE 뿐이다 (그룹별 모델 평균 점수,",
        "Layer 3의 최근접-K 가중평균 blend에 쓰인다).",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        f"SOURCE_INPUTS_SHA256 = {digests['inputs_sha256']!r}",
        f"SOURCE_OUTCOMES_SHA256 = {digests['outcomes_sha256']!r}",
        f"CLASSIFIER_FINGERPRINT = {v2.classifier_fingerprint()!r}",
        f"CENTROID_PERCENTILE = {v4.CENTROID_PERCENTILE}",
        f"MIN_CENTROID_SAMPLES = {v4.MIN_CENTROID_SAMPLES}",
        f"K_NEAREST = {K_NEAREST}",
        f"WEIGHT_POWER = {WEIGHT_POWER}",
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
    lines += ["}", "", "GROUP_SCORE = {"]
    for key in sorted(table):
        entry = ", ".join(
            f"{model!r}: {float(table[key]['score'][model])!r}" for model in v2.ALLOWED_MODELS
        )
        lines.append(f"    ({key[0]!r}, {key[1]}): {{{entry}}},")
    lines += ["}", "", "UPGRADE_ORDER = ("]
    for key, previous, target in order:
        lines.append(f"    (({key[0]!r}, {key[1]}), {previous!r}, {target!r}),")
    lines += [")", ""]

    lines += [
        "# --- vNext3/4 전용: OOD(분포 밖) 탐지용 보조 상수 (v4와 동일) -----------",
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


# --------------------------------------------------------------------------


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
        f"MIN_CENTROID_SAMPLES={v4.MIN_CENTROID_SAMPLES}, 건너뛴 그룹 {len(skipped)}개 ==="
    )

    report_k_and_weight_choice(rows, bounds, table, centroids, means, stds, percentile_table, fence)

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
        target_path = v2.ROOT / "src" / "ossp_router" / "routing_tables_v5.py"
        emit_v5(
            bounds, table, order, digests, means, stds, centroids,
            percentile_table, fence, skipped, target_path,
        )
        print(f"\n상수 생성: {target_path.relative_to(v2.ROOT)}")
    return 0 if (passed and not mismatches) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
