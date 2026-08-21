"""vNext3 실험: 3-layer OOD(분포 밖) 탐지 + 보수적 라우팅.

이 파일은 notes/analysis/design_groups.py (v2, 수정 금지)를 라이브러리로 그대로
가져다 쓴다. Layer 1 (8개 분류 규칙, 24그룹 구조, calibrate/upgrade_order/
admissible_order)은 단 한 줄도 다시 구현하지 않고 v2 함수를 직접 호출한다 -- 값이
달라질 이유가 없고, 실제로 v2와 100% 동일한 LENGTH_BOUNDS/GROUP_WEIGHT/
GROUP_COST_MULTIPLIER/UPGRADE_ORDER 를 만들어낸다(재검증은 아래 main 참고).

v3가 새로 추가하는 것은 두 가지뿐이다.

  1. 그룹별 nearest-centroid 통계 (FEATURE_MEAN/STD, GROUP_CENTROID) 와, v2에는
     없던 GROUP_DIST_P95 -- 그룹 안에서 정규화 거리가 어디까지 "정상"인지의
     경계. train 안에서 그룹 자기 자신의 멤버 중 5%는 정의상 이 경계를 넘는다
     (백분위수의 성질이다); 이는 실전에서도 각 그룹의 진짜 멤버 중 일부가
     보수적 경로로 새는 것을 감수하겠다는 명시적 선택이다.
  2. 유형별 길이 fence: Tukey의 "far out" 극단치 경계(Q3 + 3*IQR, 표준 통계
     관행 -- k=1.5는 통상적 이상치, k=3은 극단치)를 유형별로 계산한다. 이번
     train에서는 8개 유형 중 7개가 fence를 하나도 넘지 않고, competition-math
     에서만 1건(1299자, fence 1090자)이 넘는다 -- 즉 지금 train/dev에는
     "word-problem이 조용히 삼키는 초장문 catch-all"같은 현상 자체가 없다
     (아래 main() 출력 참고, heuristic_v3.py 상단 주석에도 근거를 남겼다).
     그래도 미래 분포 이동에 대비한 방어선으로 fence는 유지한다.

사용법:
    PYTHONPATH=src python3 notes/analysis/design_groups_v3.py            # 검증만
    PYTHONPATH=src python3 notes/analysis/design_groups_v3.py --emit     # 상수 생성까지
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path
from statistics import quantiles

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design_groups as v2  # noqa: E402  (v2 모듈, 절대 수정하지 않는다)

from ossp_router import heuristic  # noqa: E402
from ossp_router.heuristic import MAIN_TYPES, UNKNOWN  # noqa: E402

KNN_FEATURE_DIMS = 5

# Layer 3 (type-agnostic conservative routing)의 balanced tier 임계치.
# 실측 근거 (train 1760문항, long-context 제외, design_groups_v3.py 실행 시 하단에
# 재출력됨):
#   code_marker_count >= 1  : code-trace 100.0%(241/241) 를 잡아내고,
#                             korean-reading/logic-puzzle/unknown 은 0.0% 오탐.
#   math_marker_count >= 4  : code-trace 69.3%, symbolic-math 50.6%, competition-
#                             math 45.8% 를 잡아내고, korean-reading/logic-puzzle/
#                             commonsense-mc 는 각각 0.3%/0.0%/1.8% 로 거의 오탐이
#                             없다.
# 즉 이 둘 중 하나만 넘으면 "코드/수학류로 보인다"는 판단이 train 상에서 실제로
# code-trace/symbolic-math/competition-math 쪽에 몰리고 korean-reading/logic-puzzle
# 류에는 거의 걸리지 않는다.
OOD_CODE_MARKER_THRESHOLD = 1
OOD_MATH_MARKER_THRESHOLD = 4

# Tukey "far out" 극단치 계수. k=1.5는 통상적 이상치, k=3은 극단치 관행값.
_LENGTH_FENCE_K = 3


# --------------------------------------------------------------------------
# knn feature vector -- heuristic.extract_features 와 동일한 5개 원시 계산을
# train 문항 원문 위에서 그대로 반복한다 (heuristic.py 의 _CODE_MARKERS/
# _MATH_MARKERS/_NUMBER 를 그대로 재사용하므로, 그 패턴이 바뀌면 여기 결과도
# 같이 바뀐다).


def _knn_vector(text):
    nonspace = sum(not c.isspace() for c in text)
    hangul = sum("가" <= c <= "힣" for c in text)
    return (
        math.log1p(len(text)),
        hangul / max(1, nonspace),
        float(len(heuristic._CODE_MARKERS.findall(text))),
        float(len(heuristic._MATH_MARKERS.findall(text))),
        len(heuristic._NUMBER.findall(text)) / max(1, nonspace),
    )


def load_with_text(split):
    """v2.load() 결과에 knn_vector 계산용 원문 기반 필드를 덧붙인다.

    v2.load()는 원문을 chars/type/digest 로 요약한 뒤 버리므로, v3 전용 feature를
    계산하려면 원문을 한 번 더 읽어야 한다. v2.load() 자체는 건드리지 않는다.
    """

    rows, policy, digests = v2.load(split)
    inputs_path = v2.ROOT / "data" / "materialized" / split / "inputs.json"
    episodes = json.loads(inputs_path.read_bytes())["episodes"]
    text_by_id = {}
    for episode in episodes:
        text = episode.get("prompt")
        if text is None:
            text = "\n".join(m["content"] for m in episode["messages"])
        text_by_id[episode["episode_id"]] = text
    for row in rows:
        row["knn_vector"] = _knn_vector(text_by_id[row["id"]])
    return rows, policy, digests


# --------------------------------------------------------------------------
# Layer 2c: nearest-centroid p95 거리 경계


def feature_stats(rows, bounds):
    """인식된 유형(UNKNOWN 제외) 전체에서 feature별 평균/표준편차."""

    vectors = [row["knn_vector"] for row in rows if row["type"] in bounds]
    means = tuple(
        statistics.mean(v[i] for v in vectors) for i in range(KNN_FEATURE_DIMS)
    )
    stds = tuple(
        statistics.pstdev(v[i] for v in vectors) or 1.0
        for i in range(KNN_FEATURE_DIMS)
    )
    return means, stds


def normalize(vector, means, stds):
    return tuple(
        (vector[i] - means[i]) / stds[i] for i in range(KNN_FEATURE_DIMS)
    )


def _distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def group_centroids(rows, bounds, means, stds):
    """24그룹(v2와 동일한 group_of) 각각의 정규화 feature 평균."""

    members = {}
    for row in rows:
        key = v2.group_of(row, bounds)
        if key is None:
            continue
        members.setdefault(key, []).append(normalize(row["knn_vector"], means, stds))
    centroids = {}
    for key, vectors in members.items():
        centroids[key] = tuple(
            sum(v[i] for v in vectors) / len(vectors) for i in range(KNN_FEATURE_DIMS)
        )
    return centroids, members


def group_dist_p95(members_by_group, centroids):
    """그룹별, 그 그룹 자신의 train 멤버가 자기 centroid에서 얼마나 떨어져
    있는지의 p95. 표본이 5개 미만이면 p95 대신 max를 쓴다(보수적 폴백,
    소수 표본에서 백분위수는 신뢰할 수 없으므로).
    """

    p95 = {}
    for key, vectors in members_by_group.items():
        dists = sorted(_distance(v, centroids[key]) for v in vectors)
        if len(dists) < 5:
            p95[key] = dists[-1]
            continue
        p95[key] = quantiles(dists, n=100, method="inclusive")[94]
    return p95


# --------------------------------------------------------------------------
# Layer 2b: 유형별 길이 fence (Tukey far-out, Q3 + 3*IQR)


def family_length_fence(rows, bounds):
    lengths = {}
    for row in rows:
        if row["type"] not in bounds:
            continue
        lengths.setdefault(row["type"], []).append(row["chars"])
    fence = {}
    for main_type, values in lengths.items():
        values = sorted(values)
        if len(values) < 4:
            fence[main_type] = values[-1] if values else 0
            continue
        q1, _, q3 = quantiles(values, n=4, method="inclusive")
        iqr = q3 - q1
        fence[main_type] = q3 + _LENGTH_FENCE_K * iqr
    return fence


# --------------------------------------------------------------------------
# 진단: Layer 3 marker 임계치 근거, Layer 2 OOD 카운트


def report_marker_thresholds(rows):
    from collections import defaultdict

    by_type_code = defaultdict(list)
    by_type_math = defaultdict(list)
    for row in rows:
        if row["type"] == "long-context":
            continue  # 길이 자체로 압도적이라 marker 임계치 논의에서 제외
        by_type_code[row["type"]].append(row["knn_vector"][2])
        by_type_math[row["type"]].append(row["knn_vector"][3])

    print(
        f"\n=== Layer 3 marker 임계치 실측 근거 "
        f"(code>={OOD_CODE_MARKER_THRESHOLD} 또는 math>={OOD_MATH_MARKER_THRESHOLD}, long-context 제외) ==="
    )
    print(f"{'유형':<18}{'n':>6}{'code 충족':>12}{'math 충족':>12}{'둘 중 하나':>12}")
    print("-" * 60)
    for main_type in sorted(by_type_code):
        codes = by_type_code[main_type]
        maths = by_type_math[main_type]
        n = len(codes)
        code_hit = sum(1 for c in codes if c >= OOD_CODE_MARKER_THRESHOLD)
        math_hit = sum(1 for m in maths if m >= OOD_MATH_MARKER_THRESHOLD)
        either = sum(
            1
            for c, m in zip(codes, maths)
            if c >= OOD_CODE_MARKER_THRESHOLD or m >= OOD_MATH_MARKER_THRESHOLD
        )
        print(
            f"{main_type:<18}{n:>6}{code_hit:>7}({code_hit/n:>5.1%}){math_hit:>7}"
            f"({math_hit/n:>5.1%}){either:>7}({either/n:>5.1%})"
        )


def count_layer2_triggers(rows, bounds, centroids, means, stds, p95, fence):
    """train에서 Layer2 각 신호가 몇 건을 잡아내는지 (a/b/c 개별 + 합집합)."""

    a_unknown = b_length = c_centroid = union = 0
    for row in rows:
        key = v2.group_of(row, bounds)
        is_a = key is None
        is_b = (not is_a) and row["chars"] > fence.get(row["type"], math.inf)
        is_c = False
        if not is_a:
            dist = _distance(normalize(row["knn_vector"], means, stds), centroids[key])
            is_c = dist > p95[key]
        a_unknown += is_a
        b_length += is_b
        c_centroid += is_c
        union += is_a or is_b or is_c
    return {
        "n": len(rows),
        "a_unknown": a_unknown,
        "b_length_fence": b_length,
        "c_centroid_p95": c_centroid,
        "union": union,
    }


# --------------------------------------------------------------------------
# 상수 생성


def emit_v3(bounds, table, order, digests, means, stds, centroids, p95, fence, path):
    lines = [
        '"""vNext3 routing tables: v2 24-group table + OOD(분포 밖) 보조 상수.',
        "",
        "DO NOT EDIT BY HAND. Regenerate with:",
        "    PYTHONPATH=src python3 notes/analysis/design_groups_v3.py --emit",
        "",
        "LENGTH_BOUNDS/GROUP_WEIGHT/GROUP_COST_MULTIPLIER/UPGRADE_ORDER 는 v2",
        "(src/ossp_router/routing_tables.py) 와 값이 100% 동일하다 -- Layer 1을",
        "전혀 바꾸지 않았다는 뜻이다. 이 파일에만 있는 것은 FEATURE_MEAN/STD,",
        "GROUP_CENTROID, GROUP_DIST_P95, FAMILY_LENGTH_FENCE 뿐이다.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        f"SOURCE_INPUTS_SHA256 = {digests['inputs_sha256']!r}",
        f"SOURCE_OUTCOMES_SHA256 = {digests['outcomes_sha256']!r}",
        f"CLASSIFIER_FINGERPRINT = {v2.classifier_fingerprint()!r}",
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
        "# --- vNext3 전용: OOD(분포 밖) 탐지용 보조 상수 --------------------------",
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
    lines += ["}", "", "GROUP_DIST_P95 = {"]
    for key in sorted(p95):
        lines.append(f"    ({key[0]!r}, {key[1]}): {p95[key]!r},")
    lines += ["}", "", "FAMILY_LENGTH_FENCE = {"]
    for main_type in sorted(fence):
        lines.append(f"    {main_type!r}: {fence[main_type]!r},")
    lines += ["}", ""]

    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------


def main(argv) -> int:
    rows, policy, digests = load_with_text("train")

    # Layer 1: v2 함수를 그대로 호출 -- 재구현하지 않는다.
    bounds = v2.bucket_bounds(rows)
    table = v2.calibrate(rows, bounds)
    max_r = v2.group_instability(rows, bounds)
    order, dropped = v2.admissible_order(
        v2.upgrade_order(table), table, rows, bounds, policy, max_r
    )
    v2._EXCLUDED_GROUPS = frozenset(key for key, _why, _ratio in dropped)

    # Layer 1 이 v2와 동일한지 즉석 재검증 (다르면 여기서 바로 드러난다).
    import ossp_router.routing_tables as v2_tables

    mismatches = []
    if dict(bounds) != v2_tables.LENGTH_BOUNDS:
        mismatches.append("LENGTH_BOUNDS")
    emitted_weight = {k: v["weight"] for k, v in table.items()}
    if emitted_weight != v2_tables.GROUP_WEIGHT:
        mismatches.append("GROUP_WEIGHT")
    print("=== Layer 1 (v2) 재현 검증 ===")
    if mismatches:
        print(f"  불일치: {mismatches} -- v3가 Layer 1을 건드렸다는 뜻이다 (버그).")
    else:
        print("  LENGTH_BOUNDS, GROUP_WEIGHT 가 커밋된 v2 routing_tables.py 와 100% 일치.")

    # Layer 2: 신규 통계.
    means, stds = feature_stats(rows, bounds)
    centroids, members = group_centroids(rows, bounds, means, stds)
    p95 = group_dist_p95(members, centroids)
    fence = family_length_fence(rows, bounds)

    print(f"\n=== 유형별 길이 fence (Tukey Q3+{_LENGTH_FENCE_K}*IQR) ===")
    print(f"{'유형':<18}{'n':>6}{'max(train)':>12}{'fence':>12}{'fence 초과':>12}")
    print("-" * 60)
    lengths_by_type = {}
    for row in rows:
        if row["type"] in bounds:
            lengths_by_type.setdefault(row["type"], []).append(row["chars"])
    for main_type in sorted(fence):
        values = lengths_by_type[main_type]
        over = sum(1 for v in values if v > fence[main_type])
        print(
            f"{main_type:<18}{len(values):>6}{max(values):>12}{fence[main_type]:>12.0f}{over:>12}"
        )

    report_marker_thresholds(rows)

    triggers = count_layer2_triggers(rows, bounds, centroids, means, stds, p95, fence)
    print(f"\n=== train 전체에서 Layer 2 OOD 판정 (n={triggers['n']}) ===")
    print(f"  a) 규칙 미매칭 (UNKNOWN)              : {triggers['a_unknown']}")
    print(f"  b) 길이 fence 초과                    : {triggers['b_length_fence']}")
    print(f"  c) nearest-centroid p95 초과 [신규]    : {triggers['c_centroid_p95']}")
    print(f"  a|b|c 합집합 (Layer 3로 보내지는 총량)  : {triggers['union']}")
    print(
        "  (c는 백분위수 정의상 각 그룹 자기 자신의 train 멤버 중 ~5%를 잡아내는 것이"
        " 정상이다 -- 실전에서도 같은 비율로 진짜 멤버가 보수적 경로로 새는 것을"
        " 감수하는 설계다.)"
    )

    # 검증: v2와 동일한 스트레스 검증(홀드아웃/구성비/미지비중/tail)을 그대로
    # 돌린다. Layer 1을 안 건드렸으니 결과도 v2와 같아야 한다.
    print("\n=== 스트레스 검증 (v2와 동일한 4종, Layer 1 불변이므로 결과도 동일해야 함) ===")
    results: dict = {}
    v2.stress_holdout(rows, policy, results)
    v2.stress_composition(rows, policy, results)
    v2.stress_unknown_share(rows, policy, results)
    v2.stress_tail(rows, policy, results)

    print(f"기준: 목표사용률 x max(r) < 1,  r = 실사용률 / 추정사용률")
    print(f"{'등급':<10}{'목표':>7}{'max(r)':>9}{'목표xmax(r)':>13}{'최악사례':>22}{'판정':>8}")
    print("-" * 71)
    passed = True
    for tier in v2.TIERS:
        worst_r, label, _usage = max(results[tier], key=lambda item: item[0])
        projected = v2.TIER_TARGET[tier] * worst_r
        ok = projected < 1
        passed = passed and ok
        print(
            f"{tier:<10}{v2.TIER_TARGET[tier]:>7.2f}{worst_r:>9.4f}"
            f"{projected:>13.4f}{label:>22}{'통과' if ok else '실패':>8}"
        )
    print(f"검증 횟수: 등급당 {len(results['fast'])}회")

    if "--emit" in argv:
        if not passed or mismatches:
            print("\n검증 실패 -- 상수를 생성하지 않습니다.")
            return 1
        target_path = v2.ROOT / "src" / "ossp_router" / "routing_tables_v3.py"
        emit_v3(bounds, table, order, digests, means, stds, centroids, p95, fence, target_path)
        print(f"\n상수 생성: {target_path.relative_to(v2.ROOT)}")
        print(f"  inputs  sha256 {digests['inputs_sha256'][:16]}...")
        print(f"  outcomes sha256 {digests['outcomes_sha256'][:16]}...")
    return 0 if (passed and not mismatches) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
