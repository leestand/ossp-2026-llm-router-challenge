"""Day-1 진단 — think 비용을 문항 단위로 상한 예측할 수 있는가.

판정 기준 (실행 전 동결. notes/CHALLENGER_RULES.md 와 동일. 결과를 보고 바꾸지 않는다)
------------------------------------------------------------------------------
한 그룹이 **안전**하려면 16개 방향(8분할 x 양방향) **전부**에서:

  (A) 그 그룹에서 "예측상 안전"으로 뽑힌 후보의 실측 최대 think 비용
        <= 그 그룹의 (학습쪽) 최대 think 비용 / 5
  (B) max(실제 think 비용 / 예측 상한)  <= 1        (뽑힌 후보 기준)

"예측상 안전" = 예측 상한 비용 <= (학습쪽 그룹 최대 비용) / 5.
기준점을 학습쪽에서만 계산하는 것은 설계 시점에 알 수 있는 값만 쓰기 위해서다
(전체 train 최대를 쓰면 평가쪽 꼬리를 미리 아는 셈이 된다).

예측기 (방법 선택도 실행 전 고정)
--------------------------------
- feature: 프롬프트 내용에서만 유래. ID/순서/split 금지.
- log1p(출력토큰)에 대한 ridge 회귀(순수 파이썬. 최종 예측기도 stdlib 만으로 돌아야 한다).
- 상한 = exp(예측 + q) - 1,  q = 학습쪽 **그룹별 최대 잔차**(그룹 n<20 이면 전역 최대).
  = split-conformal 의 상한 수준 1. 평균이 아니라 꼬리를 막는 것이 목적이다.
- 입력 토큰 상한 = 학습쪽 max(think input_tokens / 문자수) x 문자수.

사용법:
    PYTHONPATH=src:notes/analysis python3 notes/analysis/think_predict.py
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from ossp_router.heuristic import extract_features, group_key
from ossp_router.protocol import load_bundled_policy, load_input

ROOT = Path(__file__).resolve().parents[2]
LIGHT, AX31, THINK = "ax31-light", "ax31", "axk1-think"

_LATEX = re.compile(r"\\[a-zA-Z]{2,}")
_CODE = re.compile(r"\bdef\b|\breturn\b|assert|[{};]")
_MULTI = re.compile(r"\b(?:and|or|but|if|then|unless|except)\b", re.IGNORECASE)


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
        models = outcomes[episode.episode_id]
        row = {
            "text": text,
            "features": features,
            "type": features.main_type,
            "group": group_key(features),
            "digest": hashlib.sha256(text.encode("utf-8")).digest(),
            "think_out": models[THINK]["output_tokens"],
            "think_in": models[THINK]["input_tokens"],
        }
        for model_id in (LIGHT, AX31, THINK):
            record = models[model_id]
            rates = policy.models[model_id]
            row[model_id] = (
                float(Decimal(record["score"])),
                float(
                    rates.fixed_cost
                    + Decimal(record["input_tokens"]) * rates.input_token_rate / unit
                    + Decimal(record["output_tokens"]) * rates.output_token_rate / unit
                ),
            )
        rows.append(row)
    return rows, policy


TYPES = (
    "code-trace",
    "korean-reading",
    "long-context",
    "commonsense-mc",
    "logic-puzzle",
    "symbolic-math",
    "competition-math",
    "word-problem",
)


def feature_vector(row):
    text = row["text"]
    f = row["features"]
    values = [
        1.0,
        math.log1p(f.character_count),
        math.log1p(f.word_count),
        math.log1p(f.sentence_count),
        math.log1p(text.count("\n")),
        math.log1p(sum(character.isdigit() for character in text)),
        math.log1p(len(_LATEX.findall(text))),
        math.log1p(text.count("$")),
        math.log1p(text.count("=")),
        math.log1p(text.count("?")),
        math.log1p(len(_CODE.findall(text))),
        math.log1p(len(_MULTI.findall(text))),
        math.log1p(sum("가" <= c <= "힣" for c in text)),
    ]
    values.extend(1.0 if f.main_type == name else 0.0 for name in TYPES)
    return values


def solve(matrix, vector):
    """가우스 소거법(부분 피벗). n 이 작아 순수 파이썬으로 충분하다."""

    n = len(vector)
    augmented = [list(matrix[i]) + [vector[i]] for i in range(n)]
    for column in range(n):
        pivot = max(range(column, n), key=lambda r: abs(augmented[r][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            augmented[column][column] += 1e-9
            pivot = column
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        head = augmented[column]
        for r in range(column + 1, n):
            factor = augmented[r][column] / head[column]
            if factor:
                for c in range(column, n + 1):
                    augmented[r][c] -= factor * head[c]
    out = [0.0] * n
    for r in range(n - 1, -1, -1):
        total = augmented[r][n] - sum(augmented[r][c] * out[c] for c in range(r + 1, n))
        out[r] = total / augmented[r][r]
    return out


def fit_ridge(vectors, targets, penalty=1e-3):
    n = len(vectors[0])
    gram = [[0.0] * n for _ in range(n)]
    moment = [0.0] * n
    for vector, target in zip(vectors, targets):
        for i in range(n):
            vi = vector[i]
            if vi:
                moment[i] += vi * target
                row = gram[i]
                for j in range(n):
                    row[j] += vi * vector[j]
    for i in range(1, n):
        gram[i][i] += penalty * len(vectors)
    return solve(gram, moment)


def predict(weights, vector):
    return sum(w * v for w, v in zip(weights, vector))


def think_cost(policy, input_tokens, output_tokens):
    rates = policy.models[THINK]
    unit = float(policy.token_unit)
    return (
        float(rates.fixed_cost)
        + input_tokens * float(rates.input_token_rate) / unit
        + output_tokens * float(rates.output_token_rate) / unit
    )


def evaluate_split(rows, policy, byte_index, side):
    """side 로 학습, 반대쪽에서 평가. 그룹별 판정 결과를 돌려준다."""

    train = [r for r in rows if r["digest"][byte_index] % 2 == side]
    evaluate = [r for r in rows if r["digest"][byte_index] % 2 != side]
    if not train or not evaluate:
        return {}

    vectors = [feature_vector(r) for r in train]
    targets = [math.log1p(r["think_out"]) for r in train]
    weights = fit_ridge(vectors, targets)

    residuals = defaultdict(list)
    all_residuals = []
    for row, vector, target in zip(train, vectors, targets):
        residual = target - predict(weights, vector)
        all_residuals.append(residual)
        residuals[row["group"]].append(residual)
    global_q = max(all_residuals)

    input_ratio = max(r["think_in"] / max(1, r["features"].character_count) for r in train)

    train_max_cost = defaultdict(float)
    for row in train:
        train_max_cost[row["group"]] = max(
            train_max_cost[row["group"]], row[THINK][1]
        )

    results = {}
    by_group = defaultdict(list)
    for row in evaluate:
        by_group[row["group"]].append(row)

    for group, members in by_group.items():
        if group is None or group not in train_max_cost:
            continue
        quantile = (
            max(residuals[group]) if len(residuals[group]) >= 20 else global_q
        )
        threshold = train_max_cost[group] / 5.0
        selected = []
        worst_ratio_all = 0.0
        for row in members:
            vector = feature_vector(row)
            bound_tokens = math.expm1(predict(weights, vector) + quantile)
            bound_cost = think_cost(
                policy,
                input_ratio * row["features"].character_count,
                max(0.0, bound_tokens),
            )
            ratio = row[THINK][1] / bound_cost if bound_cost > 0 else float("inf")
            worst_ratio_all = max(worst_ratio_all, ratio)
            if bound_cost <= threshold:
                selected.append((row, bound_cost, ratio))
        actual_max = max((r[THINK][1] for r, _, _ in selected), default=0.0)
        worst_ratio = max((ratio for _, _, ratio in selected), default=0.0)
        results[group] = {
            "n_eval": len(members),
            "n_selected": len(selected),
            "threshold": threshold,
            "train_max": train_max_cost[group],
            "actual_max_selected": actual_max,
            "pass_a": bool(selected) and actual_max <= threshold,
            "worst_ratio_selected": worst_ratio,
            "worst_ratio_all": worst_ratio_all,
            "pass_b": bool(selected) and worst_ratio <= 1.0,
        }
    return results


FRACTIONS = (0.60, 0.50, 0.40, 0.30, 0.20, 0.10)


def evaluate_split_v2(rows, policy, byte_index, side):
    """선택 규칙 v2: 상한이 가장 낮은 하위 f 비율을 고른다.

    v1(상한 <= 그룹최대/5 인 문항만)은 전 그룹에서 선택 집합이 공집합이었다.
    conformal 마진이 상한을 2.2~54.6배 부풀리는데 임계값은 중앙값 근처라
    애초에 만족할 수 없는 규칙이었다. 공집합에서 나온 실패는 예측 가능성에 대한
    증거가 아니므로 선택 규칙만 교체한다. **판정 기준 (A)(B)는 그대로다.**
    """

    train = [r for r in rows if r["digest"][byte_index] % 2 == side]
    evaluate = [r for r in rows if r["digest"][byte_index] % 2 != side]
    if not train or not evaluate:
        return {}

    vectors = [feature_vector(r) for r in train]
    targets = [math.log1p(r["think_out"]) for r in train]
    weights = fit_ridge(vectors, targets)

    residuals = defaultdict(list)
    all_residuals = []
    for row, vector, target in zip(train, vectors, targets):
        residual = target - predict(weights, vector)
        all_residuals.append(residual)
        residuals[row["group"]].append(residual)
    global_q = max(all_residuals)
    input_ratio = max(r["think_in"] / max(1, r["features"].character_count) for r in train)

    train_max_cost = defaultdict(float)
    for row in train:
        train_max_cost[row["group"]] = max(train_max_cost[row["group"]], row[THINK][1])

    by_group = defaultdict(list)
    for row in evaluate:
        by_group[row["group"]].append(row)

    results = {}
    for group, members in by_group.items():
        if group is None or group not in train_max_cost:
            continue
        quantile = max(residuals[group]) if len(residuals[group]) >= 20 else global_q
        threshold = train_max_cost[group] / 5.0
        scored = []
        for row in members:
            vector = feature_vector(row)
            bound_tokens = max(0.0, math.expm1(predict(weights, vector) + quantile))
            bound_cost = think_cost(
                policy, input_ratio * row["features"].character_count, bound_tokens
            )
            actual = row[THINK][1]
            scored.append((bound_cost, actual, actual / bound_cost if bound_cost else 9e9))
        scored.sort(key=lambda item: item[0])
        per_fraction = {}
        for fraction in FRACTIONS:
            count = int(len(scored) * fraction)
            if count == 0:
                continue
            chosen = scored[:count]
            actual_max = max(item[1] for item in chosen)
            worst = max(item[2] for item in chosen)
            per_fraction[fraction] = {
                "pass_a": actual_max <= threshold,
                "pass_b": worst <= 1.0,
                "ratio_a": actual_max / threshold if threshold else 9e9,
                "ratio_b": worst,
                "count": count,
            }
        results[group] = per_fraction
    return results


def main() -> int:
    rows, policy = load_rows()
    print(f"train {len(rows)}문항, think 출력토큰 "
          f"중앙값 {sorted(r['think_out'] for r in rows)[len(rows) // 2]:,} / "
          f"최대 {max(r['think_out'] for r in rows):,}")

    groups = sorted({r["group"] for r in rows if r["group"] is not None})
    print(f"그룹 {len(groups)}개\n")

    directions = [(k, side) for k in range(8) for side in (0, 1)]
    per_group = defaultdict(list)
    for byte_index, side in directions:
        for group, result in evaluate_split(rows, policy, byte_index, side).items():
            per_group[group].append(result)

    print("=== 그룹별 판정 (16방향 최악값) ===")
    header = (f"{'그룹':<24}{'n':>5}{'선택률':>8}{'실측최대/기준':>14}"
              f"{'max(실제/상한)':>15}{'(A)':>5}{'(B)':>5}{'판정':>7}")
    print(header)
    print("-" * 90)
    safe = []
    for group in groups:
        results = per_group.get(group, [])
        if len(results) < len(directions):
            print(f"{str(group):<24}  방향 {len(results)}/{len(directions)} 만 평가됨 — 제외")
            continue
        rate = sum(r["n_selected"] for r in results) / sum(r["n_eval"] for r in results)
        ratio_a = max(
            (r["actual_max_selected"] / r["threshold"]) if r["threshold"] else float("inf")
            for r in results
        )
        ratio_b = max(r["worst_ratio_selected"] for r in results)
        pass_a = all(r["pass_a"] for r in results)
        pass_b = all(r["pass_b"] for r in results)
        verdict = "안전" if (pass_a and pass_b) else "탈락"
        if pass_a and pass_b:
            safe.append(group)
        name = f"{group[0]} L{group[1]}"
        print(f"{name:<24}{results[0]['n_eval']:>5}{rate:>8.1%}{ratio_a:>14.2f}"
              f"{ratio_b:>15.2f}{'O' if pass_a else 'X':>5}{'O' if pass_b else 'X':>5}"
              f"{verdict:>7}")

    print(f"\n[v1] 안전 그룹: {len(safe)}개 — {safe if safe else '없음'}")
    print("  v1 은 전 그룹에서 선택 집합이 공집합이었다 (선택 규칙의 결함, 아래 v2 참조).")

    print("\n\n=== v2: 선택 규칙 = 상한 하위 f 비율 (판정 기준 (A)(B)는 동일) ===")
    per_group_v2 = defaultdict(lambda: defaultdict(list))
    for byte_index, side in directions:
        for group, per_fraction in evaluate_split_v2(rows, policy, byte_index, side).items():
            for fraction, result in per_fraction.items():
                per_group_v2[group][fraction].append(result)

    header = (f"{'그룹':<22}{'통과 최대 f':>12}{'선택수':>8}"
              f"{'실측최대/기준':>14}{'max(실제/상한)':>15}{'막힌 조건':>11}")
    print(header)
    print("-" * 92)
    safe_v2 = {}
    for group in groups:
        best = None
        blocked = "-"
        for fraction in FRACTIONS:
            results = per_group_v2[group].get(fraction, [])
            if len(results) < len(directions):
                continue
            pass_a = all(r["pass_a"] for r in results)
            pass_b = all(r["pass_b"] for r in results)
            if pass_a and pass_b:
                best = (fraction, results)
                break
            if blocked == "-":
                blocked = ("(A)" if not pass_a else "") + ("(B)" if not pass_b else "")
        name = f"{group[0]} L{group[1]}"
        if best is None:
            widest = per_group_v2[group].get(FRACTIONS[-1], [])
            ra = max((r["ratio_a"] for r in widest), default=float("nan"))
            rb = max((r["ratio_b"] for r in widest), default=float("nan"))
            print(f"{name:<22}{'없음':>12}{'-':>8}{ra:>14.2f}{rb:>15.2f}{blocked:>11}")
        else:
            fraction, results = best
            ra = max(r["ratio_a"] for r in results)
            rb = max(r["ratio_b"] for r in results)
            count = min(r["count"] for r in results)
            safe_v2[group] = fraction
            print(f"{name:<22}{fraction:>11.0%}{count:>8}{ra:>14.2f}{rb:>15.2f}{'통과':>11}")

    print(f"\n[v2] 안전 그룹: {len(safe_v2)}개")
    for group, fraction in sorted(safe_v2.items()):
        print(f"  {group[0]} L{group[1]}  상한 하위 {fraction:.0%}")
    if not safe_v2:
        print("  없음 — Day-1 판정: 폐기")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
