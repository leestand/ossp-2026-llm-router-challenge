# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""비용가중 confusion 진단 — train only, 읽기 전용.

사전 판정 규칙 (실행 전 동결)
----------------------------
오분류를 적용한 exact train stress에서 **어느 등급이라도 예산 기준 실패**(실사용률 >= 100%)
하면 분류기 수정 후보를 연다. 실패가 없으면 현행 유지 + 잔존 위험으로 기록한다.

여기서 "오분류 적용"이란 라우터가 실제로 보는 것과 동일하다: 라우터는 항상
`classify_main_type()`의 결과로 그룹을 정하고, 채점은 실제 outcomes로 한다.
비교 기준(oracle)은 라벨 파일의 참 유형으로 그룹을 정한 가상의 라우터다.

출력
----
1. 실제 x 예측 confusion matrix — 문항 수 기준, 그리고 비용가중 기준
2. 오분류 문항의 추정 차액 vs 실제 차액
3. oracle 유형 라우터 vs 현행 분류기 라우터의 actual planner 비교 (세 등급 실사용률)
4. AIME -> word-problem, long-context 오분류 별도 stress
5. 각 오분류가 planner의 그룹 선택을 바꾸는지

사용법:
    PYTHONPATH=src:notes/analysis python3 notes/analysis/confusion_cost.py
"""

from __future__ import annotations

import json
from decimal import Decimal, localcontext
from pathlib import Path

from preregistered_ab import LIGHT, AX31, TIERS, install_shipped, load_rows, run_batch

from ossp_router import routing_tables
from ossp_router.heuristic import group_key

ROOT = Path(__file__).resolve().parents[2]

KO_TO_SLUG = {
    "코드 실행 예측": "code-trace",
    "한글 지문 독해": "korean-reading",
    "긴 문맥 위치추적": "long-context",
    "상식 객관식(A/B)": "commonsense-mc",
    "속성 논리퍼즐": "logic-puzzle",
    "관계 논리퍼즐": "logic-puzzle",
    "산술·대수 연산": "symbolic-math",
    "경시 수학(AIME)": "competition-math",
    "응용 수학 문장제": "word-problem",
}


def band(main_type, chars):
    bounds = routing_tables.LENGTH_BOUNDS.get(main_type)
    if bounds is None:
        return None
    low, high = bounds
    return (main_type, 0 if chars <= low else (1 if chars <= high else 2))


def upgrade_cost(key, model_id):
    """그룹 상수가 말하는 문항당 추정 차액 (credits)."""

    if key not in routing_tables.GROUP_WEIGHT or model_id == LIGHT:
        return Decimal(0)
    weight = Decimal(routing_tables.GROUP_WEIGHT[key])
    mult = routing_tables.GROUP_COST_MULTIPLIER[key].get(model_id)
    if mult is None:
        return Decimal(0)
    return weight * (Decimal(mult) - routing_tables.MULT_SCALE) / (
        Decimal(routing_tables.MULT_SCALE) * routing_tables.WEIGHT_SCALE
    )


def main() -> int:
    rows, policy = load_rows()
    labels = json.loads((ROOT / "notes/train_labels.json").read_text("utf-8"))
    episodes = json.loads(
        (ROOT / "data/materialized/train/inputs.json").read_text("utf-8")
    )["episodes"]
    for row, episode in zip(rows, episodes):
        row["true_type"] = KO_TO_SLUG[labels[episode["episode_id"]][0]]
        row["true_key"] = band(row["true_type"], row["chars"])
        row["pred_key"] = group_key(row["features"])

    families = sorted(set(KO_TO_SLUG.values()) | {r["type"] for r in rows})

    with localcontext() as context:
        context.prec = 80
        # --- 1. confusion matrix -------------------------------------
        counts: dict = {}
        weighted: dict = {}
        for row in rows:
            pair = (row["true_type"], row["type"])
            counts[pair] = counts.get(pair, 0) + 1
            # 비용가중 = 그 문항을 ax31로 올릴 때의 실제 차액
            weighted[pair] = weighted.get(pair, Decimal(0)) + (
                row[AX31][1] - row[LIGHT][1]
            )

        print("=== 1. confusion matrix (문항 수) — 행: 실제, 열: 예측 ===")
        header = "".join(f"{f[:11]:>12}" for f in families)
        corner = '실제\\예측'
        print(f"{corner:<18}{header}")
        for true_type in families:
            cells = "".join(
                f"{counts.get((true_type, p), 0):>12}" for p in families
            )
            print(f"{true_type:<18}{cells}")

        print("\n=== 1b. confusion matrix (비용가중: ax31 승격 차액 credits) ===")
        corner = '실제\\예측'
        print(f"{corner:<18}{header}")
        for true_type in families:
            cells = "".join(
                f"{weighted.get((true_type, p), Decimal(0)):>12.4f}"
                for p in families
            )
            print(f"{true_type:<18}{cells}")

        # --- 2. 오분류 문항의 추정 vs 실제 차액 ------------------------
        wrong = [r for r in rows if r["true_type"] != r["type"]]
        print(f"\n=== 2. 오분류 {len(wrong)}건의 차액 (추정=예측그룹 상수, 실제=outcomes) ===")
        by_pair: dict = {}
        for row in wrong:
            pair = (row["true_type"], row["type"])
            estimated = upgrade_cost(row["pred_key"], AX31)
            actual = row[AX31][1] - row[LIGHT][1]
            entry = by_pair.setdefault(
                pair, {"n": 0, "est": Decimal(0), "act": Decimal(0)}
            )
            entry["n"] += 1
            entry["est"] += estimated
            entry["act"] += actual
        print(f"{'실제 -> 예측':<40}{'n':>4}{'추정차액':>12}{'실제차액':>12}{'배수':>8}")
        print("-" * 78)
        for pair, entry in sorted(
            by_pair.items(), key=lambda kv: -abs(kv[1]["act"] - kv[1]["est"])
        ):
            factor = entry["act"] / entry["est"] if entry["est"] > 0 else Decimal(0)
            print(f"{pair[0] + ' -> ' + pair[1]:<40}{entry['n']:>4}"
                  f"{entry['est']:>12.4f}{entry['act']:>12.4f}{factor:>8.2f}x")

        # --- 3. oracle vs 현행 분류기 ---------------------------------
        print("\n=== 3. oracle 유형 라우터 vs 현행 분류기 라우터 (actual planner) ===")
        install_shipped("A")
        print(f"{'등급':<10}{'분류기 사용률':>14}{'oracle 사용률':>15}{'차이':>9}"
              f"{'분류기 점수':>12}{'oracle 점수':>12}")
        print("-" * 74)

        class _Fake:
            __slots__ = ("main_type", "character_count")

            def __init__(self, main_type, chars):
                self.main_type = main_type
                self.character_count = chars

        oracle_rows = [dict(row) for row in rows]
        for row in oracle_rows:
            row["features"] = _Fake(row["true_type"], row["chars"])
        any_fail = False
        for tier in TIERS:
            here = run_batch(rows, policy, tier)
            there = run_batch(oracle_rows, policy, tier)
            if here["usage"] >= 1:
                any_fail = True
            print(f"{tier:<10}{here['usage']:>14.1%}{there['usage']:>15.1%}"
                  f"{here['usage'] - there['usage']:>+9.1%}"
                  f"{here['quality']:>12.4f}{there['quality']:>12.4f}")

        # --- 4. 오분류 별도 stress ------------------------------------
        print("\n=== 4. 표적 오분류 stress (해당 유형을 강제 오분류) ===")
        print(f"{'시나리오':<34}{'등급':<10}{'사용률':>10}{'판정':>8}")
        print("-" * 64)
        targets = [
            ("AIME -> word-problem", "competition-math", "word-problem"),
            ("long-context -> word-problem", "long-context", "word-problem"),
            ("long-context -> korean-reading", "long-context", "korean-reading"),
            ("AIME -> symbolic-math", "competition-math", "symbolic-math"),
        ]
        for label, source, destination in targets:
            forced = []
            for row in rows:
                clone = dict(row)
                if row["true_type"] == source:
                    clone["features"] = _Fake(destination, row["chars"])
                forced.append(clone)
            for tier in TIERS:
                result = run_batch(forced, policy, tier)
                failed = result["usage"] >= 1
                any_fail = any_fail or failed
                print(f"{label:<34}{tier:<10}{result['usage']:>10.1%}"
                      f"{'실패' if failed else 'OK':>8}")

        # --- 5. 그룹 선택이 바뀌는가 ----------------------------------
        print("\n=== 5. 오분류가 planner의 그룹 선택을 바꾸는가 ===")
        for tier in TIERS:
            here = set(run_batch(rows, policy, tier)["chosen"])
            there = set(run_batch(oracle_rows, policy, tier)["chosen"])
            only_here = sorted(here - there)
            only_there = sorted(there - here)
            print(f"  [{tier}] 분류기만 선택 {len(only_here)} / oracle만 선택 {len(only_there)}")
            for key, model_id in only_here:
                print(f"      + {key[0]} L{key[1]} -> {model_id}")
            for key, model_id in only_there:
                print(f"      - {key[0]} L{key[1]} -> {model_id}")

        print("\n=== 사전 판정 ===")
        if any_fail:
            print("  예산 기준 실패 발생 -> 분류기 수정 후보를 연다 (vNext)")
        else:
            print("  예산 기준 실패 없음 -> 현행 유지 + 잔존 위험으로 기록")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
