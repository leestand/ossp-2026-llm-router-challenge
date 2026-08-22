# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""messages형 입력에 대한 분류 견고성 진단 — 진단만. 코드는 수정하지 않는다.

공개 train/dev는 100% prompt형이므로, prompt형을 messages형으로 합성 변환해
분류 결과가 어떻게 흔들리는지 잰다. 라우터는 `episode_text()`가 role을 버리고
content를 개행으로 이어붙인 문자열만 본다.

측정 항목
--------
1. train/dev의 messages형 비율
2. 변환 형태별 분류 일치율 (prompt형 대비)
3. system 메시지가 Question: / 코드 / 수학 패턴을 가리는 사례
4. 메시지 순서·role 민감도
5. 긴 messages의 word-problem / korean-reading 오분류
6. **planner 수준 영향**: 전량 messages형일 때 등급별 실사용률

사용법:
    PYTHONPATH=src:notes/analysis python3 notes/analysis/messages_probe.py
"""

from __future__ import annotations

import json
from collections import Counter
from decimal import localcontext
from pathlib import Path

from preregistered_ab import TIERS, install_shipped, load_rows, run_batch

from ossp_router.heuristic import classify_main_type, group_key

ROOT = Path(__file__).resolve().parents[2]

SYSTEM_EN_SHORT = "You are a helpful assistant."
SYSTEM_EN_LONG = (
    "You are a careful assistant. Read the user's request in full before "
    "answering. Show your reasoning briefly, then give the final answer on "
    "its own line. Do not fabricate facts you cannot verify."
)
SYSTEM_KO = "당신은 사용자의 질문에 정확하게 답변하는 인공지능 비서입니다."


def shapes(prompt):
    """prompt 하나를 여러 messages형으로 변환한다 (라우터가 보는 문자열 기준)."""

    half = len(prompt) // 2
    return {
        "user 1개": prompt,
        "system(EN 짧게)+user": SYSTEM_EN_SHORT + "\n" + prompt,
        "system(EN 길게)+user": SYSTEM_EN_LONG + "\n" + prompt,
        "system(KO)+user": SYSTEM_KO + "\n" + prompt,
        "user 2개로 분할": prompt[:half] + "\n" + prompt[half:],
        "system+user+assistant": (
            SYSTEM_EN_SHORT + "\n" + prompt + "\n" + "Let me think step by step."
        ),
        "역순(user 뒤 system)": prompt + "\n" + SYSTEM_EN_SHORT,
    }


class _Fake:
    __slots__ = ("main_type", "character_count")

    def __init__(self, main_type, chars):
        self.main_type = main_type
        self.character_count = chars


def main() -> int:
    for split in ("train", "dev"):
        episodes = json.loads(
            (ROOT / f"data/materialized/{split}/inputs.json").read_text("utf-8")
        )["episodes"]
        count = sum(1 for e in episodes if "messages" in e)
        print(f"{split}: messages형 {count}/{len(episodes)} ({count / len(episodes):.1%})")

    prompts = [
        e["prompt"]
        for e in json.loads(
            (ROOT / "data/materialized/train/inputs.json").read_text("utf-8")
        )["episodes"]
    ]
    base = [classify_main_type(p) for p in prompts]

    print("\n=== 2. 변환 형태별 분류 일치율 (train 1,760, prompt형 대비) ===")
    print(f"{'형태':<24}{'일치율':>9}{'변경':>7}   주요 변화 (실제->변경후)")
    print("-" * 86)
    variants = {}
    for label in shapes(""):
        changed = Counter()
        agree = 0
        converted = []
        for prompt, original in zip(prompts, base):
            text = shapes(prompt)[label]
            converted.append(text)
            new = classify_main_type(text)
            if new == original:
                agree += 1
            else:
                changed[(original, new)] += 1
        variants[label] = converted
        top = ", ".join(
            f"{a}->{b} {n}" for (a, b), n in changed.most_common(3)
        )
        print(f"{label:<24}{agree / len(prompts):>9.1%}{len(prompts) - agree:>7}   {top}")

    print("\n=== 3. system 메시지가 규칙을 가리는 사례 ===")
    examples = {
        "commonsense-mc": "startswith('Question:') 가 system 접두에 깨짐",
        "symbolic-math": "^ 앵커 패턴(^Solve, ^Calculate...)이 깨짐",
        "korean-reading": "한글 비율 희석 또는 상승",
        "long-context": "길이 임계 3000 근처 이동",
    }
    for family, why in examples.items():
        idx = [i for i, f in enumerate(base) if f == family][:400]
        broken = sum(
            1
            for i in idx
            if classify_main_type(shapes(prompts[i])["system(EN 짧게)+user"]) != family
        )
        print(f"  {family:<18} n={len(idx):<5} system 접두로 바뀜 {broken:>4}  ({why})")

    print("\n=== 4. 순서·role 민감도 ===")
    forward = variants["system(EN 짧게)+user"]
    backward = variants["역순(user 뒤 system)"]
    same = sum(
        1
        for a, b in zip(forward, backward)
        if classify_main_type(a) == classify_main_type(b)
    )
    print(f"  같은 내용, system 위치만 다름 -> 분류 일치 {same}/{len(prompts)}"
          f" ({same / len(prompts):.1%})")
    print("  role 자체는 무시된다: user/system/assistant 라벨을 바꿔도 결과가 동일하다")
    print("  (episode_text 가 content 만 이어붙이므로 순서와 길이만 영향)")

    print("\n=== 5. 한글 system 접두의 효과 ===")
    ko = variants["system(KO)+user"]
    to_korean = sum(
        1
        for original, text in zip(base, ko)
        if original != "korean-reading" and classify_main_type(text) == "korean-reading"
    )
    print(f"  한글이 아니었는데 korean-reading 으로 바뀐 문항: {to_korean}")

    print("\n=== 6. planner 수준 영향 (전량 messages형 가정) ===")
    rows, policy = load_rows()
    install_shipped("A")
    print(f"{'형태':<24}" + "".join(f"{t:>12}" for t in TIERS)
          + f"{'최대 사용률':>13}{'판정':>7}")
    print("-" * 86)
    with localcontext() as context:
        context.prec = 80
        for label, converted in [("(원본 prompt형)", prompts)] + list(variants.items()):
            skewed = []
            for row, text in zip(rows, converted):
                clone = dict(row)
                clone["features"] = _Fake(classify_main_type(text), len(text))
                skewed.append(clone)
            usages = []
            for tier in TIERS:
                result = run_batch(skewed, policy, tier)
                usages.append(result["usage"])
            worst = max(usages)
            print(f"{label:<24}" + "".join(f"{u:>11.1%}" for u in usages)
                  + f"{worst:>13.1%}{'실패' if worst >= 1 else 'OK':>7}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
