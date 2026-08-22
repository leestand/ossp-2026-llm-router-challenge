# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""이식된 분류기(ossp_router.heuristic) 검증 — 오프라인 전용.

라벨 파일(notes/*.json)과 비교해 유형 분포 재현 여부와 AIME 감지 성능을 잰다.

사용법:
    PYTHONPATH=src python3 notes/analysis/validate_classifier.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from ossp_router.heuristic import (
    CODE_TRACE,
    COMMONSENSE_MC,
    COMPETITION_MATH,
    KOREAN_READING,
    LOGIC_PUZZLE,
    LONG_CONTEXT,
    SYMBOLIC_MATH,
    WORD_PROBLEM,
    classify_main_type,
)

ROOT = Path(__file__).resolve().parents[2]

# 라벨 파일의 한글 유형명 -> 이식 코드의 슬러그
KO_TO_SLUG = {
    "코드 실행 예측": CODE_TRACE,
    "한글 지문 독해": KOREAN_READING,
    "긴 문맥 위치추적": LONG_CONTEXT,
    "상식 객관식(A/B)": COMMONSENSE_MC,
    "속성 논리퍼즐": LOGIC_PUZZLE,
    "관계 논리퍼즐": LOGIC_PUZZLE,  # dev 2건, 속성형으로 흡수됨
    "산술·대수 연산": SYMBOLIC_MATH,
    "경시 수학(AIME)": COMPETITION_MATH,
    "응용 수학 문장제": WORD_PROBLEM,
}
LABEL_FILE = {"train": "train_labels.json", "dev": "dev_labels_fixed.json"}
ORDER = (
    SYMBOLIC_MATH,
    WORD_PROBLEM,
    CODE_TRACE,
    KOREAN_READING,
    LOGIC_PUZZLE,
    COMMONSENSE_MC,
    LONG_CONTEXT,
    COMPETITION_MATH,
)


def run(split: str) -> None:
    labels = json.loads((ROOT / "notes" / LABEL_FILE[split]).read_text("utf-8"))
    episodes = json.loads(
        (ROOT / "data" / "materialized" / split / "inputs.json").read_text("utf-8")
    )["episodes"]

    predicted, expected, confusion = {}, {}, Counter()
    for episode in episodes:
        episode_id = episode["episode_id"]
        text = episode.get("prompt")
        if text is None:
            text = "\n".join(m["content"] for m in episode["messages"])
        predicted[episode_id] = classify_main_type(text)
        expected[episode_id] = KO_TO_SLUG[labels[episode_id][0]]
        if predicted[episode_id] != expected[episode_id]:
            confusion[(expected[episode_id], predicted[episode_id])] += 1

    pred_counts = Counter(predicted.values())
    true_counts = Counter(expected.values())
    agree = sum(1 for k in predicted if predicted[k] == expected[k])

    print(f"=== {split} ({len(episodes)} 문항) ===")
    print(f"{'유형':<20}{'라벨':>7}{'분류기':>8}{'차이':>7}")
    print("-" * 44)
    for slug in ORDER:
        diff = pred_counts[slug] - true_counts[slug]
        mark = "" if diff == 0 else ("  +" if diff > 0 else "  ")
        print(
            f"{slug:<20}{true_counts[slug]:>7}{pred_counts[slug]:>8}"
            f"{mark}{diff if diff else '-':>5}"
        )
    print(f"\n문항 단위 정확도: {agree}/{len(episodes)} = {agree / len(episodes):.3%}")
    if confusion:
        print("주요 혼동 (라벨 -> 예측):")
        for (true_slug, pred_slug), count in confusion.most_common(6):
            print(f"   {true_slug:<18} -> {pred_slug:<18} {count:>4}")

    # AIME 감지 성능
    aime_true = {k for k, v in expected.items() if v == COMPETITION_MATH}
    aime_pred = {k for k, v in predicted.items() if v == COMPETITION_MATH}
    print(
        f"\nAIME 감지: {len(aime_true & aime_pred)}/{len(aime_true)} 탐지, "
        f"오탐 {len(aime_pred - aime_true)}건"
    )
    for episode_id in sorted(aime_true - aime_pred):
        print(f"   [미탐] {episode_id}")
    for episode_id in sorted(aime_pred - aime_true):
        ko = [k for k, v in KO_TO_SLUG.items() if v == expected[episode_id]]
        print(f"   [오탐] {episode_id} (실제 {ko})")
    print()


if __name__ == "__main__":
    for name in ("train", "dev"):
        run(name)
