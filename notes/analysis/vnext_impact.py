"""vNext 분류기 견고성 수정 3건의 영향 측정 — 측정만. heuristic.py 는 건드리지 않는다.

수정 3건
--------
(1) 접두사 취약성:  ^ -> (?:^|\n),  startswith -> 메시지 단위,  Q:/질문: 변형 추가
(2) UNKNOWN 분리:   어떤 규칙에도 안 걸리면 word-problem 이 아니라 UNKNOWN.
                    UNKNOWN 은 LENGTH_BOUNDS 에 넣지 않으므로 group_key 가 None 을
                    돌려주고 planner 가 light 로 고정한다 (승격 불가). planner 무수정.
(3) long-context:   길이 OR 조건. len >= 8000 이면 babilong 질문 패턴 없이도 long-context.

사용법:
    PYTHONPATH=src:notes/analysis python3 notes/analysis/vnext_impact.py
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from validate_classifier import KO_TO_SLUG

from ossp_router import heuristic
from ossp_router.heuristic import (
    CODE_TRACE, COMMONSENSE_MC, COMPETITION_MATH, KOREAN_READING, LOGIC_PUZZLE,
    LONG_CONTEXT, SYMBOLIC_MATH, WORD_PROBLEM, classify_main_type,
)
from ossp_router.protocol import load_input

ROOT = Path(__file__).resolve().parents[2]
UNKNOWN = "unknown"
LONG_CONTEXT_CHARS = 8_000

# (1) ^ 를 줄머리로 넓힌 판본. $ 는 문자열 끝 의미를 유지한다(사양대로 ^ 만 바꾼다).
#
# 단 `^\S+ divided by \S+$` 처럼 ^ 와 $ 가 짝인 대안은 문자열 전체 앵커를 유지한다.
# 이 대안은 "짧은 식 하나가 프롬프트 전부"인 경우를 노린 것이라, ^ 만 줄머리로 넓히면
# 긴 프롬프트의 마지막 줄에 걸린다. 실제로 AIME 1건(train-0839)이
# `\nis divided by 1000.` 에 걸려 symbolic-math 로 새어나갔다 — HANDOFF 17.3 이
# 잔존 위험으로 기록한 바로 그 방향이다.
_PAIRED = "^\\S+ divided by \\S+$"
_SYMBOLIC_VNEXT = re.compile(
    heuristic._SYMBOLIC_MATH_MARKERS.pattern
    .replace(_PAIRED, "\x00")
    .replace("^", "(?:^|\n)")
    .replace("\x00", _PAIRED)
)
_ASK_PREFIX = re.compile(r"(?:^|\n)(?:Question|Q|질문|문제)\s*[:.] ")
_PREFIXES = ("Question:", "Q:", "질문:", "문제:", "Question.", "Q.")

# (2) word-problem 양성 규칙. 수량이 있고 묻는 형태여야 한다.
#
# 수량 판정에 숫자만 쓰면 "three children" 처럼 수를 글자로 쓴 문장제가 빠진다.
# 물음 판정은 메시지 단위로 한다 — 뒤에 메시지가 하나 붙었다고 문장제가 아니게 되면
# 그 규칙은 (1)이 고치려는 접두사 취약성과 같은 결함을 꼬리 쪽에 갖는 셈이다.
_WP_ASK = re.compile(
    r"\bHow (?:many|much|long|old|far|fast|often)\b|\bin total\b|"
    r"\baltogether\b|\bwhat is the\b|\bcalculate\b|\bdetermine\b|"
    r"\bfind\b|\bsolve\b|\bconvert\b|\bround(?:ed)? to\b",
    re.IGNORECASE,
)
_QUANTITY = re.compile(
    r"\d|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"twenty|thirty|forty|fifty|hundred|thousand|million|half|twice|double|"
    r"each|every|per)\b",
    re.IGNORECASE,
)


def is_word_problem(body: str, parts=None) -> bool:
    asks = body.endswith("?") or any(
        part.endswith("?") for part in (parts or ())
    ) or bool(_WP_ASK.search(body))
    return bool(_QUANTITY.search(body)) and asks


def classify_vnext(text: str, segments=None) -> str:
    body = text.strip()
    tail = body[-300:]
    parts = [segment.strip() for segment in (segments or [body])]
    if "def f(" in body and "assert" in body:
        return CODE_TRACE
    hangul = sum("가" <= character <= "힣" for character in body)
    if hangul / max(1, len(body)) > 0.15:
        return KOREAN_READING
    if len(body) >= LONG_CONTEXT_CHARS or (
        len(body) > 3_000 and heuristic._BABILONG_QUESTION.search(tail)
    ):
        return LONG_CONTEXT
    if any(part.startswith(_PREFIXES) for part in parts) and "\nA." in body and "\nB." in body:
        return COMMONSENSE_MC
    if _ASK_PREFIX.search(body) and heuristic._LOGIC_PUZZLE_BODY.search(body):
        return LOGIC_PUZZLE
    if _SYMBOLIC_VNEXT.search(body):
        return SYMBOLIC_MATH
    if heuristic._COMPETITION_MARKERS.search(body):
        return COMPETITION_MATH
    if is_word_problem(body, parts):
        return WORD_PROBLEM
    return UNKNOWN


SYSTEM_EN = "You are a helpful assistant."
SYSTEM_KO = "당신은 사용자의 질문에 정확하게 답변하는 인공지능 비서입니다."


def shapes(prompt):
    half = len(prompt) // 2
    return {
        "user 1개": [prompt],
        "system(EN)+user": [SYSTEM_EN, prompt],
        "system(KO)+user": [SYSTEM_KO, prompt],
        "user 2개로 분할": [prompt[:half], prompt[half:]],
        "system+user+assistant": [SYSTEM_EN, prompt, "Let me think step by step."],
        "역순(user 뒤 system)": [prompt, SYSTEM_EN],
    }


def main() -> int:
    batch = load_input(ROOT / "data/materialized/train/inputs.json")
    labels = json.loads((ROOT / "notes/train_labels.json").read_text("utf-8"))
    rows = []
    for episode in batch.episodes:
        text = (
            episode.prompt
            if episode.prompt is not None
            else "\n".join(m.content for m in episode.messages)
        )
        rows.append({
            "id": episode.episode_id,
            "text": text,
            "chars": len(text),
            "now": classify_main_type(text),
            "next": classify_vnext(text),
            "true": KO_TO_SLUG[labels[episode.episode_id][0]],
        })

    print("=== 1. prompt형 train 재분류 (현행 -> vNext) ===")
    moves = Counter((r["now"], r["next"]) for r in rows if r["now"] != r["next"])
    print(f"  총 {sum(moves.values())}건 / {len(rows)}건 이동")
    for (before, after), count in moves.most_common():
        correct = sum(
            1 for r in rows
            if r["now"] == before and r["next"] == after and r["true"] == after
        )
        print(f"    {before:>16} -> {after:<16} {count:>4}건  "
              f"(정답과 일치 {correct}건)")

    accuracy_now = sum(r["now"] == r["true"] for r in rows) / len(rows)
    accuracy_next = sum(r["next"] == r["true"] for r in rows) / len(rows)
    unknown = [r for r in rows if r["next"] == UNKNOWN]
    print(f"\n  정확도 현행 {accuracy_now:.2%} -> vNext {accuracy_next:.2%} "
          f"(UNKNOWN 은 정답 불일치로 계산)")
    print(f"  UNKNOWN {len(unknown)}건 — 실제 유형 {Counter(r['true'] for r in unknown).most_common()}")

    print("\n=== 2. 유형별 문항 수 변화 ===")
    now_counts = Counter(r["now"] for r in rows)
    next_counts = Counter(r["next"] for r in rows)
    print(f"  {'유형':<18}{'현행':>7}{'vNext':>8}{'차이':>7}")
    for family in sorted(set(now_counts) | set(next_counts)):
        before, after = now_counts[family], next_counts[family]
        print(f"  {family:<18}{before:>7}{after:>8}{after - before:>+7}")

    print("\n=== 3. messages형 견고성 (합성 변환, 분류 일치율) ===")
    prompts = [r["text"] for r in rows]
    base_now = [r["now"] for r in rows]
    base_next = [r["next"] for r in rows]
    print(f"  {'변환':<24}{'현행':>9}{'vNext':>9}{'개선':>8}")
    for label in shapes(""):
        agree_now = agree_next = 0
        for prompt, was_now, was_next in zip(prompts, base_now, base_next):
            parts = shapes(prompt)[label]
            joined = "\n".join(parts)
            agree_now += classify_main_type(joined) == was_now
            agree_next += classify_vnext(joined, parts) == was_next
        rate_now = agree_now / len(prompts)
        rate_next = agree_next / len(prompts)
        print(f"  {label:<24}{rate_now:>9.1%}{rate_next:>9.1%}"
              f"{rate_next - rate_now:>+8.1%}")

    print("\n=== 4. 길이 구간(그룹) 재계산 대상 ===")
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["next"]].append(row["chars"])
    for family in sorted(by_family):
        sizes = sorted(by_family[family])
        note = "  <- 그룹 없음(light 고정)" if family == UNKNOWN else ""
        print(f"  {family:<18} n={len(sizes):<5} "
              f"min={sizes[0]:<7} 중앙={sizes[len(sizes) // 2]:<7} max={sizes[-1]}{note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
