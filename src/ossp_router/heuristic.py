# SPDX-FileCopyrightText: Copyright 2026 SK TELECOM CO., LTD.
# SPDX-License-Identifier: Apache-2.0
# Modified 2026 by To the Infinity and 비용

"""프롬프트 전용 특징 추출·유형 분류와 규칙 기반 라우터.

이 모듈은 두 가지 역할을 한다.

1. 공용 프롬프트 분석. ``episode_text``/``extract_features``/
   ``classify_main_type``/``complexity_score``가 문항 하나를 프롬프트만으로
   특징화한다(모델 출력은 어느 경로에서도 읽지 않는다). ``our_router``는
   ``extract_features``와 ``episode_text``를 dense 특징 15개 구성과 premium
   중첩 서브예산의 symbolic-math 판정에 쓰고, ``write_submission_atomic``을
   docs/RUNTIME.md가 요구하는 원자적 출력 교체에 재사용한다.

2. 자립형 규칙 기반 기준선 라우터(E-safe 정책). ``plan_models``/
   ``make_submission``이 (유형, 길이 밴드) 그룹을 고정된 순서로 승격시키며
   등급별 목표 사용률 안에 머문다. 상수는 공개 train split에서 생성한
   ``routing_tables``에서 온다. think 모델은 전 등급에서 제외한다
   (``_TIER_ALLOWS_THINK``). ``router-run`` CLI로 실행되는 비교 기준선이며
   제출 경로가 아니다 -- 컨테이너 진입점은 ``our_router``를 실행하고, 제출
   경로의 등급별 모델 허용은 ``our_router._TIER_ALLOWED_MODELS``가 정한다.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from . import routing_tables
from .protocol import (
    TIERS,
    Decision,
    Episode,
    InputBatch,
    ProtocolError,
    RoutingPolicy,
    Submission,
    dumps_json,
    load_bundled_policy,
    load_input,
    load_policy,
    parse_submission,
    submission_to_dict,
)


_CODE_MARKERS = re.compile(
    r"```|(?:^|\s)(?:def|class|function|SELECT|FROM|import|#include)\b|"
    r"[{};]\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_MATH_MARKERS = re.compile(r"[=+\-*/^∑∫√≈≠≤≥<>]|\\(?:frac|sum|int|sqrt)\b")
_NUMBER = re.compile(r"\d")
_WORD = re.compile(r"[A-Za-z가-힣]+")
_SENTENCE_END = re.compile(r"[.!?。！？]")
_REASONING_WORDS = re.compile(
    r"\b(?:prove|derive|reason|analyze|explain why|algorithm|complexity|"
    r"증명|유도|추론|분석|알고리즘|복잡도)\b",
    re.IGNORECASE,
)


# --- 프롬프트 유형 분류기 -------------------------------------------------
# 규칙 기반, 프롬프트 내용만 사용. 수작업 검수 라벨 대비 main_type 정확도
# 95.4%를 측정한 오프라인 연구에서 이식했으며, 측정치가 그대로 유효하도록
# 패턴을 한 글자도 바꾸지 않고 유지한다.

CODE_TRACE = "code-trace"
KOREAN_READING = "korean-reading"
LONG_CONTEXT = "long-context"
COMMONSENSE_MC = "commonsense-mc"
LOGIC_PUZZLE = "logic-puzzle"
SYMBOLIC_MATH = "symbolic-math"
COMPETITION_MATH = "competition-math"
WORD_PROBLEM = "word-problem"

MAIN_TYPES = (
    CODE_TRACE,
    KOREAN_READING,
    LONG_CONTEXT,
    COMMONSENSE_MC,
    LOGIC_PUZZLE,
    SYMBOLIC_MATH,
    COMPETITION_MATH,
    WORD_PROBLEM,
)

_REL_VERBS = r"(?:likes|sees|eats|chases|visits|needs)"
_ATTR_ADJ = (
    r"(?:big|cold|round|red|blue|green|kind|nice|quiet|smart|rough|white|"
    r"furry|young)"
)

# 길게 합성된 지문 끝에 붙는 위치 추적형 질문 패턴 (babilong 계열).
_BABILONG_QUESTION = re.compile(
    r"Is \w+ in the \w+\?|Where is (?:the )?\w+\?|What is \w+ carrying\?|"
    r"How many objects is \w+ carrying\?|"
    r"Where was (?:the )?\w+ before (?:the )?\w+\?|"
    r"Who gave the \w+(?: to \w+)?\?|What did \w+ give to \w+\?|"
    r"What is (?:north|south|east|west) of the \w+\?|Who received the \w+\?|"
    r"Who did \w+ give the \w+ to\?|Where is \w+ now\?"
)

_LOGIC_PUZZLE_BODY = re.compile(
    rf"\b(?:is|are) (?:not )?{_ATTR_ADJ}\b|\b{_REL_VERBS}\b"
)

# 아래 대안들의 ^와 $ 앵커는 프롬프트 전체의 시작/끝을 뜻하는 것에 의존하므로,
# 이 패턴은 반드시 non-MULTILINE으로 유지해야 한다.
_SYMBOLIC_MATH_MARKERS = re.compile(
    r"\*\*|\bwrt\b|\bSimplify\b|^Calculate\b|^Round\b|^Sort\b|\bin base\b|"
    r"derivative|^Which is|^Let [a-z]\(|^Solve\b|\bprob of\b|"
    r"\bprob of picking\b|common (?:factor|multiple|denominator)|"
    r"^Suppose -?\d*[a-z]|^Let [a-z] (?:be|=)|^Put |^Is -?\d|^Does \d|"
    r"^List the|^Convert|^Work out|^Add |^Multiply |^Divide |^Subtract |"
    r"^Total of|^Sum of|^Product of|^Evaluate|^Express|^Rearrange|^Collect|"
    r"^Factoriz|^What comes next|^Expand\b|rounded to|^In base|"
    r"(?:picked|chosen) without replacement|nearest to|"
    r"^-?\d+(?:\.\d+)?\s*[-+*/]|^\(+-?\d|"
    r"^What is (?:the )?(?:-?\d|prob|value of)|"
    r"\b(?:units|tens|hundreds|thousands|millions|ten thousands|"
    r"hundred thousands|ten millions|hundred millions|billions) digit\b|"
    r"\bproduct of -?\d|\bdifference between -?\d|\bprime factors\b|"
    r"k'th term|-?\d+(?:\.\d+)? times -?\d|\bsmallest value\b|"
    r"\bbiggest value\b|\blargest value\b|divided by -?\d+\s*$|"
    r"^\S+ divided by \S+$"
)

# 경시 수학(AIME) 판별 마커. 위 기본 규칙만으로는 경시 문항이 전부
# WORD_PROBLEM으로 흘러가므로, 이 패턴은 그 한 유형만 세분한다.
# train split 실측: 24/24 검출, 비경시 문장제 271건 중 오탐 0건.
_COMPETITION_MARKERS = re.compile(
    r"\\[a-zA-Z]{2,}"
    r"|(?:^|(?<=[.$] ))Find (?:the|all|a |an )"
    r"|relatively prime"
    r"|\[asy\]"
    r"|Let \$[A-Za-z]\$ be"
    r"|Let [A-Z]{3,}\b",
    re.MULTILINE,
)


def classify_main_type(text: str) -> str:
    """Return the prompt family using content-only rules."""

    body = text.strip()
    tail = body[-300:]
    if "def f(" in body and "assert" in body:
        return CODE_TRACE
    hangul = sum("가" <= character <= "힣" for character in body)
    if hangul / max(1, len(body)) > 0.15:
        return KOREAN_READING
    if len(body) > 3_000 and _BABILONG_QUESTION.search(tail):
        return LONG_CONTEXT
    if body.startswith("Question:") and "\nA." in body and "\nB." in body:
        return COMMONSENSE_MC
    if re.search(r"\nQuestion: ", body) and _LOGIC_PUZZLE_BODY.search(body):
        return LOGIC_PUZZLE
    if _SYMBOLIC_MATH_MARKERS.search(body):
        return SYMBOLIC_MATH
    if _COMPETITION_MARKERS.search(body):
        return COMPETITION_MATH
    return WORD_PROBLEM


@dataclass(frozen=True)
class PromptFeatures:
    """프롬프트 내용에서 직접 계산한 소규모 특징 집합."""

    character_count: int
    message_count: int
    word_count: int
    sentence_count: int
    hangul_ratio: float
    code_marker_count: int
    math_marker_count: int
    numeric_density: float
    long_context: bool
    reasoning_marker_count: int
    main_type: str


def episode_text(episode: Episode) -> str:
    """라우팅 시점에 주어지는 prompt 또는 messages의 content만 반환한다."""

    if episode.prompt is not None:
        return episode.prompt
    assert episode.messages is not None
    return "\n".join(message.content for message in episode.messages)


def extract_features(episode: Episode) -> PromptFeatures:
    """ID, 순서, 메타데이터를 읽지 않고 단순 특징을 계산한다."""

    text = episode_text(episode)
    characters = len(text)
    nonspace = sum(not character.isspace() for character in text)
    hangul = sum("\uac00" <= character <= "\ud7a3" for character in text)
    numbers = len(_NUMBER.findall(text))
    message_count = 1 if episode.prompt is not None else len(episode.messages or ())
    return PromptFeatures(
        character_count=characters,
        message_count=message_count,
        word_count=len(_WORD.findall(text)),
        sentence_count=max(1, len(_SENTENCE_END.findall(text))),
        hangul_ratio=hangul / max(1, nonspace),
        code_marker_count=len(_CODE_MARKERS.findall(text)),
        math_marker_count=len(_MATH_MARKERS.findall(text)),
        numeric_density=numbers / max(1, nonspace),
        long_context=characters >= 8_000,
        reasoning_marker_count=len(_REASONING_WORDS.findall(text)),
        main_type=classify_main_type(text),
    )


def complexity_score(features: PromptFeatures) -> int:
    """공식 참조 baseline만 쓰는, 의도적으로 거친 복잡도 점수."""

    score = 0
    if features.character_count >= 500:
        score += 1
    if features.character_count >= 2_000:
        score += 1
    if features.long_context:
        score += 2
    if features.message_count >= 3:
        score += 1
    if features.code_marker_count:
        score += 2
    if features.math_marker_count >= 2 or features.numeric_density >= 0.08:
        score += 2
    elif features.math_marker_count:
        score += 1
    if features.reasoning_marker_count:
        score += 1
    if features.word_count >= 350 or features.sentence_count >= 20:
        score += 1
    return score


_THINK_MODEL = "axk1-think"


# --- 배치 예산 플래너 -----------------------------------------------------
# 유형 단위 고정 표로는 등급 예산을 제대로 쓸 수 없다: 유형은 통째로 승격되거나
# 통째로 남기 때문에, premium은 통째로 살 수 있는 것이 바닥나 한도의 66%에서
# 멈춘다. 각 유형을 길이 3구간으로 쪼개면 24개 그룹이 되어, 예산을 훨씬 촘촘히
# 채울 수 있다.
#
# 비용은 실측이 아니라 추정이다: 공식 평가에서 라우터에게 주어지는 것은
# 프롬프트뿐이다. 각 그룹은 light 비용 가중치와 모델별 비용 배수를 갖고,
# 둘 다 공개 train split에서 측정했다. 배수를 참조 feature-budget baseline처럼
# 토큰 단가에서 유도하면 안 된다 -- 그 방식은 think 모델을 6.565배로 보지만
# 실측 배수는 23배다. think 모델이 단가만으로 짐작되는 것보다 훨씬 많은
# 출력 토큰을 내기 때문이다.
#
# 아래 연산은 전부 정수다. 부동소수점은 이식성 위험이 있다: 최하위 비트 하나의
# 차이가 승격/보류 판정 하나를 뒤집어 제출 결과를 바꿀 수 있다.
_WEIGHT_SCALE = routing_tables.WEIGHT_SCALE  # 문항당 light 비용 (스케일 적용)
_MULT_SCALE = routing_tables.MULT_SCALE  # light 모델 대비 비용 배수 스케일
_LENGTH_BOUNDS = routing_tables.LENGTH_BOUNDS
_GROUP_WEIGHT = routing_tables.GROUP_WEIGHT
_GROUP_COST_MULTIPLIER = routing_tables.GROUP_COST_MULTIPLIER
_UPGRADE_ORDER = routing_tables.UPGRADE_ORDER

# 계획이 도달하려는 등급별 목표 예산 사용률. 100%와의 간격은 train split과
# 평가셋 사이 비용 드리프트에 대비한 마진이며, 이 드리프트는 실재한다: 같은
# 선택이 all-light 대비 train에서 1.213배, dev에서 1.318배가 들었다.
# balanced는 추정이 가장 크게 흔들리는 등급이라 마진을 가장 넓게 잡았고,
# premium은 어차피 통째로 살 수 있는 승격이 바닥나 목표보다 한참 아래서 멈춘다.
_TIER_TARGET_USAGE = {
    "fast": Decimal("0.85"),
    "balanced": Decimal("0.80"),
    "premium": Decimal("0.85"),
}

# 어떤 등급도 think 모델을 사지 않는다. think 비용은 그룹 요약으로 추정할 수
# 없다: 출력 길이가 heavy-tail이라 중위수 1,571토큰에 최댓값 130,504토큰이고,
# 그런 문항 하나가 3.4 credits -- 공개 dev split premium 예산의 1/5이다.
# 가장 안정적으로 보이던 상식 객관식 유형 안에서도 최장 think 답변은 자기
# 유형 75분위수의 17배에 달한다.
#
# think를 그 유형에만 한정하고 75분위수로 가격을 매겨도 실패했다: train split
# 16개 반분할 홀드아웃에서 balanced가 추정 84% 대비 실제 예산의 99%까지
# 도달했다. 분위수를 올려도 나아지지 않았다 -- 선택되는 그룹이 바뀌며 더
# 초과했다. 예산 초과는 등급 전체가 0점이 되는데, 걸려 있는 think 승격의
# 가치는 최종 점수 약 0.002뿐이라 수지가 맞지 않는다.
#
# 이 상수는 기준선 라우터(router-run) 전용이며 제출 경로가 아니다. 이 라우터는
# 그룹 단위 전부-아니면-전무 승격이라 think 비용을 감당할 입자도가 없어 전
# 등급에서 제외한다. 제출 경로의 정책은 our_router._TIER_ALLOWED_MODELS다.
_TIER_ALLOWS_THINK = {"fast": False, "balanced": False, "premium": False}


def group_key(features: PromptFeatures) -> Optional[Tuple[str, int]]:
    """(유형, 길이 구간) 그룹 키를 반환하고, 미지 유형이면 None."""

    bounds = _LENGTH_BOUNDS.get(features.main_type)
    if bounds is None:
        return None
    lower, upper = bounds
    characters = features.character_count
    band = 0 if characters <= lower else (1 if characters <= upper else 2)
    return (features.main_type, band)


def plan_models(
    features: Sequence[PromptFeatures],
    policy: RoutingPolicy,
    tier: str,
) -> List[str]:
    """배치 전체에 등급 예산을 배분하며 문항마다 모델 하나를 고른다.

    그룹은 고정된 순서로 통째로 승격되거나 통째로 남는다. 따라서 결과는 각
    그룹에 몇 문항이 속하는지에만 의존하며, 문항의 도착 순서나 ID에는 절대
    의존하지 않는다.
    """

    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")
    keys = [group_key(item) for item in features]
    counts = Counter(key for key in keys if key in _GROUP_WEIGHT)
    if not counts:
        return [policy.light_model_id for _item in features]

    chosen = {key: policy.light_model_id for key in counts}
    multiplier = {key: _MULT_SCALE for key in counts}
    cost = sum(
        _GROUP_WEIGHT[key] * _MULT_SCALE * count for key, count in counts.items()
    )
    cap = int(
        Decimal(cost)
        * policy.tiers[tier].budget_multiplier
        * _TIER_TARGET_USAGE[tier]
    )
    allows_think = _TIER_ALLOWS_THINK[tier]

    # 각 항목은 그 그룹이 현재 갖고 있어야 할 모델을 명시한다. 한 단계를
    # 건너뛴 그룹은 다음 단계로 점프할 수 없다: 비용은 항상 실제로 배정돼
    # 있는 모델 기준으로 계산된다.
    for key, previous, model_id in _UPGRADE_ORDER:
        if key not in counts or chosen[key] != previous:
            continue
        if model_id == _THINK_MODEL and not allows_think:
            continue
        target = _GROUP_COST_MULTIPLIER[key].get(model_id)
        if target is None or target <= multiplier[key]:
            continue
        delta = _GROUP_WEIGHT[key] * (target - multiplier[key]) * counts[key]
        if cost + delta <= cap:
            cost += delta
            multiplier[key] = target
            chosen[key] = model_id
    return [chosen.get(key, policy.light_model_id) for key in keys]


def make_submission(
    inputs: InputBatch,
    policy: RoutingPolicy,
    tier: str,
    *,
    strategy: str = "prompt-heuristic",
) -> Submission:
    """단일 등급에 대한 완전한 v1 제출 하나를 생성한다."""

    if inputs.schema_version != policy.schema_version:
        raise ProtocolError("입력과 정책의 schema_version이 일치하지 않습니다.")
    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")
    if strategy not in {"always-light", "prompt-heuristic"}:
        raise ValueError(f"알 수 없는 baseline 라우터: {strategy}")
    if strategy == "always-light":
        models = [policy.light_model_id for _episode in inputs.episodes]
    else:
        models = plan_models(
            [extract_features(episode) for episode in inputs.episodes],
            policy,
            tier,
        )
    decisions = [
        Decision(episode.episode_id, model_id)
        for episode, model_id in zip(inputs.episodes, models)
    ]
    submission = Submission(
        schema_version=inputs.schema_version,
        challenge_id=inputs.challenge_id,
        policy_id=policy.policy_id,
        split=inputs.split,
        tier=tier,
        decisions=tuple(decisions),
    )
    # 생성기와 공개 v1 파서가 같은 엄격한 검증 경로를 지나게 한다.
    return parse_submission(submission_to_dict(submission))


def write_submission_atomic(path: Path, submission: Submission) -> None:
    """유효해 보이는 불완전 JSON 파일을 남기지 않도록 원자적으로 기록한다."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            dumps_json(submission_to_dict(submission)),
            encoding="utf-8",
        )
        temporary.chmod(0o644)
        os.replace(str(temporary), str(path))
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="router-run",
        description="프롬프트 기반 baseline 라우터를 한 등급에 대해 실행합니다.",
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--tier", choices=TIERS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        inputs = load_input(args.input)
        policy = (
            load_policy(args.policy)
            if args.policy is not None
            else load_bundled_policy()
        )
        submission = make_submission(inputs, policy, args.tier)
        write_submission_atomic(args.output, submission)
    except (OSError, ProtocolError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
    print(f"OK: {args.tier} 제출 파일을 생성했습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
