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

2. 자립형 규칙 기반 라우터(E-safe 정책). ``plan_models``/``make_submission``이
   (유형, 길이 밴드) 그룹을 고정된 순서로 승격시키며 등급별 목표 사용률 안에
   머문다. 상수는 공개 train split에서 생성한 ``routing_tables``에서 온다.
   외부 감사 뒤 think 모델을 전 등급에서 제외한 상태로 동결했고
   (``_TIER_ALLOWS_THINK``), 비교 기준선 겸 자체 CLI(``router-run``)로 남아
   있다. **제출 경로는 아니다** -- 컨테이너 진입점은 ``our_router``를 실행하며,
   등급별 모델 허용은 ``our_router._TIER_ALLOWED_MODELS``가 따로 정한다.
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


# --- Prompt family classifier -------------------------------------------
# Rule-based, content-only. Ported from an offline study that measured 95.4%
# main-type accuracy against hand-checked labels; the patterns are kept
# verbatim so the measured accuracy still applies.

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

# Position-tracking questions that close a long synthetic passage.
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

# Anchored alternatives below rely on ^ and $ meaning start/end of the whole
# prompt, so this pattern must stay non-MULTILINE.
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

# Competition-math (AIME) markers. The base rules above route every known
# competition item to WORD_PROBLEM, so this only refines that one family.
# Measured on the training split: 24/24 detected, 0 false positives among the
# 271 non-competition word problems.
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
    """Small set of directly computed, content-only features."""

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
    """Return only the prompt or message content available at routing time."""

    if episode.prompt is not None:
        return episode.prompt
    assert episode.messages is not None
    return "\n".join(message.content for message in episode.messages)


def extract_features(episode: Episode) -> PromptFeatures:
    """Compute simple features without reading an ID, position, or metadata."""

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
    """Return a deliberately coarse score used only by the reference baseline."""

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


# --- Batch budget planner ------------------------------------------------
# A per-family table cannot spend a tier's budget well: a family is either
# wholly upgraded or wholly left alone, so premium stops at 66% of its cap
# with nothing left it can afford whole. Splitting each family into three
# length bands gives 24 groups, small enough to fill the budget much closer.
#
# Costs are estimated, never measured: the official evaluation gives the
# router prompts only. Each group carries a light-cost weight and a cost
# multiplier per model, both measured on the public training split. The
# multipliers cannot come from the token rates the way the reference
# feature-budget baseline derives them -- that yields 6.565x for the think
# model where the observed ratio is 23x, because the think model emits far
# more output tokens than the rates alone suggest.
#
# All arithmetic below is integer. Floats would be a portability hazard: a
# last-bit difference could flip one accept/skip decision and change the
# submission.
_WEIGHT_SCALE = routing_tables.WEIGHT_SCALE  # light credits per item, scaled
_MULT_SCALE = routing_tables.MULT_SCALE  # cost relative to the light model
_LENGTH_BOUNDS = routing_tables.LENGTH_BOUNDS
_GROUP_WEIGHT = routing_tables.GROUP_WEIGHT
_GROUP_COST_MULTIPLIER = routing_tables.GROUP_COST_MULTIPLIER
_UPGRADE_ORDER = routing_tables.UPGRADE_ORDER

# Fraction of each tier's budget the plan aims to reach. The gap to 100% is
# the margin for cost drift between the training split and the evaluation
# set, which is real: the same choices cost 1.213x the all-light baseline on
# train and 1.318x on dev. Balanced gets the widest margin because it is the
# tier whose estimate drifts most; premium stops well below its target
# anyway, having run out of upgrades it can afford.
_TIER_TARGET_USAGE = {
    "fast": Decimal("0.85"),
    "balanced": Decimal("0.80"),
    "premium": Decimal("0.85"),
}

# No tier buys the think model. Its cost cannot be estimated from a group
# summary: output length is heavy-tailed, with a median of 1,571 tokens and a
# maximum of 130,504 -- a single such prompt costs 3.4 credits, a fifth of the
# premium budget for the public dev split. Even inside the one family that
# looked stable, commonsense multiple choice, the longest think answer runs 17
# times its own 75th percentile.
#
# Restricting think to that family and pricing it at the 75th percentile still
# failed: across sixteen held-out halves of the training split, balanced
# reached 99% of budget against an estimate of 84%. Raising the percentile did
# not help, because it changed which groups were picked and overran further.
# Since exceeding a budget scores the whole tier zero, and the think upgrades
# on offer were worth about 0.002 of final score, the trade is not worth
# taking.
# 이 상수는 E-safe 기준선 라우터 전용이며 제출 경로가 아니다. E-safe는
# routing_tables 그룹 단위 전부-아니면-전무 승격이라 think를 감당할 입자도가
# 없어 6a6ae45에서 전 등급 제외·동결했다(premium 예산의 50.2%만 사용).
# 제출 경로의 정책은 our_router._TIER_ALLOWED_MODELS다.
_TIER_ALLOWS_THINK = {"fast": False, "balanced": False, "premium": False}


def group_key(features: PromptFeatures) -> Optional[Tuple[str, int]]:
    """Return the (family, length band) group, or None if unrecognised."""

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
    """Pick a model per prompt, spending the tier budget across the batch.

    Groups are upgraded whole or not at all, in a fixed order, so the result
    depends on how many prompts fall in each group and never on the order
    they arrive in or the ids they carry.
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

    # Each entry names the model a group must already hold, so a group that
    # skipped one step cannot jump to the next: cost is always charged from
    # the model actually in place.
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
    """Create one complete v1 submission for a single tier."""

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
    # Keep the generator and the public v1 parser on the same strict path.
    return parse_submission(submission_to_dict(submission))


def write_submission_atomic(path: Path, submission: Submission) -> None:
    """Write one result without leaving a valid-looking partial JSON file."""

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
