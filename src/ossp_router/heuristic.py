# SPDX-FileCopyrightText: Copyright 2026 SK TELECOM CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""Deliberately weak, prompt-only reference router."""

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

# Content that matches no family rule. Deliberately absent from MAIN_TYPES and
# from the generated tables: with no length bounds, `group_key` returns None,
# so the planner leaves it on the light model and never offers it an upgrade.
# A group whose cost cannot be estimated is a group we must not buy.
UNKNOWN = "unknown"

# Families that carry a price. UNKNOWN is not one of them, by design.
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

# `^` below means the start of a line, not just of the whole prompt, so a
# system message or an earlier turn cannot hide a marker. `$` still means the
# end of the prompt, so this pattern must stay non-MULTILINE.
#
# The one alternative that pairs `^` with `$` keeps whole-prompt anchoring. It
# targets a prompt that is nothing but a short expression, and widening it made
# a competition item leak into symbolic-math on `\nis divided by 1000.` --
# exactly the misclassification direction 17.3 records as a residual risk.
_SYMBOLIC_MATH_MARKERS = re.compile(
    r"\*\*|\bwrt\b|\bSimplify\b|(?:^|\n)Calculate\b|(?:^|\n)Round\b|(?:^|\n)Sort\b|\bin base\b|"
    r"derivative|(?:^|\n)Which is|(?:^|\n)Let [a-z]\(|(?:^|\n)Solve\b|\bprob of\b|"
    r"\bprob of picking\b|common (?:factor|multiple|denominator)|"
    r"(?:^|\n)Suppose -?\d*[a-z]|(?:^|\n)Let [a-z] (?:be|=)|(?:^|\n)Put |(?:^|\n)Is -?\d|(?:^|\n)Does \d|"
    r"(?:^|\n)List the|(?:^|\n)Convert|(?:^|\n)Work out|(?:^|\n)Add |(?:^|\n)Multiply |(?:^|\n)Divide |(?:^|\n)Subtract |"
    r"(?:^|\n)Total of|(?:^|\n)Sum of|(?:^|\n)Product of|(?:^|\n)Evaluate|(?:^|\n)Express|(?:^|\n)Rearrange|(?:^|\n)Collect|"
    r"(?:^|\n)Factoriz|(?:^|\n)What comes next|(?:^|\n)Expand\b|rounded to|(?:^|\n)In base|"
    r"(?:picked|chosen) without replacement|nearest to|"
    r"(?:^|\n)-?\d+(?:\.\d+)?\s*[-+*/]|(?:^|\n)\(+-?\d|"
    r"(?:^|\n)What is (?:the )?(?:-?\d|prob|value of)|"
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


# A prompt this long is a long-context item whatever its closing question looks
# like. On the training split the shortest long-context prompt is 10,042
# characters and the longest prompt of every other family is 1,299, so this
# threshold sits roughly six times clear of both. The closing-question pattern
# alone missed ten items that ask "What is the garden west of?" instead of the
# word order it expects.
_LONG_CONTEXT_CHARS = 8_000

# Prefixes that introduce a question, checked per message rather than against
# the joined text.
_ASK_PREFIXES = ("Question:", "Question.", "Q:", "Q.", "질문:", "문제:")
_ASK_LINE = re.compile(r"(?:^|\n)(?:Question|Q|질문|문제)\s*[:.] ")

# Word problems are recognised positively, so that content matching nothing at
# all becomes UNKNOWN instead of being priced as a word problem. A quantity may
# be spelled out ("three children"), and the question may sit in any message.
_WORD_PROBLEM_ASK = re.compile(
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


def _looks_like_word_problem(body: str, parts: Sequence[str]) -> bool:
    asks = any(part.endswith("?") for part in parts) or bool(
        _WORD_PROBLEM_ASK.search(body)
    )
    return asks and bool(_QUANTITY.search(body))


def classify_main_type(
    text: str, segments: Optional[Sequence[str]] = None
) -> str:
    """Return the prompt family using content-only rules.

    `segments` carries the individual message contents when the episode came in
    messages form. Rules that look at the start or the end of the input are
    applied per message: a system turn prepended by the caller must not be able
    to change the family, and neither must a trailing assistant turn.
    """

    body = text.strip()
    tail = body[-300:]
    parts = tuple(part.strip() for part in segments) if segments else (body,)
    if "def f(" in body and "assert" in body:
        return CODE_TRACE
    hangul = sum("가" <= character <= "힣" for character in body)
    if hangul / max(1, len(body)) > 0.15:
        return KOREAN_READING
    if len(body) >= _LONG_CONTEXT_CHARS or (
        len(body) > 3_000 and _BABILONG_QUESTION.search(tail)
    ):
        return LONG_CONTEXT
    if any(part.startswith(_ASK_PREFIXES) for part in parts) and (
        "\nA." in body and "\nB." in body
    ):
        return COMMONSENSE_MC
    if _ASK_LINE.search(body) and _LOGIC_PUZZLE_BODY.search(body):
        return LOGIC_PUZZLE
    if _SYMBOLIC_MATH_MARKERS.search(body):
        return SYMBOLIC_MATH
    if _COMPETITION_MARKERS.search(body):
        return COMPETITION_MATH
    if _looks_like_word_problem(body, parts):
        return WORD_PROBLEM
    return UNKNOWN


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


def _segments(episode: Episode) -> Tuple[str, ...]:
    """Return the message contents, or the single prompt, at routing time."""

    if episode.prompt is not None:
        return (episode.prompt,)
    assert episode.messages is not None
    return tuple(message.content for message in episode.messages)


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
        main_type=classify_main_type(text, _segments(episode)),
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
