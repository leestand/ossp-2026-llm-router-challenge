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


_LIGHT_MODEL = "ax31-light"
_MID_MODEL = "ax31"
_THINK_MODEL = "axk1-think"

# Per-tier routing table, derived on the public training split only.
#
# Upgrades are ranked by (quality gain) / (cost increase) and packed until the
# tier reaches 85% of its budget -- not 100%. The margin is deliberate: the
# same table costs 1.213x the all-light baseline on train but 1.318x on dev,
# because per-family output lengths drift between splits. A table tuned to
# fill the budget on one split overruns it on another, and an overrun scores
# the whole tier zero.
#
# Two families are never upgraded below premium. Long-context tracking scores
# 0.49/0.52/0.55 across the three models while costing the most per item, and
# competition math needs the think model to move at all (0.09 -> 0.82) at
# roughly 1.17 credits per item, which alone would exceed the fast budget.
# Attribute logic puzzles never use the think model: it scores below ax31.
TIER_MODEL_BY_TYPE = {
    "fast": {
        # Only Korean reading fits. It is the best value per credit available
        # within the remaining headroom, and its upgrade cost is the most
        # stable across splits.
        KOREAN_READING: _MID_MODEL,
        COMMONSENSE_MC: _LIGHT_MODEL,
        SYMBOLIC_MATH: _LIGHT_MODEL,
        CODE_TRACE: _LIGHT_MODEL,
        LOGIC_PUZZLE: _LIGHT_MODEL,
        WORD_PROBLEM: _LIGHT_MODEL,
        LONG_CONTEXT: _LIGHT_MODEL,
        COMPETITION_MATH: _LIGHT_MODEL,
    },
    "balanced": {
        KOREAN_READING: _MID_MODEL,
        COMMONSENSE_MC: _MID_MODEL,
        SYMBOLIC_MATH: _MID_MODEL,
        CODE_TRACE: _MID_MODEL,
        LOGIC_PUZZLE: _MID_MODEL,
        WORD_PROBLEM: _MID_MODEL,
        LONG_CONTEXT: _LIGHT_MODEL,
        COMPETITION_MATH: _LIGHT_MODEL,
    },
    "premium": {
        KOREAN_READING: _MID_MODEL,
        # The only think upgrade that fits whole: short prompts keep its cost
        # near 0.035 per item, where code and symbolic math need 0.11 or more.
        COMMONSENSE_MC: _THINK_MODEL,
        SYMBOLIC_MATH: _MID_MODEL,
        CODE_TRACE: _MID_MODEL,
        LOGIC_PUZZLE: _MID_MODEL,
        WORD_PROBLEM: _MID_MODEL,
        LONG_CONTEXT: _MID_MODEL,
        COMPETITION_MATH: _LIGHT_MODEL,
    },
}


def select_model(features: PromptFeatures, tier: str) -> str:
    """Choose a model from the prompt family alone."""

    if tier not in TIERS:
        raise ProtocolError(f"알 수 없는 tier: {tier}")
    # An unrecognised family falls back to the light model so that an
    # unexpected prompt shape can never push a tier over its budget.
    return TIER_MODEL_BY_TYPE[tier].get(features.main_type, _LIGHT_MODEL)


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
_WEIGHT_SCALE = 10 ** 9  # light credits per item, scaled
_MULT_SCALE = 10 ** 6  # cost relative to the light model, scaled

_LENGTH_BOUNDS = {
    'code-trace': (135, 205),
    'commonsense-mc': (158, 189),
    'competition-math': (232, 397),
    'korean-reading': (290, 384),
    'logic-puzzle': (381, 575),
    'long-context': (15689, 62539),
    'symbolic-math': (45, 79),
    'word-problem': (164, 257),
}

_GROUP_WEIGHT = {
    ('code-trace', 0): 818889,
    ('code-trace', 1): 882667,
    ('code-trace', 2): 1009468,
    ('commonsense-mc', 0): 2011179,
    ('commonsense-mc', 1): 2194036,
    ('commonsense-mc', 2): 2433491,
    ('competition-math', 0): 15874500,
    ('competition-math', 1): 29149000,
    ('competition-math', 2): 33373000,
    ('korean-reading', 0): 724607,
    ('korean-reading', 1): 901126,
    ('korean-reading', 2): 784711,
    ('logic-puzzle', 0): 2685298,
    ('logic-puzzle', 1): 3061170,
    ('logic-puzzle', 2): 2243298,
    ('long-context', 0): 7648200,
    ('long-context', 1): 28032000,
    ('long-context', 2): 32983040,
    ('symbolic-math', 0): 2742432,
    ('symbolic-math', 1): 2824719,
    ('symbolic-math', 2): 9454046,
    ('word-problem', 0): 4134857,
    ('word-problem', 1): 5431733,
    ('word-problem', 2): 8186111,
}

# ax31 multipliers are group means. The think multiplier is the group's 75th
# percentile instead: think output length has a heavy tail, so a mean
# understates what a group actually costs on unseen data.
_GROUP_COST_MULTIPLIER = {
    ('code-trace', 0): {'ax31': 2266717},
    ('code-trace', 1): {'ax31': 2742918},
    ('code-trace', 2): {'ax31': 2592828},
    ('commonsense-mc', 0): {'ax31': 1821477, 'axk1-think': 14760962},
    ('commonsense-mc', 1): {'ax31': 1785947, 'axk1-think': 16732394},
    ('commonsense-mc', 2): {'ax31': 1861424, 'axk1-think': 14379117},
    ('competition-math', 0): {'ax31': 1620428},
    ('competition-math', 1): {'ax31': 2113405},
    ('competition-math', 2): {'ax31': 4592442},
    ('korean-reading', 0): {'ax31': 2429080},
    ('korean-reading', 1): {'ax31': 2603683},
    ('korean-reading', 2): {'ax31': 3117993},
    ('logic-puzzle', 0): {'ax31': 3122980},
    ('logic-puzzle', 1): {'ax31': 2427639},
    ('logic-puzzle', 2): {'ax31': 3910399},
    ('long-context', 0): {'ax31': 2113092},
    ('long-context', 1): {'ax31': 2115003},
    ('long-context', 2): {'ax31': 2114345},
    ('symbolic-math', 0): {'ax31': 2169268},
    ('symbolic-math', 1): {'ax31': 2335105},
    ('symbolic-math', 2): {'ax31': 1159891},
    ('word-problem', 0): {'ax31': 2042344},
    ('word-problem', 1): {'ax31': 1944279},
    ('word-problem', 2): {'ax31': 2038227},
}

# Fixed at design time, ordered by quality gain per unit of estimated cost.
# Being a constant is what keeps the plan independent of input order.
_UPGRADE_ORDER = (
    (('korean-reading', 0), 'ax31'),
    (('commonsense-mc', 2), 'ax31'),
    (('symbolic-math', 0), 'ax31'),
    (('commonsense-mc', 1), 'ax31'),
    (('symbolic-math', 2), 'ax31'),
    (('commonsense-mc', 0), 'ax31'),
    (('korean-reading', 1), 'ax31'),
    (('code-trace', 0), 'ax31'),
    (('code-trace', 1), 'ax31'),
    (('korean-reading', 2), 'ax31'),
    (('symbolic-math', 1), 'ax31'),
    (('code-trace', 2), 'ax31'),
    (('logic-puzzle', 2), 'ax31'),
    (('logic-puzzle', 1), 'ax31'),
    (('word-problem', 0), 'ax31'),
    (('logic-puzzle', 0), 'ax31'),
    (('word-problem', 2), 'ax31'),
    (('commonsense-mc', 2), 'axk1-think'),
    (('long-context', 0), 'ax31'),
    (('word-problem', 1), 'ax31'),
    (('commonsense-mc', 1), 'axk1-think'),
    (('commonsense-mc', 0), 'axk1-think'),
    (('long-context', 2), 'ax31'),
    (('competition-math', 0), 'ax31'),
    (('competition-math', 1), 'ax31'),
)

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

# Only premium may buy the think model, and only for the one family whose
# think cost held up out of sample. Everywhere else the estimate proved
# unusable: on held-out halves of the training split, think upgrades ran the
# premium tier to 114% of its budget, which would score the tier zero.
_TIER_ALLOWS_THINK = {"fast": False, "balanced": False, "premium": True}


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

    for key, model_id in _UPGRADE_ORDER:
        if key not in counts:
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
