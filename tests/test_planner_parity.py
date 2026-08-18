# SPDX-FileCopyrightText: Copyright 2026 SK TELECOM CO., LTD.
# SPDX-License-Identifier: Apache-2.0

"""The shipped planner must decide exactly what the design study simulated.

The design study lives in notes/analysis/design_groups.py and is what the
recorded budget-safety results were measured on. If the router and the study
ever drift apart, those results describe a policy nobody runs. This test
re-derives the study's plan from the generated tables and compares decision
vectors prompt by prompt.
"""

from __future__ import annotations

import json
import pathlib
import unittest
from decimal import Decimal

from ossp_router import routing_tables
from ossp_router.heuristic import (
    classify_main_type,
    extract_features,
    group_key,
    make_submission,
    plan_models,
)
from ossp_router.protocol import load_bundled_policy, load_input

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN_INPUTS = ROOT / "data/materialized/train/inputs.json"
TIERS = ("fast", "balanced", "premium")

# Mirrors notes/analysis/design_groups.py:TIER_TARGET.
STUDY_TIER_TARGET = {
    "fast": Decimal("0.85"),
    "balanced": Decimal("0.80"),
    "premium": Decimal("0.85"),
}


def _study_group(text: str):
    """The study's grouping, written independently of heuristic.group_key."""

    main_type = classify_main_type(text)
    bounds = routing_tables.LENGTH_BOUNDS.get(main_type)
    if bounds is None:
        return None
    low, high = bounds
    length = len(text)
    return (main_type, 0 if length <= low else (1 if length <= high else 2))


def _study_plan(groups, policy, tier):
    """The study's knapsack: whole-group upgrades in a fixed order."""

    counts: dict = {}
    for group in groups:
        if group in routing_tables.GROUP_WEIGHT:
            counts[group] = counts.get(group, 0) + 1
    chosen = {group: policy.light_model_id for group in counts}
    scale = routing_tables.MULT_SCALE
    cost = sum(
        routing_tables.GROUP_WEIGHT[group] * scale * count
        for group, count in counts.items()
    )
    cap = int(
        Decimal(cost)
        * policy.tiers[tier].budget_multiplier
        * STUDY_TIER_TARGET[tier]
    )
    multiplier = {group: scale for group in counts}
    for group, previous, target_model in routing_tables.UPGRADE_ORDER:
        if group not in counts or chosen[group] != previous:
            continue
        target = routing_tables.GROUP_COST_MULTIPLIER[group].get(target_model)
        if target is None or target <= multiplier[group]:
            continue
        delta = (
            routing_tables.GROUP_WEIGHT[group]
            * (target - multiplier[group])
            * counts[group]
        )
        if cost + delta <= cap:
            cost += delta
            multiplier[group] = target
            chosen[group] = target_model
    return [chosen.get(group, policy.light_model_id) for group in groups]


class PlannerParityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = load_bundled_policy()
        self.batch = load_input(TRAIN_INPUTS)
        self.texts = [
            episode.prompt
            if episode.prompt is not None
            else "\n".join(m.content for m in episode.messages or ())
            for episode in self.batch.episodes
        ]

    def test_grouping_matches_the_study(self) -> None:
        shipped = [group_key(extract_features(e)) for e in self.batch.episodes]
        study = [_study_group(text) for text in self.texts]
        self.assertEqual(study, shipped)

    def test_decision_vectors_match_the_study_on_every_tier(self) -> None:
        features = [extract_features(e) for e in self.batch.episodes]
        groups = [_study_group(text) for text in self.texts]
        for tier in TIERS:
            with self.subTest(tier=tier):
                self.assertEqual(
                    _study_plan(groups, self.policy, tier),
                    plan_models(features, self.policy, tier),
                )

    def test_submission_matches_the_planner(self) -> None:
        features = [extract_features(e) for e in self.batch.episodes]
        for tier in TIERS:
            with self.subTest(tier=tier):
                self.assertEqual(
                    plan_models(features, self.policy, tier),
                    [
                        decision.model_id
                        for decision in make_submission(
                            self.batch, self.policy, tier
                        ).decisions
                    ],
                )

    def test_tables_were_generated_from_the_committed_training_data(self) -> None:
        # A stale table would describe groups the current data no longer has.
        digest = __import__("hashlib").sha256(TRAIN_INPUTS.read_bytes()).hexdigest()
        self.assertEqual(routing_tables.SOURCE_INPUTS_SHA256, digest)

    def test_tables_match_the_current_classifier(self) -> None:
        # Changing a classification rule moves prompts between groups, so the
        # measured group costs no longer apply until the tables are rebuilt.
        import hashlib
        import inspect
        import re

        from ossp_router import heuristic

        # Mirrors notes/analysis/design_groups.py:classifier_fingerprint.
        parts = [
            inspect.getsource(heuristic.classify_main_type),
            inspect.getsource(heuristic._looks_like_word_problem),
        ]
        for name in dir(heuristic):
            if not name.startswith("_"):
                continue
            value = getattr(heuristic, name)
            if isinstance(value, re.Pattern):
                parts.append(f"{name}={value.pattern}")
        parts.append(f"_LONG_CONTEXT_CHARS={heuristic._LONG_CONTEXT_CHARS}")
        parts.append(f"_ASK_PREFIXES={heuristic._ASK_PREFIXES}")
        fingerprint = hashlib.sha256("".join(parts).encode("utf-8")).hexdigest()
        self.assertEqual(routing_tables.CLASSIFIER_FINGERPRINT, fingerprint)

    def test_every_group_in_the_order_is_priced(self) -> None:
        for group, _previous, model_id in routing_tables.UPGRADE_ORDER:
            with self.subTest(group=group, model=model_id):
                self.assertIn(group, routing_tables.GROUP_WEIGHT)
                self.assertIn(model_id, routing_tables.GROUP_COST_MULTIPLIER[group])


if __name__ == "__main__":
    unittest.main()
