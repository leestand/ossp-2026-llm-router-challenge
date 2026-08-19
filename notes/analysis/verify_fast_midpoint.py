# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""1회성 검증: fast_safety_only.py가 찾은 중간 안전계수(0.846667)를 실제
   outcomes로 즉시 채점한다 (전체 재학습 완료를 기다리지 않기 위함).

   balanced/premium은 backup artifact의 기존 안전계수를 그대로 사용하고
   (건드리지 않음), fast만 select_models(safety_ratio=0.846667)로 직접
   선택해 Submission을 구성한다.

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\verify_fast_midpoint.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notes" / "analysis"))
import train_our_router  # noqa: E402

from ossp_router import our_router  # noqa: E402
from ossp_router.protocol import (  # noqa: E402
    TIERS,
    Decision,
    Submission,
    load_bundled_policy,
    load_input,
    load_outcomes,
)
from ossp_router.scoring import score_submissions  # noqa: E402

ARTIFACT_PATH = ROOT / "build" / "our-router" / "backup-before-fast-safety-first" / "artifact.json"
FAST_SAFETY_RATIO = 0.846667


def fast_submission(inputs, policy, artifact) -> Submission:
    scores, costs = [], []
    for episode in inputs.episodes:
        s, c = our_router.predict_episode(episode, artifact)
        scores.append(s)
        costs.append(c)
    selected, _ratio = our_router.select_models(
        scores, costs,
        budget_multiplier=float(policy.tiers["fast"].budget_multiplier),
        safety_ratio=FAST_SAFETY_RATIO,
    )
    return Submission(
        schema_version=inputs.schema_version,
        challenge_id=inputs.challenge_id,
        policy_id=policy.policy_id,
        split=inputs.split,
        tier="fast",
        decisions=tuple(
            Decision(ep.episode_id, m) for ep, m in zip(inputs.episodes, selected)
        ),
    )


def check_split(name, input_path, outcomes_path, policy, artifact):
    inputs = load_input(input_path)
    outcomes = load_outcomes(outcomes_path)
    outcomes_f = train_our_router._filter_outcomes_to_inputs(inputs, outcomes)

    submissions = []
    for tier in TIERS:
        if tier == "fast":
            submissions.append(fast_submission(inputs, policy, artifact))
        else:
            submissions.append(our_router.make_submission(inputs, policy, artifact, tier).submission)

    report = score_submissions(inputs, outcomes_f, submissions, policy)
    print(f"=== {name} ===")
    print(f"  final_score = {report['final_score']}")
    for tier in TIERS:
        t = report["tiers"][tier]
        print(
            f"  {tier:<9} budget_ratio={t['budget_ratio']:<18} near_budget={t['near_budget']!s:<6} "
            f"budget_passed={t['budget_passed']!s:<6} tier_score={t['tier_score']:<18} "
            f"model_counts={t['model_counts']}"
        )
    print()
    return report


def main() -> int:
    policy = load_bundled_policy()
    artifact = our_router.load_artifact(ARTIFACT_PATH)
    print(f"fast_safety_ratio(실험값) = {FAST_SAFETY_RATIO}")
    print(f"balanced/premium은 backup artifact의 기존 값 그대로 사용: {artifact.tier_safety_ratios}\n")

    check_split(
        "Train", ROOT / "data" / "train" / "inputs-base.json", ROOT / "data" / "train" / "outcomes.json",
        policy, artifact,
    )
    check_split(
        "Dev", ROOT / "data" / "dev" / "inputs-base.json", ROOT / "data" / "dev" / "outcomes.json",
        policy, artifact,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
