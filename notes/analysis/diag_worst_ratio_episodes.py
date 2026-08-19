# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""1회성 진단: B5 동시 극단값(worst_ratio) 스트레스를 만든 실제 문항 특정.

data/train/inputs-base.json + outcomes.json + build/our-router/artifact.json을
읽어서, 문항별 (실제비용 / 예측비용) 비율을 ax31, axk1-think 모델별로 계산하고
비율 상위 10개씩을 출력한다. 재사용 목적이 아닌 1회성 스크립트이며 기존
our_router.py / train_our_router.py는 전혀 수정하지 않는다.

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\diag_worst_ratio_episodes.py
"""

from __future__ import annotations

from pathlib import Path

from ossp_router import heuristic, our_router
from ossp_router.protocol import load_bundled_policy, load_input, load_outcomes

ROOT = Path(__file__).resolve().parents[2]

TARGET_MODELS = ("ax31", "axk1-think")


def episode_cost(outcome, policy) -> float:
    rates = policy.models[outcome.model_id]
    unit = float(policy.token_unit)
    return (
        float(rates.fixed_cost)
        + outcome.input_tokens * float(rates.input_token_rate) / unit
        + outcome.output_tokens * float(rates.output_token_rate) / unit
    )


def main() -> int:
    policy = load_bundled_policy()
    inputs = load_input(ROOT / "data" / "train" / "inputs-base.json")
    outcomes = load_outcomes(ROOT / "data" / "train" / "outcomes.json")
    artifact = our_router.load_artifact(ROOT / "build" / "our-router" / "artifact.json")

    outcome_index = {(o.episode_id, o.model_id): o for o in outcomes.outcomes}
    text_by_id = {ep.episode_id: heuristic.episode_text(ep) for ep in inputs.episodes}
    type_by_id = {eid: heuristic.classify_main_type(text) for eid, text in text_by_id.items()}

    rows = {model_id: [] for model_id in TARGET_MODELS}
    for episode in inputs.episodes:
        _scores, costs = our_router.predict_episode(episode, artifact)
        for model_id in TARGET_MODELS:
            outcome = outcome_index[(episode.episode_id, model_id)]
            real_cost = episode_cost(outcome, policy)
            predicted_cost = costs[model_id]
            ratio = real_cost / max(1e-12, predicted_cost)
            rows[model_id].append(
                {
                    "episode_id": episode.episode_id,
                    "ratio": ratio,
                    "output_tokens": outcome.output_tokens,
                    "input_tokens": outcome.input_tokens,
                    "num_generations": outcome.num_generations,
                    "predicted_cost": predicted_cost,
                    "real_cost": real_cost,
                    "main_type": type_by_id[episode.episode_id],
                }
            )

    for model_id in TARGET_MODELS:
        ranked = sorted(rows[model_id], key=lambda r: r["ratio"], reverse=True)
        top10 = ranked[:10]
        print(f"=== {model_id}: 실제비용/예측비용 비율 상위 10개 ===")
        for rank, r in enumerate(top10, start=1):
            print(
                f"  {rank:2d}. {r['episode_id']}  ratio={r['ratio']:.3f}  "
                f"real={r['real_cost']:.6f}  pred={r['predicted_cost']:.6f}  "
                f"output_tokens={r['output_tokens']}  input_tokens={r['input_tokens']}  "
                f"num_gen={r['num_generations']}  type={r['main_type']}"
            )
        type_counts = {}
        for r in top10:
            type_counts[r["main_type"]] = type_counts.get(r["main_type"], 0) + 1
        print(f"  -> 유형 분포(상위10): {type_counts}")
        if len(top10) >= 2:
            top1 = top10[0]["ratio"]
            top2 = top10[1]["ratio"]
            tail_min = top10[-1]["ratio"]
            print(
                f"  -> 1위 ratio={top1:.3f}, 2위 ratio={top2:.3f}, 10위 ratio={tail_min:.3f} "
                f"(1위/10위 배율={top1 / max(1e-12, tail_min):.2f}x)"
            )
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
