# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""1회성 실험: 릿지 재학습 없이, 이미 확정된 artifact의 score/cost head를
   그대로 재사용해서 fast tier의 안전계수만 [0.8, 0.90] 구간에서 빠르게
   재탐색한다. balanced/premium은 아예 실행하지 않는다.

   train_our_router.py의 릿지 재적합/alpha 선택/분위수 보정 재계산을 전부
   생략하고 predict_episode()로 예측만 재사용하므로 수 분 내 완료되어야
   정상이다. train_our_router.py/our_router.py는 수정하지 않는다.

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\fast_safety_only.py
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notes" / "analysis"))
import train_our_router  # noqa: E402  (bootstrap 탐색 헬퍼 재사용)

from ossp_router import our_router  # noqa: E402
from ossp_router.protocol import load_bundled_policy, load_input  # noqa: E402

ARTIFACT_PATH = ROOT / "build" / "our-router" / "backup-before-fast-safety-first" / "artifact.json"
TRAIN_INPUT_PATH = ROOT / "data" / "train" / "inputs-base.json"

GRID_LOW = 0.8
GRID_HIGH = 0.90
GRID_SIZE = 15
N_BOOTSTRAP = 100
PERCENTILE = 95.0
TARGET_FRACTION = 0.85
SEED = 0


def main() -> int:
    start = time.time()
    policy = load_bundled_policy()
    artifact = our_router.load_artifact(ARTIFACT_PATH)
    inputs = load_input(TRAIN_INPUT_PATH)
    print(f"[진행] artifact/입력 로드 완료: 문항 {len(inputs.episodes)}개 (경과 {time.time() - start:.1f}s)")
    print(f"  참고: 이 artifact의 tier_safety_ratios(원본) = {artifact.tier_safety_ratios}")

    # Train 전체에 대해 예측 score/cost를 한 번만 계산해 캐싱
    pred_scores = []
    pred_costs = []
    for episode in inputs.episodes:
        s, c = our_router.predict_episode(episode, artifact)
        pred_scores.append(s)
        pred_costs.append(c)
    print(f"[진행] 예측 캐싱 완료 (경과 {time.time() - start:.1f}s)")

    multiplier = float(policy.tiers["fast"].budget_multiplier)
    rng = random.Random(SEED)

    print(
        f"[진행] fast 안전계수 탐색 시작: grid=[{GRID_LOW},{GRID_HIGH}] grid_size={GRID_SIZE} "
        f"n_bootstrap={N_BOOTSTRAP} target_fraction={TARGET_FRACTION} (경과 {time.time() - start:.1f}s)"
    )
    safety_ratio = train_our_router._find_bootstrap_safety_ratio(
        pred_scores, pred_costs,
        budget_multiplier=multiplier,
        n_bootstrap=N_BOOTSTRAP,
        pct=PERCENTILE,
        target_fraction=TARGET_FRACTION,
        grid_size=GRID_SIZE,
        rng=rng,
        progress_label="fast",
        grid_low=GRID_LOW,
        grid_high=GRID_HIGH,
    )
    print(f"[진행] 탐색 완료 (경과 {time.time() - start:.1f}s)")

    minimum = GRID_LOW  # 이 실험 범위에서의 최솟값
    print(f"\n=== 결과 ===")
    print(f"채택된 fast 안전계수 = {safety_ratio:.6f}")
    print(f"0.8(=light 전용 최솟값)보다 큰가? {'예' if safety_ratio > minimum + 1e-9 else '아니오 (그리드 끝으로 수렴)'}")

    selected, predicted_ratio = our_router.select_models(
        pred_scores, pred_costs,
        budget_multiplier=multiplier,
        safety_ratio=safety_ratio,
    )
    counts = {"ax31-light": 0, "ax31": 0, "axk1-think": 0}
    for m in selected:
        counts[m] += 1
    print(f"predicted_budget_ratio = {predicted_ratio:.4f} (한도 {multiplier:.4f})")
    print(f"model_counts (Train, 예측 기준) = {counts}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
