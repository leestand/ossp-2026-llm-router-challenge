# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0
"""등급별 안전계수 스윕 — 점수와 실제 초과 확률의 트레이드오프.

bootstrap_with_baseline_error.py 의 라우터 재현·부트스트랩을 그대로 쓰되,
안전계수를 격자로 바꿔가며 각 지점의 dev 점수 / 실효 사용률 / p95 /
초과 확률을 표로 출력한다. 채택 기준은 "dev 초과 확률 1% 미만 중 가장
높은 안전계수"다.

대상 아티팩트: challenger/rank-learning-adopted 계열

실행:
    저장소 루트에서
    PYTHONPATH=src python3 notes/analysis/cowork/safety_sweep.py

요구: numpy (오프라인 분석 전용)
"""

import importlib.util
import json
from pathlib import Path

import numpy as np

# 형제 모듈에서 라우터 재현부를 가져온다. __main__ 가드 덕분에 import 시
# 검증 루틴은 실행되지 않는다.
_HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location(
    "_boot", _HERE / "bootstrap_with_baseline_error.py"
)
_boot = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_boot)

load, route, art = _boot.load, _boot.route, _boot.art
MULT, W, M, L = _boot.MULT, _boot.W, _boot.M, _boot.L

RNG = np.random.default_rng(0)

GRID = {
    "fast": [0.893333, 0.87, 0.85, 0.83, 0.81, 0.79],
    "balanced": [0.90, 0.87, 0.85, 0.83, 0.81, 0.79, 0.77],
    "premium": [0.90, 0.86, 0.83, 0.80],
}
TARGET_OVERRUN = 0.01  # 채택 기준: dev 초과 확률 1% 미만


def risk(PS, PC, RK, TC, S, sym, tier, safety, n_bootstrap=600):
    """부트스트랩 재표집으로 실제 비용 기준 사용률 분포를 낸다."""
    n = len(PS)
    ratios = []
    for _ in range(n_bootstrap):
        sample = RNG.integers(0, n, n)
        idx = route(PS[sample], PC[sample], RK[sample], sym[sample], tier, safety)
        used = TC[sample][np.arange(n), idx].sum()
        base = TC[sample][:, L].sum()
        ratios.append(used / base / MULT[tier])
    ratios = np.array(ratios)

    idx = route(PS, PC, RK, sym, tier, safety)
    score = S[np.arange(n), idx].sum() / n
    effective = TC[np.arange(n), idx].sum() / TC[:, L].sum() / MULT[tier]
    return score, effective, np.percentile(ratios, 95), float((ratios > 1).mean())


def main():
    _batch, eps, PS, PC, RK, TC, S, sym = _boot.load("dev")
    print(f"dev n={len(eps)} / 현행 안전계수={dict(art.tier_safety_ratios)}\n")

    best = {}
    for tier, grid in GRID.items():
        print(f"=== dev / {tier} ===")
        print(f"{'safety':>8s} {'score':>7s} {'실효사용률':>9s} {'p95':>7s} {'초과확률':>8s}")
        for safety in grid:
            score, effective, p95, overrun = risk(PS, PC, RK, TC, S, sym, tier, safety)
            current = " <= 현행" if abs(safety - art.tier_safety_ratios[tier]) < 1e-5 else ""
            print(
                f"{safety:8.4f} {score:7.4f} {effective * 100:8.1f}% "
                f"{p95 * 100:6.1f}% {overrun * 100:7.2f}%{current}"
            )
            if overrun < TARGET_OVERRUN and tier not in best:
                best[tier] = (safety, score, effective, overrun)
        print()

    print(f"=== 권고값 (dev 초과 확률 {TARGET_OVERRUN:.0%} 미만 중 가장 높은 안전계수) ===")
    final = 0.0
    for tier in ("fast", "balanced", "premium"):
        if tier not in best:
            print(f"  {tier:9s} 기준을 만족하는 지점이 격자 안에 없음")
            continue
        safety, score, effective, overrun = best[tier]
        final += W[tier] * score
        print(
            f"  {tier:9s} safety={safety:.4f}  score={score:.4f}  "
            f"실효={effective * 100:.1f}%  초과확률={overrun * 100:.2f}%"
        )
    print(f"  예상 dev final_score = {final:.6f}")


if __name__ == "__main__":
    main()
