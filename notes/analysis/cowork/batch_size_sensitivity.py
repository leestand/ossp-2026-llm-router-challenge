# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0
"""배치 크기별 예산 초과 확률과 think 금지 효과 측정.

    사용: batch_size_sensitivity.py [반복횟수]   (기본 3000)

배경: 예산은 "배치의 light 총비용 x 배수"로 정의되므로 배치가 작으면 예산도
작아진다. 반면 폭주 문항 하나의 비용은 배치 크기와 무관하게 고정이므로,
작은 배치에서는 단일 문항이 예산 전체를 먹을 수 있다. 비공개 평가셋의
크기는 공개되지 않으므로(DATA_CARD.md), 규모별 민감도를 미리 재둔다.

측정 항목
  1. 단일 문항 최대 비용이 배치 예산에서 차지하는 비중
  2. 안전계수별 x 배치 크기별 초과 확률 (복원/비복원 추출 비교)
  3. 문항당 예측비용 상한(kappa)의 효과
  4. balanced 등급 think 금지의 효과

대상 아티팩트: challenger/rank-learning-adopted 계열

실행:
    저장소 루트에서
    PYTHONPATH=src python3 notes/analysis/cowork/batch_size_sensitivity.py

요구: numpy (오프라인 분석 전용)
"""

import importlib.util
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location(
    "_boot", _HERE / "bootstrap_with_baseline_error.py"
)
_boot = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_boot)

load, route, art = _boot.load, _boot.route, _boot.art
sel_vec, fill_vec, shrink_vec = _boot.sel_vec, _boot.fill_vec, _boot.shrink_vec
_bisect = _boot._bisect
MULT, M, L, A, T = _boot.MULT, _boot.M, _boot.L, _boot.A, _boot.T
FILL, SHRINK = _boot.FILL, _boot.SHRINK

import hashlib
import sys

from ossp_router import our_router as _R

# 프로덕션 등급별 허용 모델을 그대로 읽어 온다. 스크립트에 상수를 복사해 두면
# our_router.py 와 어긋날 수 있으므로 참조로 미러링한다.
TIER_BANS_THINK = {
    tier: "axk1-think" not in _R._TIER_ALLOWED_MODELS[tier] for tier in MULT
}

BATCHES = (200, 400, 868, 1500)
BASE_SEED = 20260823
N_BOOTSTRAP = int(sys.argv[1]) if len(sys.argv) > 1 else 3000


def _rng_for(*key):
    """구성별 결정론적 RNG.

    전역 RNG 를 순차 소비하면 같은 구성이라도 호출 순서에 따라 다른 표본을
    쓰게 되어, 절마다 값이 달라지고 재현 대조가 불가능해진다. 구성 키를
    해시해 시드를 만들면 호출 순서와 무관하게 같은 구성 = 같은 결과가 된다.
    """
    digest = hashlib.sha256(repr((BASE_SEED,) + key).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


def _wilson(hits, total, z=1.96):
    """Wilson 이항 신뢰구간. 초과가 드문 사건이라 정규근사는 부적절하다."""
    if total == 0:
        return 0.0, 0.0
    phat = hits / total
    denom = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denom
    margin = z * ((phat * (1 - phat) / total + z * z / (4 * total * total)) ** 0.5) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)


# --------------------------------------------------------------------------
# 변형 라우터: 문항당 상한(kappa) / think 금지


def _select(PS, PC, RK, mult, safety, *, kappa=None, ban_think=False):
    light_total = PC[:, L].sum()
    cap = light_total * max(1.0, mult * safety)
    big = -1e18

    allowed = None
    if kappa is not None:
        allowed = PC <= kappa * light_total * mult
        allowed[:, L] = True

    def choose(penalty):
        value = PS - penalty * RK / light_total
        if allowed is not None or ban_think:
            value = value.copy()
        if allowed is not None:
            value = np.where(allowed, value, big)
        if ban_think:
            value[:, T] = big
        idx = np.argmax(value, axis=1)
        return idx, PC[np.arange(len(idx)), idx].sum()

    idx, total = _bisect(choose, cap)
    if total > cap:
        idx = np.zeros(len(PS), dtype=int)
    return idx


def route_variant(PS, PC, RK, sym, tier, safety, *, kappa=None, ban_think=None):
    # ban_think 를 명시하지 않으면 프로덕션 설정(_TIER_ALLOWED_MODELS)을 따른다.
    # 명시한 호출(§5의 허용/금지 대조)은 그대로 그 값을 쓴다.
    if ban_think is None:
        ban_think = TIER_BANS_THINK[tier]
    idx = _select(PS, PC, RK, MULT[tier], safety, kappa=kappa, ban_think=ban_think)
    if tier == "premium":
        idx = fill_vec(idx, PS, PC, MULT[tier], FILL)
        idx = shrink_vec(idx, PS, PC, sym, SHRINK)
        idx = fill_vec(idx, PS, PC, MULT[tier], FILL)
    return idx


# --------------------------------------------------------------------------
# 측정


def overrun(data, tier, safety, batch, *, replace=True, with_ci=False, **kw):
    _b, _eps, PS, PC, RK, TC, _S, sym = data
    n = len(PS)
    rng = _rng_for(tier, round(safety, 6), batch, replace, tuple(sorted(kw.items())))
    hits = 0
    for _ in range(N_BOOTSTRAP):
        s = rng.integers(0, n, batch) if replace else rng.choice(n, batch, replace=False)
        idx = route_variant(PS[s], PC[s], RK[s], sym[s], tier, safety, **kw)
        used = TC[s][np.arange(batch), idx].sum()
        base = TC[s][:, L].sum()
        if used / base / MULT[tier] > 1:
            hits += 1
    if with_ci:
        return hits / N_BOOTSTRAP, _wilson(hits, N_BOOTSTRAP)
    return hits / N_BOOTSTRAP


def full_score(data, tier, safety, **kw):
    _b, _eps, PS, PC, RK, TC, S, sym = data
    n = len(PS)
    idx = route_variant(PS, PC, RK, sym, tier, safety, **kw)
    return S[np.arange(n), idx].sum() / n, int((idx == T).sum())


# --------------------------------------------------------------------------


def main():
    data = load("dev")
    _b, _eps, PS, PC, RK, TC, S, sym = data
    n = len(PS)

    print("=== 1. 단일 문항 최대 비용 / 배치 예산 (balanced, 실제 비용) ===")
    per_ep_light = TC[:, L].sum() / n
    for batch in BATCHES:
        budget = per_ep_light * batch * MULT["balanced"]
        print(
            f"  n={batch:5d}  예산≈{budget:7.3f}  "
            f"think 최대 {TC[:, T].max():.3f} = {TC[:, T].max() / budget * 100:6.1f}%"
            f"   ax31 최대 {TC[:, A].max() / budget * 100:5.1f}%"
        )

    print("\n=== 2. balanced 안전계수 x 배치 크기 (복원추출) ===")
    print(f"{'safety':>7s} {'score':>7s} " + "".join(f"{'n=' + str(x):>10s}" for x in BATCHES))
    for safety in (0.81, 0.79, 0.77, 0.75, 0.73):
        score, _ = full_score(data, "balanced", safety)
        row = "".join(f"{overrun(data, 'balanced', safety, b) * 100:9.2f}%" for b in BATCHES)
        mark = " <= 현행" if abs(safety - art.tier_safety_ratios["balanced"]) < 1e-5 else ""
        print(f"{safety:7.4f} {score:7.4f} {row}{mark}")

    print("\n=== 3. 복원추출 vs 비복원추출 (balanced) ===")
    print(f"{'safety':>7s} {'batch':>6s} {'복원':>9s} {'비복원':>9s}")
    for safety in (0.81, 0.79, 0.77):
        for batch in (200, 400, 868):
            with_r = overrun(data, "balanced", safety, batch, replace=True)
            without_r = overrun(data, "balanced", safety, batch, replace=False)
            print(f"{safety:7.4f} {batch:6d} {with_r * 100:8.2f}% {without_r * 100:8.2f}%")

    print("\n=== 4. 문항당 예측비용 상한 kappa (balanced, safety=0.79) ===")
    print("  점수가 kappa 와 무관하게 동일하면, 예측 기준 상한에 걸리는 문항이 없다는 뜻이다")
    print("  (= 폭주 문항을 라우터가 '싼 문항'으로 보고 있어 예측 기반 상한으로는 못 잡는다)")
    print(f"{'kappa':>7s} {'score':>7s} " + "".join(f"{'n=' + str(x):>10s}" for x in (200, 400, 868)))
    for kappa in (None, 0.20, 0.15, 0.10, 0.05):
        score, _ = full_score(data, "balanced", 0.79, kappa=kappa)
        row = "".join(f"{overrun(data, 'balanced', 0.79, b, kappa=kappa) * 100:9.2f}%" for b in (200, 400, 868))
        label = "없음" if kappa is None else f"{kappa:.2f}"
        print(f"{label:>7s} {score:7.4f} {row}")

    print("\n=== 5. balanced think 허용 vs 금지 ===")
    print(f"  (괄호는 95% Wilson 신뢰구간, B={N_BOOTSTRAP})")
    print(f"{'구성':30s} {'score':>7s} {'think':>6s} " + "".join(f"{'n=' + str(x):>21s}" for x in (200, 400, 868)))
    for safety, ban, label in (
        (0.79, False, "현행 0.79 (think 허용)"),
        (0.79, True, "0.79 + think 금지"),
        (0.85, True, "0.85 + think 금지"),
        (0.90, True, "0.90 + think 금지"),
    ):
        score, n_think = full_score(data, "balanced", safety, ban_think=ban)
        cells = []
        for b in (200, 400, 868):
            rate, (lo, hi) = overrun(data, "balanced", safety, b, ban_think=ban, with_ci=True)
            cells.append(f"  {rate * 100:5.2f}% [{lo * 100:4.2f},{hi * 100:5.2f}]")
        print(f"{label:30s} {score:7.4f} {n_think:6d}" + "".join(cells))

    print("\n=== 6. premium 배치 민감도 (참고) ===")
    print(f"{'safety':>7s} {'score':>7s} " + "".join(f"{'n=' + str(x):>10s}" for x in (200, 400, 868)))
    for safety in (0.80, 0.75, 0.70):
        score, _ = full_score(data, "premium", safety)
        row = "".join(f"{overrun(data, 'premium', safety, b) * 100:9.2f}%" for b in (200, 400, 868))
        print(f"{safety:7.4f} {score:7.4f} {row}")

    print("\n=== 7. 최종 구성 3등급 배치 민감도 ===")
    print("  안전계수는 아티팩트 값, 허용 모델은 our_router._TIER_ALLOWED_MODELS 를 그대로 사용")
    print(f"  (괄호는 95% Wilson 신뢰구간, B={N_BOOTSTRAP})")
    print(f"  등급별 think 금지: " + ", ".join(f"{t}={TIER_BANS_THINK[t]}" for t in MULT))
    header = f"{'tier':9s}{'safety':>7s}{'score':>8s}{'think':>7s}"
    print(header + "".join(f"{'n=' + str(x):>22s}" for x in BATCHES))
    for tier in MULT:
        safety = float(art.tier_safety_ratios[tier])
        score, n_think = full_score(data, tier, safety)
        cells = ""
        for b in BATCHES:
            rate, (lo, hi) = overrun(data, tier, safety, b, with_ci=True)
            cells += f"{rate * 100:9.2f}% [{lo * 100:5.2f},{hi * 100:5.2f}]"
        print(f"{tier:9s}{safety:7.4f}{score:8.4f}{n_think:7d}" + cells)


if __name__ == "__main__":
    main()
