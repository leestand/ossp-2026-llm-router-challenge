# SPDX-FileCopyrightText: Copyright 2026 tonydabin
# SPDX-License-Identifier: Apache-2.0

"""1회성 유틸리티: 이미 학습된 버킷분류 artifact(10분위)에서 릿지 계수·
tier_safety_ratios 등은 전부 재사용하고, cost_bucket_boundaries/heads만
다른 버킷 수(5, 8)로 다시 계산해 새 artifact를 만든다.

버킷 수는 bootstrap 안전계수 탐색(가장 느린 부분)에 전혀 영향을 주지 않으므로
(안전계수는 릿지 log-cost 예측만 사용) 5/8분위마다 몇 시간짜리 재학습을 반복할
필요가 없다 -- 릿지 fit + 버킷 head fit만 다시 하면 수 초 내 끝난다.

실행 (PowerShell, 저장소 루트에서):
  $env:PYTHONPATH = "src"
  .venv\\Scripts\\python.exe notes\\analysis\\patch_bucket_count.py \
    --base build/our-router/bucket-experiment/10buckets/artifact.json \
    --n-buckets 5 \
    --output build/our-router/bucket-experiment/5buckets/artifact.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "notes" / "analysis"))
import train_our_router as tor  # noqa: E402

from ossp_router import our_router  # noqa: E402
from ossp_router.protocol import MODEL_IDS, load_bundled_policy, load_input, load_outcomes  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--n-buckets", type=int, required=True, choices=(5, 8, 10))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train" / "inputs-base.json")
    parser.add_argument("--outcomes", type=Path, default=ROOT / "data" / "train" / "outcomes.json")
    args = parser.parse_args()

    tor._require_numpy()
    import numpy as np

    base = json.load(open(args.base, encoding="utf-8"))
    alpha = float(base["training_summary"]["ridge_alpha"])
    hash_bins = int(base["hash_bins"])

    policy = load_bundled_policy()
    inputs = load_input(args.input)
    outcomes = load_outcomes(args.outcomes)
    matrix, targets = tor._training_matrix(inputs, outcomes, policy, hash_bins)

    mean = np.asarray(base["feature_mean"], dtype=np.float64)
    scale = np.asarray(base["feature_scale"], dtype=np.float64)
    standardized = (matrix - mean) / scale

    model_count = len(MODEL_IDS)
    bucket_boundaries = {}
    bucket_heads = {}
    for index, model_id in enumerate(MODEL_IDS):
        log_cost_column = model_count + index
        boundaries, heads = tor._fit_cost_buckets(
            standardized, targets[:, log_cost_column],
            n_buckets=args.n_buckets, alpha=alpha,
        )
        bucket_boundaries[model_id] = boundaries
        bucket_heads[model_id] = heads

    patched = dict(base)
    patched["cost_prediction_mode"] = "bucket_classification"
    patched["cost_bucket_boundaries"] = {
        model_id: [float(v) for v in bucket_boundaries[model_id]] for model_id in MODEL_IDS
    }
    patched["cost_bucket_heads"] = {
        model_id: [
            {"intercept": h.intercept, "coefficients": list(h.coefficients)}
            for h in bucket_heads[model_id]
        ]
        for model_id in MODEL_IDS
    }
    patched["cost_bucket_quantile"] = dict(
        base.get("cost_bucket_quantile") or {model_id: tor.QUANTILE_TAU[model_id] for model_id in MODEL_IDS}
    )
    patched["training_summary"] = dict(base["training_summary"])
    patched["training_summary"]["cost_buckets"] = args.n_buckets
    patched["training_summary"]["cost_bucket_patch_source"] = str(args.base)

    # 왕복 파싱으로 유효성 확인
    our_router.parse_artifact(patched)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(patched, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    print(f"OK: {args.n_buckets}분위 artifact 생성: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
