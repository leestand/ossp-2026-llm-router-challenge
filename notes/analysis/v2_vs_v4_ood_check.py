"""v2(OOD 탐지 없음) vs v4(3-layer OOD) -- 같은 45개 샘플 비교.

synthetic_ood_check.py 에서 이미 만든 25개 합성 샘플(카테고리 1,2,3,4,5)과
20개 dev 정상 대조군을 그대로 재사용한다(새 샘플 없음). v2에는 "OOD로
잡는다"는 개념이 없으므로, 대신 heuristic.py(v2, 읽기 전용) 의 실제
classify_main_type/group_key/plan_models 를 그대로 호출해서 각 샘플이 어느
그룹으로 배정되고 tier별로 어떤 모델을 받는지를 본다.

plan_models()는 배치 전체의 예산에 의존하는 함수라 단일 항목만 넣으면
현실과 다른 결과가 나온다. 그래서 실제 dev 880건 배치 뒤에 45개 샘플을
그대로 이어붙여서 heuristic.plan_models()를 한 번 호출하고, 마지막 45개
결과만 뽑아 쓴다 -- v2 코드를 수정하지 않고 실제 배치 조건 그대로 호출하는
방식이다.

사용법:
    PYTHONPATH=src python3 notes/analysis/v2_vs_v4_ood_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import synthetic_ood_check as s  # noqa: E402  (샘플 재사용, 수정하지 않는다)

from ossp_router import heuristic  # noqa: E402  (v2, 읽기 전용)
from ossp_router.protocol import Episode, load_bundled_policy, load_input  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
POLICY = load_bundled_policy()
TIERS = ("fast", "balanced", "premium")


def all_samples():
    """카테고리 1,2,3,4,5(각 튜플 리스트) + 6(negative_control()) 을 이름 붙여 합친다."""

    items = []
    for label, cat in (
        ("1", s.CATEGORY_1),
        ("2", s.CATEGORY_2),
        ("3", s.CATEGORY_3),
        ("4", s.CATEGORY_4),
        ("5", s.CATEGORY_5),
    ):
        for name, text in cat:
            items.append((label, name, text))
    for name, text in s.negative_control():
        items.append(("6", name, text))
    return items


def main():
    samples = all_samples()
    print(f"합성 샘플 {len(samples)}개 로드 (카테고리 1~6, synthetic_ood_check.py 재사용)")

    dev_inputs = load_input(ROOT / "data" / "materialized" / "dev" / "inputs.json")
    dev_features = [heuristic.extract_features(ep) for ep in dev_inputs.episodes]

    synthetic_features = []
    for _label, name, text in samples:
        episode = Episode(episode_id=f"synth-{name}", prompt=text)
        synthetic_features.append(heuristic.extract_features(episode))

    batch = dev_features + synthetic_features  # 실제 dev 배치 + 합성 샘플
    n_dev = len(dev_features)

    models_by_tier = {}
    for tier in TIERS:
        chosen = heuristic.plan_models(batch, POLICY, tier)
        models_by_tier[tier] = chosen[n_dev:]  # 합성 샘플 구간만

    print(f"\n{'카테고리':<4}{'이름':<26}{'main_type':<18}{'group_key':<24}"
          f"{'fast':<12}{'balanced':<12}{'premium':<12}")
    print("-" * 108)
    rows = []
    for idx, ((label, name, text), features) in enumerate(zip(samples, synthetic_features)):
        key = heuristic.group_key(features)
        m_fast = models_by_tier["fast"][idx]
        m_bal = models_by_tier["balanced"][idx]
        m_prem = models_by_tier["premium"][idx]
        rows.append(
            dict(
                label=label, name=name, main_type=features.main_type,
                group_key=key, fast=m_fast, balanced=m_bal, premium=m_prem,
            )
        )
        print(
            f"{label:<4}{name:<26}{features.main_type:<18}{str(key):<24}"
            f"{m_fast:<12}{m_bal:<12}{m_prem:<12}"
        )
    return rows


if __name__ == "__main__":
    main()
