<!--
SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
SPDX-License-Identifier: Apache-2.0
-->

# notes/analysis — 분석·검증 스크립트 색인

라우터 개발 과정에서 사용한 학습·진단·검증 스크립트 모음이다. 실험의 배경과
결론은 `notes/OUR_ROUTER_PROGRESS.md`(제출 라우터 트랙)와 `notes/HANDOFF.md`
(기준선 트랙)에 기록되어 있으며, 여기서는 각 스크립트의 역할만 정리한다.

실행은 저장소 루트에서 `PYTHONPATH=src python3 notes/analysis/<스크립트>` 형태를
기본으로 한다. `cowork/` 하위는 numpy가 필요하고, 그 외에는 각 파일 docstring에
적힌 의존성을 따른다.

## 학습·상수 생성

| 스크립트 | 역할 |
|---|---|
| `train_our_router.py` | 제출 라우터 학습 (15차원 dense 릿지 + 분위수 비용보정 + bootstrap 안전계수 + pairwise 순위학습 head) → artifact 생성 |
| `design_groups.py` | 기준선 라우터의 (유형×길이) 그룹 설계와 35종 스트레스 검증, `--emit`으로 `src/ossp_router/routing_tables.py` 생성 |
| `emit_constants.py` | 그룹 길이 경계 등 상수를 train에서 산출 |
| `../classify.py` | 규칙 기반 유형 분류기 원본 (heuristic.py로 이식됨) |

## 스트레스·안전계수 검증

| 스크립트 | 역할 |
|---|---|
| `stress39_our_router_check.py` | 39종 train 안정성 스트레스 (시나리오별 재학습 방식) |
| `stress39_fixed_safety.py` | 위의 '안전계수 고정 + 순위학습 반영' 변형본 — 프로덕션 경로를 그대로 재현하며, 시작 시 dev 868문항 대조로 자체 검증 (PROGRESS §8) |
| `stress39_hashregex_check.py` | 동일 스위트의 hash-regex 베이스라인 버전 |
| `bootstrap_hashregex_check.py` | hash-regex에 bootstrap 안전계수를 적용해 보는 비교 실험 |
| `fast_safety_only.py` | 릿지 재학습 없이 fast 안전계수만 [0.8, 0.9] 정밀 재탐색 (PROGRESS §2.5) |
| `verify_fast_midpoint.py` | fast 중간 지점 0.846667의 실제 outcomes 검증 |
| `declare_range.py` | dev 실행 전 예상 범위 사전 선언 (HANDOFF §16.4) |
| `preregistered_ab.py` | symbolic-math L0 유지/제거 A/B 사전등록 실험 (HANDOFF §16.2) |

## 진단 (읽기 전용)

| 스크립트 | 역할 |
|---|---|
| `diag_worst_ratio_episodes.py` | 실제/예측 비용 비율 상위 문항 특정 (train-1754, dev-0678 발견) |
| `diag_b5_outlier_shape.py` | B5(동시 극단값) 스트레스의 꼬리 모양·노출량 진단 |
| `diag_fast_near_budget.py` | dev fast near_budget 원인 유형 분석 |
| `diag_type_quantile_effect.py` | 유형별 분위수 보정 효과 진단 |
| `diag_rank_extreme_values.py` | 순위학습 vs 릿지의 극단값 예측 비교 (Spearman + 상위 5% 재현율, PROGRESS §5.2) |
| `diag_score_cost_error_correlation.py` | score와 비용 오차의 상관 진단 (PROGRESS §6.1) |
| `diag_bucket_cost_cap.py` | 예측 비용 상한(cap) 방어의 실효성 진단 — §6 '개별 문항 예측 방어 불가' 결론의 근거 |
| `confusion_cost.py` | 분류기 오분류의 비용가중 영향 진단 (사전 판정 규칙 동결) |
| `messages_probe.py` | messages형 입력에 대한 분류 견고성 진단 |
| `validate_classifier.py` | 이식된 분류기의 라벨 재현 검증 |
| `type_stats.py` | HANDOFF §3~4 유형별 통계표 재계산 (단계 0 재현) |
| `eval_policy.py` | 유형→모델 고정 정책의 오프라인 평가 (초기 단계) |

## 검증 (제출 라우터 기능 단위)

| 스크립트 | 역할 |
|---|---|
| `verify_nested_subbudget.py` | premium 중첩 서브예산 축소 계수 {0.4~0.7} 스윕 + 셔플 감사 (PROGRESS §2.4) |
| `verify_premium_symbolic_block.py` | premium symbolic-math 차단 로직 적용 후 재검증 |
| `train_only_fast.py` / `train_only_groups.py` | dev 통계 없이 train 내부 반복 분할만으로 승격 대상 재도출 (HANDOFF §16.1) |

## cowork/ — 배치·오차 분해 분석 (numpy 필요)

| 스크립트 | 역할 |
|---|---|
| `batch_size_sensitivity.py` | 배치 크기별 예산 초과 확률 측정 — think 금지 결정의 근거 (PROGRESS §10) |
| `bootstrap_with_baseline_error.py` | 기준선 오차를 포함한 bootstrap 초과확률 추정 (다른 cowork 스크립트의 import 기반) |
| `budget_error_decomposition.py` | 실효 사용률의 기준선/선택분 오차 분해 (ANALYSIS_HANDOFF §1) |
| `oracle_gap_decomposition.py` | 오라클 대비 점수 격차 분해 |
| `safety_sweep.py` | 안전계수 스윕 |
| `score_head_alternatives.py` | score head 대안 (TF-IDF 등) 비교 실험 |

## archive/ — 폐기된 실험

버킷 분류 비용 예측(폐기, PROGRESS §5.1)의 실험 스크립트. 해당 런타임
코드와 artifact 필드는 저장소 정리에서 제거되었으므로, 이 스크립트들은 제거
이전 커밋에서만 실행된다. `archive/README.md` 참조.
