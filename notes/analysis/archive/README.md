<!--
SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
SPDX-License-Identifier: Apache-2.0
-->

# archive — 폐기된 버킷 분류 실험 스크립트

비용 예측을 릿지 회귀 대신 버킷 분류(등빈도 버킷 + softmax 분위수)로 바꾸는
실험은 안전계수를 올바르게 재보정해도 dev/train 모두 뚜렷이 악화되어
폐기되었다 (`notes/OUR_ROUTER_PROGRESS.md` §5.1). 저장소 정리에서 관련 런타임
코드(`our_router.py`의 버킷 분기)와 artifact의 버킷 필드, 학습 스크립트의 버킷
학습 코드를 제거했으므로, 아래 스크립트들은 **제거 이전 커밋에서만 실행된다.**
실험 기록의 재현 근거로만 보존한다.

| 스크립트 | 역할 |
|---|---|
| `diag_bucket_classification.py` | 1단계 진단: OOF 재사용으로 버킷 분류의 재현율 우위 확인 |
| `verify_bucket_approach.py` | 2단계: 버킷 모드 채점 검증 |
| `verify_bucket_stress_refit.py` | 버킷 모드 전용 안전계수 재탐색 검증 |
| `diag_bucket_quantile_calibration.py` | 버킷 확률→절대비용 변환의 과대평가 편향 진단 (폐기 결정 근거) |
| `patch_bucket_count.py` | 버킷 수 변경 artifact 패치 유틸 |
