# our_router.py 챌린저 트랙 진행 기록

> `notes/HANDOFF.md`는 `heuristic.py` 기반 유형/그룹 배낭 라우팅 트랙(단계 0~3, 2026-08-16 동결)을
> 추적하는 별도 문서다. 이 문서는 `src/ossp_router/our_router.py` +
> `notes/analysis/train_our_router.py` (15차원 dense + 릿지 회귀 + 분위수 비용보정 +
> bootstrap 안전마진) 트랙 전용이다.

## 1. 파이프라인 개요

- 학습: `notes/analysis/train_our_router.py` — ridge 회귀(alpha 교차검증) + Stage B+
  분위수 비용보정(OOF 잔차, light τ=0.55/ax31 τ=0.60/think τ=0.65) + 등급별
  bootstrap 안전계수 탐색(grid + 재표집, percentile 기반)
- 런타임: `src/ossp_router/our_router.py` — `predict_episode()`로 점수/비용 예측 →
  `select_models()`(배치 Lagrangian) → `fill_ax31_upgrades()`(premium 한정) →
  `make_submission()`
- 데이터: `data/{train,dev}/inputs-base.json`은 AIME 문항(train 24 / dev 12)이
  라이선스로 제외된 버전(`data/{train,dev}/aime-selection.json` 대조로 확인). 학습
  스크립트의 outcome 검증은 이 부분집합만 요구하도록 완화(`_filter_outcomes_to_inputs`).

## 2. 주요 결정 이력

### 2.1 본실행(2000×61) — 기준선
- `n-bootstrap=2000 --safety-grid-size=61 --target-fraction=0.90`(전 등급 공통)
- 결과: `tier_safety_ratios = {fast: 0.8984, balanced: 0.8934, premium: 0.8893}`
- Dev `final_score = 0.698445`, Train `final_score = 0.707445`
- 문제: Dev fast가 `near_budget=True`(budget_ratio 1.190/1.25), 39종 스트레스
  테스트(B5 동시 극단값)에서 premium이 한도의 약 10배(39.28×)까지 초과 가능함을 확인

### 2.2 원인 진단
- symbolic-math/code-trace 유형이 think 비용을 체계적으로 과소예측(개별 문항의
  풀이 실패 시 토큰 폭주: `train-1754`, `dev-0678` 등)
- premium은 symbolic-math→think 노출이 실질적(승격의 39.8%), fast/balanced는
  이 조합과 무관하거나 노출이 작음

### 2.3 시행착오 (실패한 완화안, 기록용)
1. **전역 비용 왜곡**(symbolic-math의 think 예측비용 ×1000): B5 개선 거의 없음(-1.9%),
   Dev가 실제 예산을 초과해 zero-out(final_score -32%) — **폐기**
2. **일괄 사후 강등**(symbolic-math→think 선택을 전부 ax31로): B5 개선(-45%)했지만
   Train 손실이 1차보다 커짐(-1.51%) — **폐기**

### 2.4 채택안 — premium 중첩 서브예산
- `our_router.py`에 `_shrink_symbolic_think_subset()` 추가: premium에서
  symbolic-math×think로 선택된 문항만 별도 서브예산(현재 총사용×`shrink_factor`)으로
  재선별, order-invariant(셔플 감사로 1,736문항 100% 일치 확인)
- `SYMBOLIC_THINK_SUBBUDGET_SHRINK = 0.5` 채택 (0.4~0.7 스윕 중 손실/개선 효율 최적)
- 절약된 예산은 `fill_ax31_upgrades()` 재호출로 다른 문항의 light→ax31 승격에 재사용

### 2.5 fast tier 안전마진
- `train_our_router.py`에 등급별 `target_fraction` 지원 추가(`--target-fraction-fast/
  -balanced/-premium`), `safety_grid_size`/`n_bootstrap`은 fast 전용 실험 시
  `fast_bootstrap_search_override`로 완전히 격리(balanced/premium 영향 없음 확인)
- `target_fraction*multiplier <= 1.0`이면 bootstrap 탐색이 수학적으로 항상
  최솟값(=light 전용)에 수렴함을 증명 및 실측 확인 → 이 경우 탐색을 생략하고
  이론적 최솟값을 직접 대입하는 최적화 추가
- 0.65/0.70/0.75 스윕: 전부 동일하게 light 전용으로 붕괴(중간 지점 없음)
- **경량 재탐색**(`notes/analysis/fast_safety_only.py`, 릿지 재학습 생략)으로
  [0.8, 0.90] 구간을 촘촘히 탐색해 **진짜 중간 지점 0.846667**을 발견
  (`notes/analysis/verify_fast_midpoint.py`로 실제 outcomes 검증 완료)

## 3. 최종 확정 상태 (2026-08-19)

`build/our-router/artifact.json`:
```
tier_safety_ratios = {
  "fast": 0.846667,
  "balanced": 0.8934426229508197,
  "premium": 0.889344262295082
}
```
(릿지 계수·feature_mean/scale·cost_quantile_offsets 등 이 외 모든 값은 최초
본실행과 완전히 동일 — 안전계수만 변경됐음을 diff로 확인. 근거: `training_summary.
fast_safety_ratio_provenance` 필드.)

`our_router.py`의 `SYMBOLIC_THINK_SUBBUDGET_SHRINK = 0.5`(premium 중첩 서브예산).

### 최종 self-check
| | Train | Dev |
|---|---:|---:|
| final_score | 0.696702 | 0.688364 |
| fast budget_ratio / near_budget | 1.0378 / False | 1.0678 / False |
| balanced budget_ratio / near_budget | 1.7494 / False | 1.8970 / False |
| premium budget_ratio / near_budget | 2.9706 / False | 3.3701 / False |

세 등급 모두 `near_budget=False`, `budget_passed=True`. `report.json`을
`our_router.make_submission()` 순수 재계산으로 독립 검증해 소수점까지 일치 확인.

### 버전별 final_score 비교
| 버전 | Dev | Train |
|---|---:|---:|
| 원본 무차단 (2000×61) | 0.698445 | 0.707445 |
| Premium만 조치 (shrink=0.5) | 0.694124 | 0.703039 |
| **Fast까지 조치 (최종 확정)** | **0.688364** | **0.696702** |

백업: `build/our-router/backup-before-fast-safety-first/`(fast=0.8 하드코딩 시점),
`build/our-router/backup-before-fast-midpoint/`(fast=0.8 확정판, 중간점 패치 직전).

## 4. 컨테이너 검증 — ✅ 완료 (2026-08-19)

### 4.1 정식 연결 작업
- `.dockerignore`에 `src/ossp_router/our_router.py`,
  `src/ossp_router/resources/our-router-artifact.v1.json` 허용목록 등록
  (기존에는 `our_router.py`가 누락되어 있었음 — routing_tables.py 사례와 동일한
  "컨테이너에서 조용히 ImportError" 위험이 실재했음)
- `build/our-router/artifact.json`(최종 확정본)을
  `src/ossp_router/resources/our-router-artifact.v1.json`으로 내장
- `our_router.py`에 `load_bundled_artifact()` 추가, `--artifact` 인자를 선택적으로
  전환(생략 시 내장 리소스 사용) — `load_bundled_policy()`와 동일한 패턴
- `container/entrypoint.py`를 `ossp_router.heuristic.main` →
  `ossp_router.our_router.main`으로 전환 (기존에는 컨테이너가 공식 baseline만
  실행하도록 되어 있었고, `our_router.py`는 전혀 연결되어 있지 않았음)

### 4.2 실행 환경 준비
- 이 머신에 Docker가 전혀 설치되어 있지 않아 winget으로 Docker Desktop 설치,
  WSL2 백엔드 기동, PATH에 `docker-credential-desktop` 경로 누락 문제 해결

### 4.3 빌드 및 검증 결과
- `docker build --pull --platform linux/arm64 --file container/Dockerfile
  --tag our-router:check .` — 성공
- 컨테이너 안에서 Dev 868문항 × 3개 등급(`--input`만 마운트, `--artifact` 생략 →
  내장 리소스 자동 사용) 전부 정상 실행, ImportError 없음
- 컨테이너가 생성한 제출 파일(각 868 decisions)을 실제 outcomes로 채점:
  **`Dev final_score = 0.6883640553`로 로컬 결과와 소수점까지 완전히 일치**
  (티어별 budget_ratio/near_budget/tier_score/model_counts도 전부 동일)

### 4.4 tools/check_runtime.py — 보류 (선택 사항)
- `docs/RUNTIME.md`의 "로컬 검증" 섹션에 따르면 이 도구는 **공식 90초/자원 한도를
  사전 확인하는 로컬 점검 도구**이며, `docs/SUBMISSION.md`에는 이 도구나 그 리포트를
  제출물로 요구하는 언급이 전혀 없음 → **필수 제출 요건이 아님, 참고용**으로 확인됨
- 실행하려면 `data/materialized/{train,dev}/inputs.json`(AIME 24/12건 포함,
  `data/public-data.v1.json`에 SHA-256 고정)이 필요한데, 이는
  `tools/materialize_public_data.py`로 HuggingFace에서 **네트워크로만** 받을 수
  있고 라이선스상 재배포 금지라 파일로 대체 제공 불가 → **보류, 필요 시 재논의**
- `pyarrow==23.0.1`은 이 작업을 위해 설치해뒀음(무해, 그대로 유지)

## 5. 남은 선택지 (미결정)

- `tools/check_runtime.py` 실행 여부 (§4.4)
- symbolic-math×think 서브예산 shrink_factor를 0.5 이외 값으로 조정할지
- fast/balanced/premium 목표 사용률을 추가로 조정할지
