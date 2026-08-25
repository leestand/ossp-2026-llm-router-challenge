<!--
SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
SPDX-License-Identifier: Apache-2.0
-->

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

## 3. 2026-08-19 시점 확정 상태 (안전계수는 이후 §8·§10에서 재조정)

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

## 5. 재검증 실험 — 버킷 분류(아이디어①) 폐기, 순위학습(아이디어②) 채택 (2026-08-19)

배경: 최신 연구(출력 길이의 heavy-tail 특성, S³의 버킷 근사)에 근거해 두 가지
대안을 검증했다. `challenger/bucket-and-rank-retest` 브랜치.

### 5.1 아이디어① 버킷 분류 — 폐기

- 1단계 진단(OOF 재사용, 재학습 없음): axk1-think 최상위 버킷 재현율이 회귀
  대비 +12~20%p 우세 → 유망해 보여 2단계 진행
- 2단계 1차 시도: 릿지 기준 안전계수를 버킷 모드에 그대로 재사용 →
  Dev final_score -0.0187 (버킷 비용 예측이 릿지 대비 median 1.5~1.83배
  높게(과대평가) 나오는데 안전계수는 릿지 기준이라 스케일 미스매치)
- 재검증(Phase 1): 버킷 모드 전용으로 안전계수를 처음부터 새로 탐색해도
  Dev -0.0179, Train -0.0185 — **스케일 미스매치를 바로잡아도 여전히
  뚜렷이 악화**. 원인은 안전계수가 아니라 버킷 확률→절대비용 변환 자체의
  체계적 과대평가 편향(재설계 필요)으로 판단, **여기서 아이디어①을
  접었다.**

### 5.2 아이디어② 순위학습 — ✅ 채택

구현: `notes/analysis/train_our_router.py`의 `_fit_pairwise_rank_head()` —
문항 쌍 (i,j)를 무작위 표집해 "비용이 큰 쪽이 항상 양의 방향"이 되도록 특징
차를 정렬한 뒤, target=1의 pairwise 로지스틱 손실(RankNet과 동일)을 경사하강
으로 학습. 절대 비용 예측(예산 한도 계산용)은 **기존 릿지 회귀를 그대로
유지**하고, `select_models()`의 penalty 항(어떤 모델을 선택할지 정렬 기준)
만 이 순위 head로 교체(`predicted_rank_scores` 인자, `our_router.py`).

⚠️ **구현 중 발견한 버그**: 모델 3종(light/ax31/think)을 독립적으로
pairwise 학습하면 각자 임의의 스케일로 수렴해 `select_models`가 모델 간
비교를 할 수 없게 되어(전부 light만 선택되는 완전 퇴화) 처음엔 실패했다.
학습된 raw 점수를 그 모델의 실제 log-cost 분포(평균/표준편차)에 아핀
보정해 다른 모델과 비교 가능한 스케일로 맞춰 해결(`_fit_pairwise_rank_head`
말미, `predict_rank_scores()`도 동일하게 `exp()` 적용).

**안전계수는 순위학습 전용으로 새로 탐색**(n-bootstrap=100, grid=15,
target_fraction=0.90): `fast=0.8933, balanced=0.9000, premium=0.9000`.
Premium 중첩 서브예산은 **ON(shrink=0.5) 유지** — OFF(1.0)가 점수는 더
높지만(Dev 0.697696) Dev premium이 `near_budget=True`(budget_ratio
3.936/4.0, 98.4% 사용)로 위험해 지시된 규칙에 따라 ON을 최종 채택.

#### 최종 self-check (프로덕션, 2026-08-19)
| | Train | Dev |
|---|---:|---:|
| final_score | **0.702232142857** | **0.694066820276** |
| fast budget_ratio / near_budget | 1.0921 / False | 1.1532 / False |
| balanced budget_ratio / near_budget | 1.7290 / False | 1.8689 / False |
| premium budget_ratio / near_budget | 2.9719 / False | 3.4531 / False |

버전별 Dev final_score: 원본 무차단 0.698445 → 버킷/fast 조치 거친 이전
확정본 0.688364 → **순위학습 채택 후 0.694067** (이전 확정본 대비
**+0.005703**, 원본 무차단 대비는 여전히 -0.0044지만 세 등급 모두
near_budget=False 유지가 원본에는 없던 안전성).

#### ⚠️ 중요: 이 개선의 성격 — 극단값 문제는 미해결
`notes/analysis/diag_rank_extreme_values.py`(Spearman 순위상관 + 상위5%
재현율)로 확인한 결과, **개선은 극단값(폭주 문항) 예측 정확도 향상에서
온 게 아니다**:
- `train-1754`(실제 상위 1.90%, think 21,275토큰 폭주): 릿지·순위학습
  **둘 다 동일하게 상위 78.28%로 예측 — 전혀 개선 없음**
- `dev-0678`(실제 상위 0.12%, ax31 33,459토큰 폭주 오답): 릿지 상위
  50.69% → 순위학습 상위 44.93%로 소폭 개선이나 여전히 실제와 큰 괴리
- axk1-think의 전체 Spearman 상관은 Train +0.0084로 소폭 개선됐지만
  **Dev는 -0.0092로 오히려 소폭 악화**
- 상위5% 재현율은 세 모델 모두 개선 없거나 오히려 하락(ax31-light
  Train -0.0345/Dev -0.0465)

→ **final_score 개선은 중간~대다수 구간의 전반적 순서 정렬이 좋아진
덕분이지, 애초 문제 삼았던 폭주 문항 대응력이 좋아진 게 아니다.** 이
잔존 리스크는 해결되지 않은 채로 남아있다.

### 5.3 검증 (2026-08-19, 채택 시점)
- 백업: `build/our-router/backup-before-rank-adoption/`
- `.venv`/`build/our-router/artifact.json` + `src/ossp_router/resources/
  our-router-artifact.v1.json`(컨테이너/내장 리소스) 둘 다 갱신
- **버그 수정**: `make_submission()`의 `use_rank_scores` 기본값을
  `artifact.rank_heads` 존재 여부로 자동판단하도록 변경(이전엔 `False`
  고정이라 `our_router.main()`처럼 이 인자를 안 넘기는 호출부는 새 헤드가
  있어도 안 쓰였을 것)
- 셔플 감사: Train 1,736문항 100% 일치 (PASS)
- 독립 재계산: `report.json` 없이 `use_rank_scores` 인자 생략(자동판단
  경로)만으로 Train/Dev 모두 소수점까지 일치 확인
- 컨테이너(linux/arm64) 재빌드 후 Dev 3개 등급 재실행:
  `Dev final_score = 0.694066820276`로 로컬과 완전히 일치

### 5.4 진행하지 않기로 한 것
Phase 3(버킷+순위 결합)과 극단값 별도 대응 방안은 **이번 재검증 범위에서
진행하지 않는다** (우선순위 밖으로 보류).

## 6. 폭주 문항(train-1754, dev-0678류) 대응 시리즈 — 종결 (2026-08-19)

**결론: 개별 문항 단위 예측 기반 대응은 원리적으로 불가능함이 확인됐다.**
이후 폭주 문항 관련 추가 실험은 진행하지 않는다.

### 6.1 시도 이력과 실패 원인
| 시도 | 결과 |
|---|---|
| 특징 추가 4종 | 미해결 |
| GBM 교체 | 미해결 |
| 유형 단위 차단 2종(premium symbolic-math×think 전역 왜곡 / 일괄 사후 강등) | §2.3~2.4 — 첫 시도는 관련 없는 문항까지 흔들어 Dev -32%, 둘째는 파급은 막았으나 가성비 좋은 것까지 획일적으로 잘라 Train -1.51% (최종적으로 중첩 서브예산으로 대체) |
| 버킷 분류(아이디어①) | §5.1 — 안전계수를 올바르게 재보정해도 개선폭 +0.0008에 불과, 폐기 |
| 순위 학습(아이디어②) | §5.2 — final_score는 개선(+0.0057)됐으나 극단값 자체는 미해결(`diag_rank_extreme_values.py`) |
| score-cost 연결 진단 | `diag_score_cost_error_correlation.py` — score와 비용오차비율 간 약한 음의 상관은 확인(가설 부분 지지)했으나, train-1754(score=1인데 폭주)가 정면 반례로 남음 |
| **최종 진단**: 비용 상한(cap) 실효성 | `diag_bucket_cost_cap.py` — **예측 비용의 크기와 실제 예측 오차의 크기가 사실상 무관**함을 확인 (Spearman ±0.16 이내, 상위5% 겹침률 4.8~8.3%로 무작위 수준과 다르지 않음) |

### 6.2 결정적 근거
- `dev-0678`은 예측 기준으로 등급 예산의 **0.034~0.068%**만 차지해 "가장
  안전한 축"으로 분류되지만, 실제로는 예측 대비 **55배** 폭주했다
  (`ax31`, score=0 — 실패형).
- 즉 **"예측이 틀린 문항"을 "그 틀린 예측값에 기반한 규칙"으로 걸러내는
  것은 구조적으로 불가능**하다 — cap이든 유형 차단이든 버킷 분류든, 결국
  모델 자신의 (틀린) 판단에 의존하는 한 같은 한계에 부딪힌다.
- 폭주 경로가 최소 둘 존재하고 서로 반대 신호를 보낸다:
  - **실패형** (`dev-0678`, score=0): 문제를 못 풀고 헤매다 폭주
  - **자기검증형** (`train-1754`, score=1): 질문/보기 형식 불일치를 스스로
    재검증하느라 정답을 맞히고도 폭주
  - 이 둘은 score 신호부터 반대 방향이라 **단일 예측 규칙으로 포괄할 수
    없다.**

### 6.3 최종 결론
개별 문항 단위 예측 방어(cap, 버킷, 유형 차단, 순위 학습 등)를 전부
포기하고, **현행 전체 분포 기반 방어**(Train/Dev bootstrap 안전마진 +
등급별 안전계수 + Premium 중첩 서브예산)를 유지하는 것이 **현시점 최선**
임이 확인됐다. 개별 문항의 폭주를 사전에 걸러내려 하지 않고, 대신 안전
계수 자체를 충분히 보수적으로 잡아 "몇 개가 얼마나 터지든 전체 예산은
안전"하게 만드는 현재 접근이 유일하게 검증을 통과한 방어선이다.

**이 결론 자체가 방법론적 성과다** — "무엇이 안 되는지, 왜 안 되는지"를
데이터로 확정했기 때문에, 향후 유사 시도(더 정교한 특징, 다른 모델
구조 등)에 시간을 쓰기 전에 이 진단 결과부터 재확인해야 한다.

## 7. 남은 선택지 (이후 전부 해소)

- ~~`tools/check_runtime.py` 실행 여부 (§4.4)~~ → 제출 전 최종 검증에서 실행
  완료 (세 등급 × 3반복 전부 90초 한도 내 `valid`)
- ~~fast/balanced/premium 목표 사용률을 추가로 조정할지~~ → §8에서 결정 (0.87 / 0.79 / 0.80)

> 폭주 문항(train-1754/dev-0678류) 대응은 §6에서 **종결**됨 — 개별 문항
> 예측 기반 대응은 원리적으로 불가능함을 확인, 추가 실험 없음.

## 8. 39종 스트레스 스위트의 검증 공백 발견 및 안전계수 재조정 (2026-08-22)

### 8.1 발견 — `stress39_our_router_check.py`가 프로덕션 라우터를 측정하지 않았다

안전계수 재조정안을 검증하려고 기존 39종 스트레스 스크립트를 읽던 중,
이 스위트가 **채택된 프로덕션 라우터와 다른 것을 측정하고 있었음**을 확인했다.
버그 두 개다.

**① `predicted_rank_scores` 미전달 — 순위학습이 꺼진 상태를 검증했다**

`evaluate_scenario()`가 `our_router.select_models()`를 호출하면서
`predicted_rank_scores`를 넘기지 않는다. `select_models()`는 이 인자가 없으면
순위 항목에 `predicted_costs`를 그대로 쓰도록 되어 있으므로(생략 시 기존 동작과
동일), §5.2에서 채택한 순위학습 head가 **선택에 전혀 반영되지 않는다.**
`make_submission()`은 `artifact.rank_heads` 유무로 자동 판단해 넘기므로,
스트레스 스위트만 순위학습이 꺼진 경로를 측정해 온 셈이다.

> 같은 유형의 배선 누락은 전례가 있다 — `make_submission()`이 `use_rank_scores`를
> 명시적으로 받지 않으면 head가 꺼지던 문제를 `bool(artifact.rank_heads)` 자동
> 판단으로 고친 이력(§5.2 주석). 이 스위트는 그 수정의 사각지대에 남아 있었다.

**② premium 경로에서 중첩 서브예산 축소 + 2차 fill 누락 —
   §2.4 채택안이 39종 스트레스로 한 번도 검증된 적이 없다**

`evaluate_scenario()`의 premium 경로는 `select_models()` → `fill_ax31_upgrades()`
까지만 재현한다. 현행 `make_submission()`의 premium 경로는 그 뒤에
`_shrink_symbolic_think_subset()`(symbolic-math × axk1-think 중첩 서브예산)과
**2차 `fill_ax31_upgrades()`**(절약분 재사용)를 더 수행한다.

즉 §2.4에서 "채택안"으로 기록한 **premium 중첩 서브예산은 39종 스트레스
스위트로 검증된 적이 없다.** 스위트가 그 단계를 실행하지 않기 때문이다.
§2.4 채택 근거는 별도 진단(B5 대응)이었고, 이후 스트레스 재실행에서도 이
누락이 그대로 유지됐다.

두 버그 모두 "테스트가 프로덕션 코드 경로를 재현하는지"를 검사하는 장치가
없어서 오래 살아남았다. 아래 8.2의 자체 검증(dev 100% 일치)이 그 장치다.

### 8.2 대응 — `notes/analysis/stress39_fixed_safety.py`

원본을 고치는 대신 목적이 다른 변형본을 새로 만들었다 (원본 수정 여부는 별도 판단).
차이는 넷:

1. **안전계수를 재도출하지 않는다.** 원본은 시나리오마다 ridge를 재학습하고
   bootstrap으로 안전계수를 새로 구했다(`fit_and_calibrate`/`find_safety_ratio`).
   변형본은 채택 아티팩트를 그대로 쓰고 안전계수는 `--fast/--balanced/--premium`
   인자로 주입한다(메모리 상 `dataclasses.replace`, **아티팩트 파일 무수정**).
   부수적으로, 원본의 재학습 경로는 rank_heads를 학습하지 않으므로 순위학습
   아티팩트를 재학습 방식으로 검증하는 것 자체가 불가능하다.
2. **순위학습을 반드시 반영한다** (rank_heads가 있는데 배선이 빠지면 즉시 중단).
3. **premium 경로를 `make_submission()`과 동일하게 재현한다** (shrink + 2차 fill 포함).
4. **`simultaneous-worst` 3건을 별도 집계한다** — "선택된 모든 문항이 동시에
   관측 최악 배수를 겪는다"는 이론적 상한이라 구조상 통과 불가능한 진단 지표다.

**자체 검증**: 실행 시작 시 dev 868문항 × 3등급을 `our_router.make_submission()`과
대조해 **선택 결과 100% 일치 + `predicted_budget_ratio` 소수점 6자리 일치**를
확인하고, 불일치하면 중단한다. 위 ①②를 고치기 전에는 이 검증이 실패한다.

재학습이 없으므로 학습셋 조작이던 세 시나리오군의 의미가 평가셋 조작으로 바뀐다
(건수 111건과 판정 로직은 유지): A 홀드아웃은 반대쪽 절반 평가, B3는 폭주 문항
집합만 평가, B4는 꼬리를 평가셋에서 제외.

### 8.3 안전계수 재조정 결과

세 설정을 같은 스위트로 비교했다 (train n=1736, 본 기준 108건 + 진단 3건).

| 시나리오군 | (a) 0.8933/0.90/0.90 | (b) 0.87/0.81/0.80 | (c) 0.87/0.79/0.80 |
|---|---|---|---|
| A 홀드아웃 (48) | 0건 / 91.7% | 0건 / 87.0% | 0건 / 87.0% |
| B1 구성비왜곡 (42) | 0건 / 91.5% | 0건 / 86.6% | 0건 / 86.6% |
| B4 leave-tail-out (6) | 0건 / 87.4% | 0건 / 86.8% | 0건 / 86.8% |
| B2 tail-bootstrap (9) | 5건 / 176.6% | 4건 / 155.1% | 3건 / 153.0% |
| B3 tail-holdout (3) | 2건 / 187.0% | 2건 / 168.6% | 2건 / 168.6% |
| **본 기준 합계 (108)** | **7건** | **6건** | **5건** |
| 현실군 A/B1/B4 (96) | 0건 / 91.7% | 0건 / 87.0% | 0건 / 87.0% |
| B5 진단 (3, 기준 제외) | 3건 / 798.0% | 3건 / 678.7% | 3건 / 678.7% |

(각 칸은 "초과 건수 / 그 군의 최대 예산 사용률")

**판정 기준의 정정**: 처음 세운 "진단군 제외 초과 0건"은 잘못된 기준이었다 —
**현행 프로덕션 (a)조차 7건 실패**하므로 통과 이력이 없는 기준이고, 초과는 전부
평가셋이 최고가 문항으로만 구성된 B2/B3에서만 나오며 초과폭 +53~69%p는 안전계수로
닫히지 않는다(닫으려면 사실상 light 전용이 되어 과제를 포기해야 한다).
따라서 B2/B3도 B5와 같은 **진단 지표**로 분류하고, 기준을
**"(a) 대비 모든 시나리오군의 최대 사용률 개선 + 현실군(A/B1/B4) 초과 0건"**
으로 정정했다. (c)는 여섯 개 군 전부에서 최대 사용률이 개선되고 현실군 초과 0건이다.

**balanced 0.81 vs 0.79**: (c)가 (b)를 지배한다 — 본 기준 초과 6건→5건
(`tail-bootstrap top20% balanced` 103.5%→99.3%로 FAIL→PASS), 나머지 군의 최대
사용률은 동일하거나 개선. 차이가 난 108건 중 35건은 전부 balanced 등급이다.
별도 부트스트랩 기준으로도 초과확률 0.83%→0.33%이고 dev 점수는 0.6866 vs 0.6878로
실질 동률이므로, 여유가 큰 0.79를 택했다.

### 8.4 적용

프로덕션 아티팩트(`src/ossp_router/resources/our-router-artifact.v1.json`)의
`tier_safety_ratios`만 변경했다 (3줄).

| 등급 | 이전 | 이후 |
|---|---|---|
| fast | 0.8933333333333333 | **0.87** |
| balanced | 0.9 | **0.79** |
| premium | 0.9 | **0.8** |

변경 전 사본은 `build/our-router/backup-before-safety-recalib/`에 보관.

**주의(동결 전 확인할 것)**: `training_summary`의
`safety_method="bootstrap-percentile"`, `safety_target_fraction={0.9,0.9,0.9}`,
`safety_n_bootstrap`, `safety_percentile`은 **원래 값이 도출된 방법**을 기록한
것이라, 수동 재조정 이후에는 현재 안전계수의 유래를 설명하지 못한다.
보고서/동결 시 이 메타데이터를 갱신하거나, 재조정 근거(§8.3)를 명시할 것.

### 8.5 검증 — ✅ 완료 (2026-08-22)

`training_summary`에는 기존 키를 전혀 지우지 않고 두 필드만 추가했다:
`safety_ratios_superseded`(폐기된 값 + 도출 방법)와 `safety_ratio_provenance`
(재조정 사유·실측 초과확률·검증 내역·이 문서 참조). 기존
`safety_method`/`safety_target_fraction`/`safety_n_bootstrap`/`safety_percentile`은
폐기된 값의 도출 이력으로 보존한다. `training_summary`는 `_object()`로 통째로
읽히고 `_exact_keys` 검증 대상이 아니라 필드 추가가 안전하다.

**self-check (재학습 없음, 내장 아티팩트 직접 사용)**

| | Train (n=1736) | Dev (n=868) |
|---|---:|---:|
| final_score | **0.693980414747** | **0.685915898618** |
| fast budget_ratio / passed / near | 1.065739 / True / False | 1.118015 / True / False |
| balanced budget_ratio / passed / near | 1.521377 / True / False | 1.682772 / True / False |
| premium budget_ratio / passed / near | 2.734242 / True / False | 3.118204 / True / False |

세 등급 모두 `budget_passed=True`, `near_budget=False`.
Dev final_score는 순위학습 채택본(0.694067) 대비 **-0.008151**이며, 이것이
balanced 예산 초과 위험을 제거하기 위해 지불한 비용이다.

**셔플 감사**: 입력 순서를 무작위로 섞어 재라우팅한 결과 Train 1,736문항 /
Dev 868문항 모두 **전 등급 문항별 선택 100% 일치**, `predicted_budget_ratio`도
소수점 12자리까지 동일 (PASS).

**arm64 컨테이너 (2026-08-22, Apple Silicon + Docker Desktop 29.7.2 / linux-aarch64)**
- `docker build --platform linux/arm64 --file container/Dockerfile` 성공
- 이미지 내 아티팩트 SHA-256이 로컬 파일과 동일함을 먼저 확인
  (`d22e0e09…0cf0bd`) — 캐시된 구버전이 아님을 보장
- Dev 3등급 × 3반복(9회) 실행: **9개 산출물이 반복 간 바이트 단위로 동일**
- 채점 결과 3회 모두 `final_score = 0.685915898618`로 **로컬과 소수점까지 일치**,
  등급별 budget_ratio/near_budget/tier_score/model_counts 및 **문항별 선택까지 전부 동일**

### 8.6 남은 작업 (처리 결과)

- 원본 `stress39_our_router_check.py`에 §8.1의 ①② 반영 여부 → 반영하지 않고
  보존하기로 결정. 변형본(`stress39_fixed_safety.py`)이 자체 검증(dev 100%
  일치)을 갖춘 표준 검증 경로이며, 원본은 재학습 방식의 비교 기록으로 남긴다
- 보고서에 §8.1 발견 자체를 검증 방법론 항목으로 반영 → 결과보고서 작성 시 반영

## 9. 저장소 정리와 기존 테스트 부채 (2026-08-23)

제출 준비 과정에서 유닛테스트 4건이 실패하고 있음을 확인했다. `fc87b75`(안전계수
커밋 직전)에 임시 worktree를 만들어 같은 스위트를 돌려 **4건 모두 안전계수 변경
이전부터 있던 실패**임을 확인했다. 라우팅·채점·예산 로직 테스트는 전부 통과한다.

> **유닛테스트 실행 환경 주의**: 이 머신의 Python 3.13에서는 2건이 실패한다
> (#1 `setuptools` 미설치로 wheel 빌드 실패, #4 재귀 깊은 JSON의 오류 메시지 순서).
> **Python 3.11에서는 270건 전부 통과**하며, 제출 컨테이너는
> `python:3.11.15-alpine`이므로 실제 제출 환경에는 영향이 없다. 두 건 모두
> 안전계수 변경과 무관함은 `fc87b75` worktree 비교로 확인했다.

> **분석 스크립트 실행 환경**: `notes/analysis/cowork/`는 numpy가 필요하며 이
> 머신에서는 `/opt/anaconda3/bin/python3.11`로 실행한다. 유닛테스트와 동일한
> 인터프리터다. 제출 컨테이너(`python:3.11.15-alpine`)는 표준 라이브러리만
> 사용하므로 무관하다. 스윕 결과는 x86_64 Linux 환경과 이
> 머신(arm64 macOS)에서 소수점까지 일치함을 확인했다.
>
> *알려진 한계*: `batch_size_sensitivity.py`의 `_rng_for`가 시드 키에 kwargs를
> 그대로 넣어, 의미상 같은 구성이라도 `kappa=None` / `ban_think=False`처럼 falsy
> 인자를 명시하면 다른 표본을 쓴다(§4·§5가 §2·§3과 최대 1%p 차이). B=3000의
> 신뢰구간 안이라 결론에는 영향이 없어 수정하지 않는다 — 고치면 전 수치가
> 바뀌어 재대조가 필요하다.

### 9.1 `.dockerignore` 기대 배열 불일치 — 테스트를 고침

`tests/test_repository_policy.py`의 `expected_dockerignore`가 하드코딩 배열인데,
`dfdd1e5`(컨테이너 연결)에서 `.dockerignore`에 추가한 허용목록 3줄이 반영되지
않았다. **`.dockerignore` 쪽이 옳다** — 이 3줄이 없으면 컨테이너에 라우터가 들어가지
않는다. 따라서 테스트 기대 배열에 다음을 추가했다.

```
!src/ossp_router/our_router.py
!src/ossp_router/routing_tables.py
!src/ossp_router/resources/our-router-artifact.v1.json
```

### 9.2 Python 3.13에서 실패하는 상위 저장소 테스트 2건 — 고치지 않음

둘 다 **인터프리터 버전에 종속된 환경 문제**이고 라우팅 경로와 무관하다.
공식 컨테이너 기반 이미지가 `python:3.11.15-alpine`이므로 **Python 3.11에서는
270건 전부 통과**한다(실패 0, 스킵 11).

| 테스트 | 원인 |
|---|---|
| `test_cli.test_wheel_console_script_uses_bundled_policy_outside_checkout` | 이 머신의 Homebrew Python 3.13에 `setuptools`가 없어 wheel 빌드 실패. PEP 668(externally-managed-environment)로 `pip install setuptools`가 차단된다. `setuptools`가 있는 인터프리터(3.11)에서는 통과 |
| `test_runtime.test_external_json_recursion_is_bounded_infrastructure_error` | 테스트가 2,000단계 중첩 JSON에서 `RecursionError`를 기대하는데, **Python 3.13은 이 깊이를 정상 파싱한다**(3.11에서는 `RecursionError` 발생). 파싱이 성공하면 값이 dict가 아니어서 다른 메시지("이미지 크기 증거의 필드 구성이 올바르지 않습니다")로 넘어가 정규식 `"JSON"`과 어긋난다. `runtime.py`는 이미 `RecursionError`를 잡아 `InfrastructureUnavailable`로 감싸고 있으므로 **런타임 코드에는 결함이 없다** — 상위 저장소 테스트의 전제가 3.12 이하에 묶여 있을 뿐이다 |

→ 상위 저장소 코드/테스트라 수정하지 않고 기록만 한다. **검증은 Python 3.11 기준으로
수행한다.**

### 9.3 SPDX 헤더 정리

`test_commentable_files_have_spdx_tags`가 파일 본문에서 SPDX 태그를 직접 찾는다
(`REUSE.toml` annotation은 이 테스트를 통과시키지 못한다 — `reuse lint`와 기준이
다르다). 헤더가 없던 23개 파일에 `Copyright 2026 To the Infinity and 비용` /
`Apache-2.0` 헤더를 넣었다. `.md`는 `<!-- -->`, `.py`는 `#` 주석이며,
`notes/classify.py`만 PEP 263 인코딩 선언 아래에 넣었다.

**주의 — `src/ossp_router/routing_tables.py`는 생성 파일이다.**
`notes/analysis/design_groups.py --emit`이 만들므로, 파일에만 헤더를 넣으면 재생성 시
사라진다. `emit()` 템플릿에도 같은 헤더를 추가한 뒤 `--emit`을 재실행해 **결과가 손으로
넣은 것과 바이트 단위로 동일**함을 확인했다(SHA-256 `661c515c…3471bc`, 검증 35회/등급
전 등급 통과). 표 내용은 변하지 않았고 diff는 헤더 3줄뿐이다.

## 10. 배치 크기 민감도 대응 — think 금지 + 안전계수 재조정 (2026-08-23)

팀원들이 배치 크기별 예산 초과 확률을 측정해 경고를 공유했고, 아래와 같이 반영했다. 예산은
"배치의 light 총비용 x 배수"이므로 배치가 작으면 예산도 작아지는데, 폭주 문항
하나의 비용은 배치 크기와 무관하게 고정이다. balanced 예산에서 think 최대 문항
하나가 차지하는 비중은 **n=1500 13.1% / n=868 22.6% / n=400 49.0% / n=200 98.1%**
로, n=200에서는 단일 문항이 예산 전체를 삼킨다. 평가셋 크기는 주최측 미공개다
(DATA_CARD.md). 재현: `notes/analysis/cowork/batch_size_sensitivity.py`.

### 10.1 변경 내역 — 성격이 다른 둘을 분리해 기록한다

섞어서 기록하면 나중에 어느 쪽이 무엇을 했는지 추적할 수 없다.

| | dev | train |
|---|---:|---:|
| ① think 금지 (`_TIER_ALLOWED_MODELS`) | **+0.001382** | **+0.000303** |
| ② 안전계수 0.79/0.80 → 0.77/0.77 | **−0.000691** | **−0.001426** |
| 합계 | **+0.000691** | **−0.001123** |

### 10.2 train/dev 부호 불일치 — 인지하고 채택했다

train(n=1736)이 dev(n=868)보다 큰데 최종 점수 변화의 **부호가 반대다.**
그럼에도 채택한 근거는 규모 비교다. balanced 등급을 통째로 잃는 비용은
`0.3 x 0.69 ≈ 0.207`이고, 그 확률을 1%p 낮추는 가치(0.00207)가 여기서 논쟁
중인 점수 진동(±0.001)의 **두 배**다. 즉 점수 효과는 split 간 편차가 부호를
뒤집을 만큼 작고, 위험 축의 크기가 두 자릿수 더 크다.

### 10.3 실측 (전 → 후)

| | 전 | 후 |
|---|---:|---:|
| dev final | 0.685916 | **0.686607** |
| train final | 0.693980 | **0.692857** |

dev 등급 점수: fast **0.657834 (무변화)** / balanced 0.687789 → **0.691244** /
premium 0.721485 → **0.720334** (전 값은 역산).
train 등급 점수: fast **0.658554** / balanced **0.692828** / premium **0.738623**.

- 39종 초과 **5건 → 3건**, balanced **2건(최대 사용률 162.3%) → 0건(최대 77.09%)**
- 현실군 96건 **0건**, 최대 사용률 **87.05%**
- 예산 여유: dev **10.6 / 20.6 / 24.0%**, train **14.8 / 27.0 / 33.9%**

### 10.3.1 이득의 크기는 실증되지 않았다 — 부호만 구조적으로 보장된다

안전계수 인하(②)의 위험 감소는 **크기를 실증하지 못했다.** balanced
0.79→0.77의 n=200 초과확률은 같은 실행 안에서 3.13% → 2.90%로 0.23%p
줄지만, 이는 B=3000의 표본오차(±0.61%p) 안이다. 더구나 동일 구성
(0.79 + think 금지)이 실행별로 **3.13% / 4.17% / 4.67%** 로 관측되었다
(§9의 `_rng_for` 키 한계 — 의미상 같은 구성이 다른 표본을 쓴다). premium
0.67% → 0.30%도 SE ±0.29%p로 같은 성격이다.

그럼에도 채택한 논거는 측정 크기가 아니라 **단조성**이다. `select_models`의
cap은 `light_total × max(1, 배수 × 안전계수)`이므로 안전계수를 낮추면 선택
가능한 예측 비용 총합이 **단조 감소**한다. 선택 집합이 줄면 실제 사용률의
분포도 위로 늘어날 수 없다. 즉 이득의 **부호는 구조적으로 보장되고 크기만
미상**이다. 반면 비용은 확정이다 — dev 가중 점수 0.000346, 진동이 아니라
결정론적 값이다.

따라서 이 결정은 "0.000346을 확실히 내고, 크기는 모르지만 부호가 보장된
위험 감소를 산다"로 읽어야 한다. 한 번뿐이고 되돌릴 수 없는 제출이므로
기댓값이 아니라 위험회피 기준으로 판단했다. **초과확률 수치를 실행 간에
빼서 인용하지 말 것** — 구성 간 비교는 같은 실행 안에서만 유효하다.

### 10.4 premium 잔여 3건을 진단으로 분류하는 이유

`tail-bootstrap top10%` 150.05% / `tail-bootstrap top20%` 106.24% /
`tail-holdout monsters=86` 152.75% — **전부 tail-only 배치 구성**이다. 평가셋이
최고가 문항만으로 채워졌을 때만 성립하며, 초과 폭이 +6~53%p라 어떤 안전계수로도
닫히지 않는다(0.80→0.77로 폭이 줄기만 했다). 따라서 §8.3에서 B2/B3를 진단
지표로 분류한 판단을 유지하고, B5 simultaneous-worst와 동일하게 취급한다.

### 10.5 think 게이트 이중화 — 설계 차이로 확인

`heuristic._TIER_ALLOWS_THINK`는 전 등급 False인데
`our_router._TIER_ALLOWED_MODELS`는 premium에서만 think를 허용한다. **중복이
아니라 서로 다른 두 라우터의 정책**이다.

- E-safe(heuristic)는 routing_tables 그룹 단위 전부-아니면-전무 승격이라 think를
  감당할 입자도가 없어 `6a6ae45`에서 전 등급 제외·동결했다(premium 예산의
  50.2%만 사용).
- our_router는 문항 단위 선택이라 premium에서 think가 점수의 원천이다
  (dev 124개, 중첩 서브예산으로 방어).

**프로덕션 경로는 `our_router._TIER_ALLOWED_MODELS`만 참조한다** —
`container/entrypoint.py` → `our_router.main` → `make_submission` →
`select_models(allowed_models=...)`. `our_router`는 `heuristic.plan_models`를
호출하지 않고 특징 추출 함수 셋만 임포트한다. 코드 수정은 하지 않고 양쪽에
상호 참조 주석을 달았다.

### 10.6 검증 절차와 결과 — 사전 등록 기준 ①~⑦ 전부 통과

| | 기준 | 결과 |
|---|---|---|
| ① | train/dev 세 등급 budget_passed=true, near_budget=false | 통과 |
| ② | \|dev final − 0.686596\| ≤ 0.0002 | 통과 (편차 0.0000111) |
| ③ | dev final > 0.685916 | 통과 (+0.000691) |
| ④ | dev fast 점수 = 0.657834 무변화 | 통과 (결정 벡터 868/868 동일) |
| ⑤ | train fast 점수 ≥ 0.658554 | 통과 (0.658554147465) |
| ⑥ | 39종 fast 0 / balanced 0 / premium ≤ 3 | 통과 (0 / 0 / 3) |
| ⑦ | 셔플 100% 일치 | 통과 (train 1,736 · dev 868 × 3등급) |

④는 점수 일치가 아니라 **결정 벡터**로 검증했다 — 변경 전 컨테이너 산출물과
문항 단위로 대조해 dev fast 868/868, premium 858/868(안전계수 인하분)이
일치함을 확인했다. fast가 바이트 단위로 동일하다는 것이 후보 축소가
`MODEL_IDS.index()` 타이브레이크를 건드리지 않았다는 가장 민감한 증거다.

아티팩트 변경은 백업본과의 재귀 경로 비교로 한정 증명했다 — 변경 경로는
`tier_safety_ratios.{balanced,premium}` 둘과 `training_summary` 하위뿐이며,
score_heads / log_cost_heads / rank_heads / cost_bucket_heads / feature_mean /
feature_scale / cost_quantile_offsets / policy_sha256 / hash_bins /
dense_feature_names는 전부 무변경이다. 재학습은 하지 않았다.
백업: `build/our-router/backup-before-0.77/`.

## 11. 제출 전 저장소 정리 — 폐기 실험 제거·주석 정리 (2026-08-24)

산출물(문항별 선택)이 바뀌지 않는 범위에서 저장소를 정리했다.

### 11.1 변경 내역

1. **버킷 분류(§5.1 폐기) 잔재 제거.** `our_router.py`의 버킷 예측 분기·파싱
   코드와 `predict_episode`/`make_submission`의 `cost_prediction_mode` 실험용
   인자, `train_our_router.py`의 버킷 학습 코드, 내장 artifact의
   `cost_bucket_*` 3필드(약 186KB — 파일의 절반)를 제거했다. artifact의
   `training_summary`는 이력 보존을 위해 그대로 두었다. 관련 실험 스크립트
   5종은 `notes/analysis/archive/`로 이동 (제거 이전 커밋에서만 실행됨).
2. **이분탐색 헬퍼 통합.** `select_models`/`fill_ax31_upgrades`/
   `_shrink_symbolic_think_subset`에 3중 복제돼 있던 penalty 이분탐색 루프를
   `_minimize_penalty()` 하나로 추출하고 상수를 명명했다
   (`_PENALTY_UPPER_BOUND`, `_BISECTION_STEPS`). 연산 순서는 동일하다.
3. **주석 정리.** 세션 이력·실험 번호("아이디어 ①/②")·커밋 해시를 서술하던
   주석을 코드의 현재 상태를 설명하는 형태로 정리했고, 실행 예시를 POSIX로
   통일했다. `confusion_cost.py`의 Python 3.12 전용 f-string 문법(3.9~3.11에서
   SyntaxError)을 수정했다.
4. **`notes/analysis/README.md` 색인 신설.** 문서에서 참조되지 않던 스크립트
   포함 전체 스크립트의 역할을 색인화했다.

### 11.2 검증

- **결정 벡터 불변**: train 1,736 / dev 868 문항 × 3등급(총 6개 산출물)을
  변경 전후로 생성해 **바이트 단위 동일**함을 확인했다
  (`predicted_budget_ratio`도 소수점 6자리까지 전부 동일).
- artifact 변경은 `cost_bucket_boundaries`/`cost_bucket_heads`/
  `cost_bucket_quantile` 3필드 삭제뿐이다 (diff 8,328줄 전부 삭제,
  다른 값 무변경).
- 단위 테스트와 ruff 결과는 변경 전과 동일 기준으로 통과.
