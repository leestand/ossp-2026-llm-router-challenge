<!--
SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
SPDX-License-Identifier: Apache-2.0
-->

# OSSP 2026 라우터 챌린지 — 데이터 스키마 정리 (Claude Code 인수인계용)

> 저장소 `schemas/*.schema.json`(공식 JSON Schema)을 실제 파일 예시와 함께 정리한 문서.
> HANDOFF.md와 함께 사용. 모든 형식은 `schema_version: 1`로 동결(frozen v1).

---

## 0. 파일 지도 — 무엇이 어디로 흐르는가

```
[입력] data/materialized/{split}/inputs.json   (라우터가 읽는 것)
   │
   ▼  라우터 (heuristic.py 등) — 등급별 1회 실행
[출력] build/.../{tier}.json                   (제출 JSON, 등급당 1개 = 총 3개)
   │
   ▼  self-check가 아래 둘과 결합해 채점
[정답지] data/{split}/outcomes.json            (모델별 score/토큰 — 라우터에겐 비공개)
[요금표] configs/routing-policy.v1.json        (단가·예산배수·가중치)
   │
   ▼
[리포트] build/...-report.json                 (점수·비용·예산 통과 여부)

[제출 메타] submission-ossp-skt.json           (저장소 루트에 커밋하는 6필드 파일)
```

---

## 1. 라우터 입력 — `input.v1.schema.json`

파일: `data/materialized/train/inputs.json` (1,760), `data/materialized/dev/inputs.json` (880)

```json
{
  "schema_version": 1,
  "challenge_id": "ossp-2026-llm-router-challenge",
  "split": "dev",
  "episodes": [
    { "episode_id": "dev-0001", "prompt": "Let n(z) = ..." },
    { "episode_id": "dev-0042", "messages": [
        { "role": "system", "content": "..." },
        { "role": "user",   "content": "..." }
    ]}
  ]
}
```

- 각 episode는 `prompt` **또는** `messages` 중 **정확히 하나만** 가짐 (둘 다 처리해야 함.
  공개 train/dev는 전부 `prompt`형이지만 비공개 평가엔 `messages`형이 올 수 있음)
- `messages`의 role은 system/user/assistant, content는 비어 있지 않은 문자열
- `episode_id`: 최대 128자 불투명 문자열. **모델 선택에 사용 금지** (연결용으로만)
- ⚠️ 공식 평가 입력에는 여기 있는 필드가 전부다 — 유형, 출처, 정답, 비용 등은 없음

## 2. 정답지(outcomes) — `outcome.v1.schema.json`

파일: `data/train/outcomes.json`, `data/dev/outcomes.json` (학습 라벨. 비공개 평가에선 운영자만 보유)

```json
{
  "schema_version": 1,
  "challenge_id": "ossp-2026-llm-router-challenge",
  "split": "train",
  "episodes": [
    {
      "episode_id": "train-0001",
      "models": {
        "ax31-light": { "score": "1",   "num_generations": 2, "input_tokens": 112, "output_tokens": 210 },
        "ax31":       { "score": "0.5", "num_generations": 2, "input_tokens": 110, "output_tokens": 229 },
        "axk1-think": { "score": "1",   "num_generations": 2, "input_tokens": 105, "output_tokens": 1830 }
      }
    }
  ]
}
```

- `score`: **문자열**(0~1의 십진수, 예 "0.5") — 파싱 시 `float()`/`Decimal()` 필요.
  의미 = num_generations회 반복 실행의 평균 정답률
- `input_tokens` ≥ 1, `output_tokens` ≥ 0 (정수). 비용 계산에 그대로 사용
- 세 모델 키(`ax31-light`, `ax31`, `axk1-think`)는 항상 모두 존재

## 3. 제출 JSON (등급당 1개) — `submission.v1.schema.json`

라우터가 만들어야 하는 출력. fast/balanced/premium 각각 별도 파일.

```json
{
  "schema_version": 1,
  "challenge_id": "ossp-2026-llm-router-challenge",
  "policy_id": "ossp-2026-prompt-router-v1",
  "split": "dev",
  "tier": "fast",
  "decisions": [
    { "episode_id": "dev-0001", "model_id": "ax31-light" },
    { "episode_id": "dev-0002", "model_id": "ax31" }
  ]
}
```

- `tier`: `"fast" | "balanced" | "premium"` / `model_id`: 세 모델 ID만 허용
- **모든 입력 episode_id가 정확히 한 번씩** decisions에 있어야 함 (누락·중복 = 실행 오류)
- `policy_id`는 동결 정책의 ID (`ossp-2026-prompt-router-v1`) — 패키지 내장 정책 사용 시 자동
- 직접 만들지 말고 `ossp_router.heuristic.write_submission_atomic()` 재사용 권장

## 4. 비용·채점 정책 — `policy.v1.schema.json` → `configs/routing-policy.v1.json`

```json
{
  "policy_id": "ossp-2026-prompt-router-v1",
  "cost_unit": "credits", "token_unit": 1000000, "context_limit_tokens": 32768,
  "light_model_id": "ax31-light",
  "models": {
    "ax31-light": { "fixed_cost": "0", "input_token_rate": "1",     "output_token_rate": "4" },
    "ax31":       { "fixed_cost": "0", "input_token_rate": "2.127", "output_token_rate": "8.509" },
    "axk1-think": { "fixed_cost": "0", "input_token_rate": "6.565", "output_token_rate": "26.260" }
  },
  "tiers": {
    "fast":     { "budget_multiplier": "1.25", "weight": "0.4" },
    "balanced": { "budget_multiplier": "2.0",  "weight": "0.3" },
    "premium":  { "budget_multiplier": "4.0",  "weight": "0.3" }
  },
  "budget_warning_ratio": "0.95"
}
```

- 문항 비용 = `fixed_cost + input_tokens×input_rate/1e6 + output_tokens×output_rate/1e6`
- 숫자가 전부 **문자열**로 저장됨 — 공식 코드는 `Decimal`로 파싱 (부동소수점 오차 방지).
  자체 계산기를 만들 때도 Decimal 사용 권장
- 수정 금지 파일. 라우터는 패키지 내장 동결본을 기본 사용

## 5. self-check 리포트 (참고 — 우리가 읽는 것)

`self-check --report`가 생성. 최상위: `final_score`(가중 평균), `tiers.{tier}`별로
`quality_score`, `total_cost`, `budget_limit`, `budget_ratio`, **`budget_passed`**,
**`over_budget_zero_applied`**(true면 그 등급 0점), `near_budget`(예산 95% 초과 경고),
`model_counts`(모델별 선택 수). 개발 루프에서 볼 지표는
`final_score` / 등급별 `quality_score` / `budget_ratio` / `near_budget` 4개.

## 6. 제출 메타데이터 — `technical-submission.v1.schema.json` → `submission-ossp-skt.json`

마감 전 저장소 루트에 커밋하는 6필드 파일 (`tools/validate_technical_submission.py`로 검증):

```json
{
  "schema_version": 1,
  "challenge_id": "ossp-2026-llm-router-challenge",
  "repository_url": "https://github.com/팀계정/ossp-2026-llm-router-challenge",
  "commit_sha": "<코드 커밋 40자 SHA — 이미지를 빌드한 그 커밋>",
  "image_digest": "<레지스트리주소/이미지@sha256:64자 다이제스트>",
  "primary_license": "Apache-2.0"
}
```

- `commit_sha`: 이 메타 파일 커밋이 아니라 **이미지를 빌드한 코드 커밋**의 SHA
- `image_digest`: 태그가 아닌 **다이제스트**(@sha256:...) — push 후 확인 가능
- 순서: 코드 커밋 → linux/arm64 이미지 빌드·push → 이 파일 작성·별도 커밋 → 스냅샷 URL 제출

---

## 부록 A. 우리가 만든 보조 데이터 (공식 아님, 동봉 파일)

| 파일 | 형식 |
|---|---|
| `train_labels.json` | `{episode_id: [main_type, sub_type]}` — 1,760건, 규칙 분류기 산출 |
| `dev_labels_fixed.json` | 동일 형식 880건 — 시트 라벨 + 오류 14건 수정 반영 |
| `classify.py` | `classify_main(prompt) -> main_type(str)`, `classify(prompt) -> (main, sub)` |

main_type 8종: `산술·대수 연산`, `응용 수학 문장제`, `코드 실행 예측`, `한글 지문 독해`,
`속성 논리퍼즐`, `상식 객관식(A/B)`, `긴 문맥 위치추적`, `경시 수학(AIME)`
(+ dev에만 `관계 논리퍼즐` 2건 — 무시 가능)

## 부록 B. 구현 시 함정 체크리스트

1. `score`와 정책의 숫자들은 문자열 → Decimal/float 변환 필수
2. episode는 `prompt`형과 `messages`형 둘 다 처리 (`ossp_router.heuristic.episode_text()` 참고)
3. decisions는 전 문항 1회씩 — 하나라도 빠지면 실행 오류 처리
4. 라우터 런타임에는 outcomes가 없음 — outcomes를 읽는 코드는 학습/분석 스크립트에만
5. episode_id·입력 순서·split을 선택 로직에 쓰지 말 것 (재현성 감사 있음: ID/순서 셔플 테스트)
6. 예산은 사후 검증 — 목표 사용률 85~90%로 설계, `near_budget`(95%) 경고 지표 활용
7. 제출 이미지는 표준 라이브러리만으로 동작해야 함 (NumPy 등은 학습 단계에서만 쓰고,
   결과 계수는 JSON 아티팩트로 저장해 라우터가 로드 — hash_regex 베이스라인 방식 참고)
