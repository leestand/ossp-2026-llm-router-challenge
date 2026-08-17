# 운영진 원본 대비 변경 사항 정리 (E-safe, 동결 커밋 6a6ae45 / 패키징 9ed6057 기준)

> ⚠️ 비공개 backup 저장소 전용. 공개 fork에는 제출 시점 전까지 푸시하지 않는다.
> 이 문서는 upstream(sktelecom 원본) 스캐폴드에서 무엇을, 왜 바꿨는지의 대장이다.
> 사실 검증: `git remote add upstream https://github.com/sktelecom/ossp-2026-llm-router-challenge` 후
> `git diff upstream/main...HEAD --stat -- src/ tests/ .dockerignore` 와 대조할 것.

## 0. 변경 총괄

| 구분 | 파일 | 상태 |
|---|---|---|
| 수정 | `src/ossp_router/heuristic.py` | 라우팅 로직 전면 개조 (아래 §1) |
| 신규 | `src/ossp_router/routing_tables.py` | 생성된 정책 상수 (§2) |
| 수정 | `tests/test_prompt_heuristic.py` | 기대값 테스트를 속성 테스트로 교체 (§3) |
| 신규 | `tests/test_planner_parity.py` | 시뮬레이터↔런타임 동등성 테스트 6종 (§3) |
| 수정 | `.dockerignore` | routing_tables.py 허용목록 등록 (§4) |
| 신규 | `notes/**` | 분석 스크립트·문서 전부 (런타임 미포함) (§5) |
| **불변** | `configs/routing-policy.v1.json`, `schemas/`, `baselines/`, `tools/` | 운영진 원본 그대로 |

## 1. src/ossp_router/heuristic.py — 핵심 개조

원본 스캐폴드에서 **유지**한 것: 입출력 배관 전부 — `episode_text()`(prompt/messages 정규화),
`write_submission_atomic()`(제출 JSON 원자적 쓰기), policy_id·스키마 처리.
이 부분은 운영진 코드와 동작이 같아야 채점 파이프라인과 호환되므로 의도적으로 건드리지 않았다.

**교체·추가**한 것 (시간순):

1. **규칙 기반 유형 분류기 이식** — 프롬프트 내용만으로 8개 유형 판별
   (`classify_main_type` + 정규식 마커: babilong 질문 패턴, 산술 마커, AIME 경시 마커 등).
   train 정확도 99.4%. 근거: 유형별 모델 성능·비용 격차가 커서 유형이 라우팅의 1차 신호.

2. **단계 2: 유형→모델 고정 표** (`TIER_MODEL_BY_TYPE` + `select_model`) — 이후 **삭제됨**.
   단계 3 planner 도입 후 호출되지 않는 채 다른 정책을 선언하는 죽은 코드로 남아
   외부 감사에서 지적받아 제거. 정책 정의는 현재 한 곳(planner + routing_tables)뿐.

3. **단계 3: 배치 배낭 planner** (`plan_models`) — 현재의 핵심 로직.
   - 그룹 = 유형 × 길이 3분위 (경계는 routing_tables.LENGTH_BOUNDS)
   - 배치의 all-light 기준선 추정 → 지갑 = 기준선 × 등급배수 × 목표사용률
     (fast 0.85 / balanced 0.80 / premium 0.85 — train 스트레스 39종 최악값 기준 산출)
   - UPGRADE_ORDER(효율 내림차순)를 따라 **그룹 통째** 승격 → 입력 순서·ID 불변
   - 승격 후보는 `(그룹, 이전 모델, 목표 모델)` 3튜플: 이전 모델이 일치할 때만 적용
     (증분 비용 정합성 — light 기준 차액으로 2단계 승격을 계산하던 버그의 수정 형태)

4. **E-safe**: `_TIER_ALLOWS_THINK` 전 등급 False. think 출력 토큰이 heavy-tail
   (중앙값 ~1.6k vs 최대 130k)이라 그룹 통계로 비용 상한을 보장할 수 없어 전면 제외.
   주석에 실측 근거 명시.

5. **상수 외부화**: 하드코딩돼 있던 정책 숫자를 전부 `routing_tables.py` import로 교체.
   비용 계산은 정수 스케일 연산(부동소수점 비결정성 제거).

## 2. src/ossp_router/routing_tables.py — 신규 (생성 파일)

`notes/analysis/design_groups.py --emit`이 train 데이터에서 생성. 수기 편집 금지.
내용: 길이 경계, 그룹별 light 평균 비용(×10^9), ax31 비용 배수(×10^6),
승격 순서 22항(24그룹 중 표본 부족 2그룹 제외), 원본 데이터·분류기 SHA-256 지문.
JSON이 아닌 .py인 이유: Dockerfile이 src/만 COPY하므로 파이썬 모듈이어야 이미지에 포함.
상세 해설: `notes/README_routing_tables.md`.

## 3. tests/ — 테스트 재설계

- `test_prompt_heuristic.py` **수정**: 원본의 "특정 문항 → 특정 모델" 하드코딩 기대값은
  정책이 바뀔 때마다 깨지는 취약한 테스트라, 정책 불변 속성 테스트로 교체 —
  등급이 오를수록 모델이 약해지지 않는다(단조성), 등급 선택이 유형을 따른다.
  원본의 순서·ID 셔플 불변성, 바이트 결정성 테스트는 유지.
- `test_planner_parity.py` **신규** (6종): 오프라인 시뮬레이터와 런타임의 그룹 배정·
  계획 벡터·제출 파일 일치(train 1,760 × 3등급 100%), 상수의 데이터 SHA 일치,
  분류기 지문 일치(분류 규칙 수정 후 상수 미재생성이면 실패), 승격 순서 가격표 완결성.

## 4. .dockerignore — 패키징 수정 (커밋 9ed6057)

원본은 개별 파일 허용목록 방식. 신규 생성한 routing_tables.py가 목록에 없어
빌드 컨텍스트에서 제외 → 컨테이너에서 전 등급 ImportError로 실행 실패하는 결함을
컨테이너 재검증(§19.2)에서 발견하고 허용목록에 등록. **로컬 테스트·self-check·parity로는
절대 잡히지 않는 유형**이므로, 이후 src/·.dockerignore·container/ 변경 시
컨테이너 재빌드 검증을 필수로 반복한다(HANDOFF §19.3 규칙).

## 5. notes/ — 신규 (전부 런타임 미포함, 이미지에 안 들어감)

- `analysis/design_groups.py`: 상수 공장 + 검증기. 홀드아웃 16분할·구성비 왜곡·tail
  bootstrap 등 스트레스와 동결 판정 기준(목표사용률 × max(r) < 1)을 한 번 실행으로 재현,
  `--emit`으로 routing_tables.py 생성.
- `analysis/` 기타: 유형 통계, 분류기 검증, 정책 평가, train-only 반사실 재도출
  (`train_only_fast.py`, `train_only_groups.py` — dev 오염 감사 대응).
- `HANDOFF.md`(전체 이력·판정 기준·잔존 위험), `SCHEMAS.md`(데이터 규격),
  감사 기록, 유형 라벨 JSON 등.

## 6. 변경하지 않은 것 (명시적 확인)

- `configs/routing-policy.v1.json` — 단가·예산·가중치 동결 파일, 원본 그대로
- `schemas/` — 공식 JSON Schema, 원본 그대로
- `baselines/` — 공식 예시 라우터들, 원본 그대로 (feature_budget.py의 그룹 승격
  패턴과 hash_regex의 아티팩트 저장 패턴을 **참고**했으나 파일 자체는 불변)
- `tools/`, `Dockerfile` — 원본 그대로

## 7. 검증 상태 (이 변경 전체가 통과한 것)

train-only 스트레스 39종/등급(동결 기준 전부 통과), 사전 등록 A/B 실험(A 채택),
비용가중 confusion·messages 합성 진단(예산 실패 없음), 동결 후 공개 dev 1회 확인
(final 0.668181 — 반복 참조된 공개 dev 성능이며 독립 검증 아님), 컨테이너 3등급×3회
PASS·셔플 불변·parity 880/880. 잔존 위험 4건은 HANDOFF §16.5/§17.4/§18.3 참조.