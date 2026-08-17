# routing_tables.py 해설

> ⚠️ 이 문서는 라우팅 전략의 핵심 요약이므로 **비공개 backup 저장소 전용**이다.
> 공개 fork에는 제출 시점 전까지 푸시하지 않는다.

`src/ossp_router/routing_tables.py`는 손으로 쓴 코드가 아니라 **생성된 상수 파일**이다.

```
PYTHONPATH=src python3 notes/analysis/design_groups.py --emit
```

train 1,760문항의 실측 비용·점수 통계를 계산해 이 파일을 찍어낸다. 직접 수정 금지(DO NOT EDIT).
한 줄로 요약하면 **"train 데이터의 경제학 요약본"**이다: 어떤 문항이 싸고(WEIGHT),
업그레이드 요금이 얼마고(MULTIPLIER), 무엇을 먼저 사야 이득인지(ORDER)를 박제한 것.
런타임(heuristic.py)은 이 요금표로 장을 볼 뿐, 스스로 가격을 계산하지 않는다.

## 1. 지문 (provenance)

| 상수 | 의미 |
|---|---|
| `SOURCE_INPUTS_SHA256` | 상수를 계산한 train inputs.json의 SHA-256 |
| `SOURCE_OUTCOMES_SHA256` | train outcomes.json의 SHA-256 |
| `CLASSIFIER_FINGERPRINT` | 유형 분류 규칙(정규식)의 지문 |

분류기를 고치고 상수 재생성을 잊으면 parity 테스트가 이 지문 불일치로 실패한다.
"이 상수가 어느 데이터·코드에서 나왔는가"를 언제든 증명하는 장치.

## 2. LENGTH_BOUNDS — 그룹을 나누는 자

유형별 프롬프트 길이(문자 수)의 train 3분위 경계. 예: `'code-trace': (135, 205)`
→ 135자 이하 L0 / 136~205자 L1 / 205자 초과 L2.

- 경계가 유형별인 이유: 길이 분포가 유형마다 극단적으로 다름
  (`symbolic-math`는 45자면 긴 편, `long-context`는 15,689자가 짧은 편).
- "L0"는 절대 길이가 아니라 **그 유형 안에서 짧은 편**이라는 상대 개념.
- 길이를 쓰는 이유: 런타임에 관측 가능한 유일한 비용 단서라서. 이 덕분에
  "같은 유형이라도 짧은 것만 승격"하는 부분 승격이 가능해진다.

## 3. GROUP_WEIGHT — light 기준 문항당 평균 비용

`값 ÷ 10^9 = credits`. 그 그룹 문항 1개를 light로 처리할 때의 train 실측 평균 비용.

읽는 법 예시:
- `korean-reading L0` = 0.000725 credits (가장 싼 축)
- `competition-math L2` = 0.0334 credits (한글독해 L0의 46배 — light조차 풀이를 길게 씀)
- `long-context L2` = 0.0330 credits (유일하게 **입력** 토큰이 비용을 지배하는 유형)

주의: 길이와 비용이 비례하지 않는다. `korean-reading`은 L2(0.000785)가
L1(0.000901)보다 싸다 — 긴 지문이라고 답이 길어지지 않기 때문.
그래서 weight는 길이 공식이 아니라 **실측**으로 잰다. 길이는 선반 나누기용이지 가격표가 아니다.

## 4. GROUP_COST_MULTIPLIER — 업그레이드 요금표

`값 ÷ 10^6 = 배수`. 그 그룹을 ax31로 올리면 비용이 light의 몇 배가 되는지 (train 실측).
그룹 승격의 추가 비용 = `문항 수 × weight × (배수 − 1)`.

- `commonsense-mc` 1.79~1.86× — 가장 싼 업그레이드 (ax31 출력 길이가 light와 비슷)
- `competition-math L0` 4.20× — 가장 비싼 축
- `symbolic-math L2` 1.16× — 역설적으로 거의 공짜: 어려운 산술에서 light는 오답을
  길게 헤매고 ax31은 간결하게 답해, 단가 차이가 출력 길이 차이로 상쇄됨

**E-safe의 물증**: 모든 항목에 `'ax31'` 가격만 있고 `'axk1-think'` 항목이 없다.
think는 "비싸서 안 사는" 것이 아니라 **가격표에 없어서 살 수 없는** 상품이다.
(근거: think 출력 토큰 중앙값 ~1.6k vs 최대 130k의 heavy-tail — 그룹 통계로
비용 상한을 보장할 수 없음. HANDOFF 참조.)

정수 스케일(10^9, 10^6)을 쓰는 이유: 부동소수점 반올림이 환경마다 달라져
결정이 흔들리는 것을 막는 결정성 장치. 시뮬레이터와 런타임이 같은 정수 연산을 쓴다.

## 5. UPGRADE_ORDER — 쇼핑 리스트 (사다리)

증분 효율(점수 이득 ÷ 추가 비용) **내림차순**으로 정렬된 승격 후보.
형식은 `(그룹, 이전 모델, 목표 모델)` 3튜플 — 이전 모델이 일치할 때만 승격 가능
(단계 건너뛰기 금지 가드). 전부 light→ax31이며 think 단계 없음(E-safe).

### 사다리 하나 + 지갑 셋 메커니즘

planner는 등급별 정책 표를 갖지 않는다. 대신:

1. 배치의 기준선 추정: `baseline = Σ (그룹별 문항 수 × GROUP_WEIGHT)` = 전부 light일 때 비용
2. 등급별 지갑: `cap = baseline × 등급배수 × 목표사용률`

   | 등급 | 계산 | cap | 승격 여윳돈 (cap − baseline) |
   |---|---|---|---|
   | fast | 1.25 × 0.85 | 1.0625 × baseline | baseline의 **6.25%** |
   | balanced | 2.0 × 0.80 | 1.6 × baseline | baseline의 **60%** |
   | premium | 4.0 × 0.85 | 3.4 × baseline | baseline의 **240%** |

3. 세 등급 모두 **같은** UPGRADE_ORDER를 위에서부터 내려가며, 여윳돈으로
   그 그룹 **전체**를 살 수 있으면 승격, 없으면 보류.

fast는 여윳돈 6.25%로 상위 3개(korean-reading L0, commonsense-mc L2,
symbolic-math L0)를 사면 바닥난다 — 리스트 첫 세 줄이 곧 fast 정책인 이유.
balanced는 같은 리스트를 더 깊이, premium은 거의 끝까지 내려간다.

이 구조의 이득:
- **일관성 공짜**: fast의 구매 목록 ⊆ balanced ⊆ premium이 구조적으로 보장.
  등급 간 모순(아래 등급에서 승격되는데 위 등급에서 안 되는)이 불가능
- **그룹 통째 승격**이라 입력 순서·ID와 무관 → 셔플 감사 통과
- 배치 구성이 바뀌면 baseline과 지갑이 함께 변해 승격량이 자동 조절됨
  (고정 표 대비 비공개 평가의 구성비 변화에 강함)

### 리스트에 없는 그룹 = 영구 승격 불가

24그룹 중 **22개만** 있다. `competition-math L2`와 `long-context L1`은
표본이 작아 비용 안정성(r)을 신뢰할 수준으로 잴 수 없어 후보 자격을 박탈했다.
어떤 등급이 예산이 남아도 이 둘은 절대 승격되지 않는다 —
**"잴 수 없는 것은 사지 않는다"** 원칙의 데이터화.
(`competition-math` L0·L1은 리스트 말미 = 효율 최하위 명목상 후보.)

## 6. 수정하려면

이 파일이 아니라 `notes/analysis/design_groups.py`를 고치고 재생성한다.
재생성 시 필수 후속: 스트레스 39종/등급 + 동결 기준(목표×max(r)<1) + parity 테스트 +
**컨테이너 재빌드 검증**(.dockerignore 사건 참조 — 새/변경 모듈이 이미지에서 빠질 수 있음).
현재 브랜치는 동결(release candidate) 상태이므로 실험은 challenger 브랜치에서만.