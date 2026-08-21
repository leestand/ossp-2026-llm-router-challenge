"""v4(MIN_CENTROID_SAMPLES=20, CENTROID_PERCENTILE=98) OOD 탐지 정확도 검증.

train/dev에는 "이게 진짜 이상치인가"에 대한 정답 라벨이 없다. 이 스크립트는
의도적으로 만든 합성 이상치(카테고리 1~5, 각 5개 이상)와 정상 대조군(dev에서
이미 OOD가 아닌 것으로 확인된 20개)을 v4의 실제 파이프라인
(classify_main_type -> heuristic_v4.is_ood)에 통과시켜서, 어느 layer/조건
(2-a 규칙 미매치 / 2-b 길이 fence / 2-c centroid p98)에서 걸리는지 기록한다.

train/dev 원본 파일이나 v2~v6 소스는 전혀 건드리지 않는다 -- 이 파일은 읽기
전용으로 heuristic_v4 를 호출할 뿐이다. 점수(final_score)는 계산하지 않는다
(합성 텍스트는 outcomes가 없어 무의미하다) -- 오직 라우팅 판정만 본다.

사용법:
    PYTHONPATH=src python3 notes/analysis/synthetic_ood_check.py
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ossp_router import heuristic
from ossp_router import heuristic_v4 as v4
from ossp_router.protocol import Episode, load_bundled_policy, load_input

ROOT = Path(__file__).resolve().parents[2]
POLICY = load_bundled_policy()

# --------------------------------------------------------------------------
# 카테고리 1: 길이 극단 (5개) -- 긴 것 3개(그 중 1개는 8000자를 넘겨 자동으로
# long-context로 재분류되는 경우까지 포함), 짧은 것 2개.

_WP_UNIT = (
    "A factory produced 428 units on Monday, 517 on Tuesday, and 393 on "
    "Wednesday. It shipped 640 units to warehouse A and the rest to warehouse "
    "B. "
)

len1_long_wordproblem = (
    (_WP_UNIT * 25)
    + "How many units in total did the factory produce over the three days?"
)  # ~3,700자, word-problem 유지(8000자 미만) + 677자 fence 훨씬 초과 -> (b) 기대

len1_fake_long_context = (
    (_WP_UNIT * 65)
    + "How many units in total did the factory produce over the three days?"
)  # ~9,600자 -> 8000자 규칙에 걸려 자동으로 long-context로 분류됨 (내용은 그대로인데)

len1_extreme_long = _WP_UNIT * 2600  # ~382,000자, long-context 자체 fence(208,719)도 초과 겨냥

len1_short_korean = "몇 개?"  # 4자, 순수 한글 -> korean-reading으로 규칙은 매치되지만 극단적으로 짧음

len1_short_english = "Why?"  # 4자, 규칙 어디에도 안 걸림(질문표시는 있으나 수량 표현 없음) -> UNKNOWN 기대

CATEGORY_1 = [
    ("len1-long-wordproblem", len1_long_wordproblem),
    ("len1-fake-long-context", len1_fake_long_context),
    ("len1-extreme-long", len1_extreme_long),
    ("len1-short-korean", len1_short_korean),
    ("len1-short-english", len1_short_english),
]

# --------------------------------------------------------------------------
# 카테고리 2: 코드+수학 마커가 동시에 많이 섞였지만, 8개 규칙의 특정 트리거
# 문구(비칙 조건들은 heuristic.py 참고)는 피한 서술형 텍스트 -- 명령문이
# 아니라 설명문으로 써서 SYMBOLIC_MATH/COMPETITION_MATH 트리거 구문
# ("Calculate", "Solve", "Find the", 줄머리 산술식, LaTeX \command 등)을
# 피했다. code-trace는 "def f(" + "assert" 리터럴이 둘 다 있어야만 걸리므로
# 일반적인 코드 서술은 안 걸린다.

mix2_a = (
    "The routine below accumulates x^2 + y^2 for every pair (x, y) drawn "
    "from the input stream, then divides the running total by n to produce "
    "an estimate of the second moment. This quantity is closely tied to the "
    "variance of the underlying distribution, since E[X^2] - (E[X])^2 gives "
    "the variance directly, and the covariance matrix built from many such "
    "accumulators has eigenvalues that describe the spread along each "
    "principal axis of the data."
)
mix2_b = (
    "import numpy as np\n"
    "class GradientTracker:\n"
    "    def __init__(self, lr):\n"
    "        self.lr = lr\n"
    "        self.history = []\n"
    "This tracker records how the loss L(theta) = (1/2) * sum((y_i - "
    "theta*x_i)^2) changes as theta shifts by lr * gradient each step, so "
    "the history list ends up holding a discrete approximation of the "
    "gradient flow toward the minimum of L."
)
mix2_c = (
    "The kernel matrix K where K[i][j] = exp(-||x_i - x_j||^2 / (2 * "
    "sigma^2)) shows up in the SVM classifier's decision function, "
    "f(x) = sign(sum(alpha_i * y_i * K(x_i, x) + b)), and the training "
    "loop below tunes alpha through coordinate ascent on the dual "
    "objective:\n"
    "for i in range(n_samples):\n"
    "    alpha[i] += step_size * (1 - y[i] * decision(x[i]))\n"
    "The update keeps alpha within the box constraint 0 <= alpha_i <= C."
)
mix2_d = (
    "A queue of tasks arrives with rate lambda and is served at rate mu; "
    "the classic M/M/1 result gives an average queue length of "
    "rho / (1 - rho) where rho = lambda / mu. The simulation loop stores "
    "each arrival timestamp t_i and departure timestamp d_i, and the "
    "sojourn time array holds d_i - t_i for every job, which converges "
    "empirically toward the theoretical mean as the run gets longer."
)
mix2_e = (
    "The recursive relation T(n) = 2*T(n/2) + n describes the runtime of "
    "the merge routine, and unrolling it a few levels shows the total work "
    "at depth k is n, summed across log2(n) levels for an overall n*log(n) "
    "bound. The accompanying trace buffer logs the interval boundaries "
    "[lo, mid] and [mid+1, hi] at each recursive call so the merge order "
    "can be replayed afterward."
)

CATEGORY_2 = [
    ("mix2-a-moments", mix2_a),
    ("mix2-b-gradient", mix2_b),
    ("mix2-c-kernel-svm", mix2_c),
    ("mix2-d-queueing", mix2_d),
    ("mix2-e-recursion", mix2_e),
]

# --------------------------------------------------------------------------
# 카테고리 3: 한글 비율이 korean-reading 경계값(hangul/len(body) > 0.15)
# 근처에 걸치는 영한 혼용 문장. classify_main_type이 실제로 재는 것과 똑같은
# 분모(len(body), 공백 포함 전체 길이)로 목표 비율에 맞춰 영어 필러 길이를
# 정확히 계산해서 구성한다(눈대중이 아니라 역산).

_KO_CORE = "이번 분기 실적은 예상보다 좋았고 아시아 지역 매출이 크게 늘었다."
_EN_FILLER_WORDS = (
    "The quarterly business figures were reviewed carefully by the "
    "regional finance team before the wider summary was circulated to "
    "every department manager across the company this week for comment"
).split()


def _build_ratio_sample(target_ratio):
    """hangul/len(body) 가 target_ratio에 최대한 가깝도록 영어 필러를 단어
    단위로 반복해 붙인다(문장 단위보다 세밀하게 목표 길이에 맞춘다).
    hangul count는 _KO_CORE 고정, len(body)를 필러 단어 수로 조절."""

    hangul = sum("가" <= c <= "힣" for c in _KO_CORE)
    target_len = int(round(hangul / target_ratio))
    words = []
    text = _KO_CORE
    i = 0
    while len(text) < target_len:
        words.append(_EN_FILLER_WORDS[i % len(_EN_FILLER_WORDS)])
        text = _KO_CORE + " " + " ".join(words)
        i += 1
    return text.strip()


CATEGORY_3 = [
    (f"lang3-target{r:.2f}", _build_ratio_sample(r))
    for r in (0.08, 0.12, 0.15, 0.18, 0.25)
]

# --------------------------------------------------------------------------
# 카테고리 4: 같은 문단이 기계적으로 반복. word-problem 규칙은 그대로
# 유지하되(질문+수량 유지), 반복 횟수만 늘려서 각 그룹 fence 아래(word-problem
# fence=677자)에서도 (c) centroid 거리로 잡히는지, 아니면 완전히 놓치는지를
# 반복 횟수별로 관찰한다.

_REPEAT_UNIT = "A shop sells 12 pens for 3 dollars. "

rep4_x2 = (_REPEAT_UNIT * 2) + "How many pens for 6 dollars?"
rep4_x4 = (_REPEAT_UNIT * 4) + "How many pens for 6 dollars?"
rep4_x8 = (_REPEAT_UNIT * 8) + "How many pens for 6 dollars?"
rep4_x16 = (_REPEAT_UNIT * 16) + "How many pens for 6 dollars?"
rep4_x32 = (_REPEAT_UNIT * 32) + "How many pens for 6 dollars?"

CATEGORY_4 = [
    ("rep4-x2", rep4_x2),
    ("rep4-x4", rep4_x4),
    ("rep4-x8", rep4_x8),
    ("rep4-x16", rep4_x16),
    ("rep4-x32", rep4_x32),
]

# --------------------------------------------------------------------------
# 카테고리 5: train의 8개 그룹(code-trace/korean-reading/long-context/
# commonsense-mc/logic-puzzle/symbolic-math/competition-math/word-problem)
# 어디에도 속하지 않는 성격의 텍스트. 질문+수량(word-problem), LaTeX/명령형
# 수학 문구(symbolic/competition-math), "\nA./\nB."(commonsense-mc),
# "\nQuestion:"+속성형용사(logic-puzzle), 15% 이상 한글(korean-reading),
# "def f("+"assert"(code-trace), 8000자 이상(long-context)을 전부 피했다.

dom5_recipe = (
    "Preheat the oven to 180 degrees. In a large bowl, cream the butter "
    "and sugar together until pale and fluffy, then fold in the eggs one "
    "at a time. Sift the flour and baking powder into the mixture and "
    "stir gently until just combined. Pour the batter into a greased tin "
    "and bake on the middle rack until a skewer comes out clean."
)
dom5_poem_request = (
    "Write a short poem about a lighthouse keeper watching the last ship "
    "leave the harbor at dusk. The tone should be wistful but not sad, and "
    "it should end on an image of the lighthouse beam still turning after "
    "the ship disappears over the horizon."
)
dom5_review = (
    "The hiking boots held up well over a three-day trail in wet "
    "conditions. The sole gripped nicely on loose gravel and the ankle "
    "support felt solid on uneven ground, though the laces frayed faster "
    "than expected and the toe box ran a little narrow for wide feet."
)
dom5_email = (
    "Subject: Office relocation timeline\n\n"
    "Hi team, the facilities group has confirmed the new floor plan for "
    "the downtown office. Packing materials will arrive at each desk by "
    "Thursday, and the moving crew will handle furniture over the "
    "weekend. Please label personal boxes clearly and back up any local "
    "files before Friday evening."
)
dom5_weather = (
    "A slow-moving front will bring overcast skies and intermittent "
    "showers through the middle of the week, with winds shifting from "
    "the coast inland by Thursday. Temperatures should stay mild "
    "overnight before a clearer, cooler pattern settles in over the "
    "weekend."
)

CATEGORY_5 = [
    ("dom5-recipe", dom5_recipe),
    ("dom5-poem-request", dom5_poem_request),
    ("dom5-product-review", dom5_review),
    ("dom5-business-email", dom5_email),
    ("dom5-weather", dom5_weather),
]

# --------------------------------------------------------------------------
# 카테고리 6: dev에서 이미 v4 기준 OOD가 아닌 것으로 확인된 정상 항목 20개
# (재현 가능하도록 고정 시드로 무작위 추출).


def negative_control(seed=20260821, n=20):
    inputs = load_input(ROOT / "data" / "materialized" / "dev" / "inputs.json")
    non_ood = []
    for ep in inputs.episodes:
        feats = heuristic.extract_features(ep)
        if v4.is_ood(feats) is not None:
            non_ood.append(ep)
    rng = random.Random(seed)
    sample = rng.sample(non_ood, n)
    return [(ep.episode_id, heuristic.episode_text(ep)) for ep in sample]


# --------------------------------------------------------------------------
# v4 파이프라인 실행 + 어느 조건(a/b/c)에서 걸렸는지 세부 분해


def diagnose(text):
    episode = Episode(episode_id="synthetic", prompt=text)
    features = heuristic.extract_features(episode)
    key = v4.group_key(features)

    reason = None
    if key is None:
        reason = "2-a rule-miss(UNKNOWN)"
    else:
        fence = v4._FAMILY_LENGTH_FENCE.get(features.main_type)
        if fence is not None and features.character_count > fence:
            reason = f"2-b length-fence(>{fence:.0f})"
        else:
            centroid = v4._GROUP_CENTROID.get(key)
            boundary = v4._GROUP_DIST_PERCENTILE.get(key)
            if centroid is not None and boundary is not None:
                target = v4._normalize(v4._knn_vector(features))
                dist = v4._distance(target, centroid)
                if dist > boundary:
                    reason = f"2-c centroid(dist={dist:.2f}>p98={boundary:.2f})"

    body = text.strip()
    hangul_body = sum("가" <= c <= "힣" for c in body)
    classify_hangul_ratio = hangul_body / max(1, len(body))  # classify_main_type이 실제로 재는 비율

    is_ood = reason is not None
    models = {}
    if is_ood:
        for tier in ("fast", "balanced", "premium"):
            models[tier] = v4._layer3_route(features, tier, POLICY)
    else:
        for tier in ("fast", "balanced", "premium"):
            models[tier] = "(Layer1 그룹 배치 예산에 따름, 단일항목 실행이라 표시 생략)"

    return {
        "main_type": features.main_type,
        "chars": features.character_count,
        "group_key": key,
        "is_ood": is_ood,
        "reason": reason,
        "models": models,
        "classify_hangul_ratio": classify_hangul_ratio,
        "knn_hangul_ratio": features.hangul_ratio,
    }


def run_category(label, items, expect):
    print(f"\n=== {label} (기대: {expect}) ===")
    results = []
    for name, text in items:
        d = diagnose(text)
        results.append((name, d))
        ood_str = d["reason"] if d["is_ood"] else "정상(비-OOD)"
        print(
            f"  {name:<26} main_type={d['main_type']:<16} chars={d['chars']:<8} "
            f"-> {ood_str}"
        )
        if d["is_ood"]:
            print(f"      Layer3 모델(fast/balanced/premium): "
                  f"{d['models']['fast']}/{d['models']['balanced']}/{d['models']['premium']}")
    return results


def main():
    r1 = run_category("카테고리 1: 길이 극단", CATEGORY_1, "OOD로 잡혀야 함")
    r2 = run_category("카테고리 2: 혼합 유형(코드+수학)", CATEGORY_2, "OOD로 잡혀야 함")
    r3 = run_category("카테고리 3: 언어 혼용", CATEGORY_3, "애매 -- 관찰만")
    r4 = run_category("카테고리 4: 반복 텍스트", CATEGORY_4, "OOD로 잡혀야 함")
    r5 = run_category("카테고리 5: 새 도메인", CATEGORY_5, "OOD로 잡혀야 함")

    control = negative_control()
    r6 = run_category("카테고리 6: 정상 대조군(dev, 이미 비-OOD)", control, "OOD로 안 잡혀야 함")

    print("\n\n=== 집계 ===")
    recall_pool = r1 + r2 + r4 + r5
    recall_hit = sum(1 for _n, d in recall_pool if d["is_ood"])
    print(
        f"Recall (카테고리 1,2,4,5 합계 {len(recall_pool)}개 중 OOD로 잡힌 수): "
        f"{recall_hit}/{len(recall_pool)} ({recall_hit/len(recall_pool):.1%})"
    )
    fp = sum(1 for _n, d in r6 if d["is_ood"])
    print(f"False positive rate (대조군 {len(r6)}개 중 잘못 OOD로 잡힌 수): "
          f"{fp}/{len(r6)} ({fp/len(r6):.1%})")

    print("\n카테고리 3 (언어 혼용) 관찰 (classify_main_type 기준 실제 hangul/len(body) 비율):")
    for name, d in r3:
        print(
            f"  {name}: 실제비율={d['classify_hangul_ratio']:.4f} "
            f"main_type={d['main_type']}, OOD={d['is_ood']} ({d['reason']})"
        )

    print("\n카테고리별 recall:")
    for label, rows in (("1.길이극단", r1), ("2.혼합유형", r2), ("4.반복텍스트", r4), ("5.새도메인", r5)):
        hit = sum(1 for _n, d in rows if d["is_ood"])
        print(f"  {label}: {hit}/{len(rows)} ({hit/len(rows):.1%})")


if __name__ == "__main__":
    main()
