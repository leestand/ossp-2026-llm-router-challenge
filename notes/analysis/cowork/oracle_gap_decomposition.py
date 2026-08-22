# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""대상 아티팩트: challenger/ridge-lagrangian-pipeline 기준으로 작성됨.
방법론 근거 자료이며 현행 아티팩트 값의 재현용이 아니다."""

import json, sys, math, numpy as np
sys.path.insert(0,'src')
from ossp_router.protocol import parse_input, load_bundled_policy
from ossp_router import our_router as R
policy=load_bundled_policy(); art=R.load_bundled_artifact()
RATES={'ax31-light':(1.0,4.0),'ax31':(2.127,8.509),'axk1-think':(6.565,26.260)}
M=['ax31-light','ax31','axk1-think']
def tc(m,r): i,o=RATES[m]; return (r['input_tokens']*i+r['output_tokens']*o)/1e6
MULT={'fast':1.25,'balanced':2.0,'premium':4.0}; W={'fast':.4,'balanced':.3,'premium':.3}
b=parse_input(json.load(open('data/dev/inputs-base.json')))
out={e['episode_id']:e['models'] for e in json.load(open('data/dev/outcomes.json'))['episodes']}
eps=[e for e in b.episodes if e.episode_id in out]; N=len(eps)
S=np.array([[float(out[e.episode_id][m]['score']) for m in M] for e in eps])
C=np.array([[tc(m,out[e.episode_id][m]) for m in M] for e in eps])
P=[R.predict_episode(e,art) for e in eps]
PS=np.array([[p[0][m] for m in M] for p in P]); PC=np.array([[p[1][m] for m in M] for p in P])
base=C[:,0].sum()

def frontier(Suse,Cuse,mult):
    """예산 한도를 정확히 지키되(실제 비용 기준) 주어진 예측으로 선택"""
    lo,hi=1e-6,1e8
    for _ in range(90):
        L=(lo*hi)**.5
        idx=np.argmax(Suse-L*Cuse,axis=1)
        if C[np.arange(N),idx].sum()>base*mult: lo=L
        else: hi=L
    idx=np.argmax(Suse-hi*Cuse,axis=1)
    return S[np.arange(N),idx].sum()/N

rows=[]
for lbl,Su,Cu in [("① 오라클 (점수·비용 모두 실제)",S,C),
                  ("② 점수만 실제 · 비용은 예측",S,PC),
                  ("③ 비용만 실제 · 점수는 예측",PS,C),
                  ("④ 둘 다 예측 (예산 100% 사용)",PS,PC)]:
    t={k:frontier(Su,Cu,MULT[k]) for k in MULT}
    fin=sum(W[k]*t[k] for k in MULT)
    rows.append((lbl,fin,t))
# 현재 제출후보
cur={}
for k in MULT:
    dec={x.episode_id:x.model_id for x in R.make_submission(b,policy,art,k).submission.decisions}
    cur[k]=sum(float(out[e.episode_id][dec[e.episode_id]]['score']) for e in eps)/N
rows.append(("⑤ 현재 제출후보 (안전마진 포함)",sum(W[k]*cur[k] for k in MULT),cur))
allight={k:S[:,0].sum()/N for k in MULT}
rows.append(("⑥ 전부 light (기준선)",sum(W[k]*allight[k] for k in MULT),allight))

print(f"{'구성':34s} {'final':>7s} {'fast':>7s} {'balanced':>9s} {'premium':>8s}")
print("-"*72)
for lbl,fin,t in rows:
    print(f"{lbl:34s} {fin:7.4f} {t['fast']:7.4f} {t['balanced']:9.4f} {t['premium']:8.4f}")

O=rows[0][1]; B=rows[5][1]; Cu=rows[4][1]
print(f"\n[회수율] 기준선→오라클 격차 중 현재가 회수한 비율 = {(Cu-B)/(O-B)*100:.1f}%")
for k in MULT:
    o=rows[0][2][k]; bb=rows[5][2][k]; cc=rows[4][2][k]
    print(f"   {k:9s} {(cc-bb)/(o-bb)*100:5.1f}%   (기준선 {bb:.4f} → 현재 {cc:.4f} → 오라클 {o:.4f})")
