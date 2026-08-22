# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0
"""예측-실제 괴리를 반영한 예산 초과 확률 부트스트랩.

기존 안전계수 산정(train_our_router.py 의 _bootstrap_ratio_distribution)은
예측 비용만 사용하므로 사용률이 예측÷예측이 되어 예측 오차가 상쇄된다.
이 스크립트는 선택은 예측값으로 하되 **사용률은 실제 outcomes 비용으로**
계산해, 배포 시점의 진짜 초과 확률을 산출한다.

대상 아티팩트: challenger/rank-learning-adopted 계열
  (rank_heads 를 포함하며, select_models 의 penalty 항 정렬에만 사용된다)

route()/sel_vec()/fill_vec()/shrink_vec() 는 our_router.make_submission() 을
벡터화 재현한 것이다. **단독 실행 시 dev 전 등급 100% 일치를 먼저 검증**하며,
100%가 아니면 이후 수치를 신뢰해서는 안 된다.

실행:
    저장소 루트에서
    PYTHONPATH=src python3 notes/analysis/cowork/bootstrap_with_baseline_error.py

요구: numpy (오프라인 분석 전용. 제출 컨테이너는 표준 라이브러리만 사용한다)
"""

import json, os, sys, math
from pathlib import Path
import numpy as np
_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT / 'src'))
os.chdir(_ROOT)
from ossp_router.protocol import parse_input, load_bundled_policy
from ossp_router import our_router as R
from ossp_router.heuristic import classify_main_type
policy=load_bundled_policy(); art=R.load_bundled_artifact()
RATES={'ax31-light':(1.0,4.0),'ax31':(2.127,8.509),'axk1-think':(6.565,26.260)}
M=['ax31-light','ax31','axk1-think']; L,A,T=0,1,2
def tc(m,r): i,o=RATES[m]; return (r['input_tokens']*i+r['output_tokens']*o)/1e6
MULT={'fast':1.25,'balanced':2.0,'premium':4.0}; W={'fast':.4,'balanced':.3,'premium':.3}
FILL=R.PREMIUM_AX31_FILL_SAFETY_RATIO; SHRINK=R.SYMBOLIC_THINK_SUBBUDGET_SHRINK

def load(sp):
    b=parse_input(json.load(open(f'data/{sp}/inputs-base.json')))
    o={e['episode_id']:e['models'] for e in json.load(open(f'data/{sp}/outcomes.json'))['episodes']}
    eps=[e for e in b.episodes if e.episode_id in o]
    P=[R.predict_episode(e,art) for e in eps]
    PS=np.array([[p[0][m] for m in M] for p in P])
    PC=np.array([[p[1][m] for m in M] for p in P])
    RK=np.array([[R.predict_rank_scores(e,art)[m] for m in M] for e in eps])
    TC=np.array([[tc(m,o[e.episode_id][m]) for m in M] for e in eps])
    S=np.array([[float(o[e.episode_id][m]['score']) for m in M] for e in eps])
    sym=np.array([classify_main_type(e.prompt or ' '.join(x.content for x in e.messages))=='symbolic-math' for e in eps])
    return b,eps,PS,PC,RK,TC,S,sym

def _bisect(ch, cap):
    idx,tot=ch(0.0)
    if tot>cap:
        lo,hi=0.0,1.0; idx,tot=ch(hi)
        while tot>cap and hi<2**60: lo,hi=hi,hi*2; idx,tot=ch(hi)
        for _ in range(80):
            mid=(lo+hi)/2; c,ct=ch(mid)
            if ct<=cap: hi=mid; idx,tot=c,ct
            else: lo=mid
    return idx,tot

def sel_vec(PS,PC,RK,mult,safety):
    lt=PC[:,L].sum(); cap=lt*max(1.0,mult*safety)
    RR = RK if RK is not None else PC
    def ch(p):
        idx=np.argmax(PS-p*RR/lt,axis=1); return idx, PC[np.arange(len(idx)),idx].sum()
    idx,tot=_bisect(ch,cap)
    if tot>cap: idx=np.zeros(len(PS),dtype=int)
    return idx

def fill_vec(idx,PS,PC,mult,safety):
    lt=PC[:,L].sum(); cur=PC[np.arange(len(idx)),idx].sum()
    cap=max(cur,lt*max(1.0,mult*safety))
    ds=PS[:,A]-PS[:,L]; dc=PC[:,A]-PC[:,L]; islight=(idx==L)
    def ch(p):
        f=idx.copy(); f[islight&((ds-p*dc/lt)>0)]=A
        return f, PC[np.arange(len(f)),f].sum()
    f,tot=_bisect(ch,cap)
    return idx if tot>cap else f

def shrink_vec(idx,PS,PC,sym,factor):
    sub=np.where((idx==T)&sym)[0]
    if len(sub)==0: return idx
    lt=PC[:,L].sum(); cap=PC[sub,T].sum()*factor
    ds=PS[sub,T]-PS[sub,A]; dc=PC[sub,T]-PC[sub,A]
    def ch(p):
        k=sub[(ds-p*dc/lt)>0]; return k, PC[k,T].sum()
    k,tot=_bisect(ch,cap)
    if tot>cap: k=np.array([],dtype=int)
    out=idx.copy(); out[np.setdiff1d(sub,k)]=A
    return out

def route(PS,PC,RK,sym,tier,safety):
    idx=sel_vec(PS,PC,RK,MULT[tier],safety)
    if tier=='premium':
        idx=fill_vec(idx,PS,PC,MULT[tier],FILL)
        idx=shrink_vec(idx,PS,PC,sym,SHRINK)
        idx=fill_vec(idx,PS,PC,MULT[tier],FILL)
    return idx

if __name__=='__main__':
    print("[검증] 벡터화 구현 vs our_router.make_submission (현행 안전계수)")
    for sp in ['dev']:
        b,eps,PS,PC,RK,TC,S,sym=load(sp)
        for t in MULT:
            idx=route(PS,PC,RK,sym,t,art.tier_safety_ratios[t])
            dec={x.episode_id:x.model_id for x in R.make_submission(b,policy,art,t).submission.decisions}
            orig=np.array([M.index(dec[e.episode_id]) for e in eps])
            print(f"   {sp:6s} {t:9s} 일치율={np.mean(idx==orig)*100:6.2f}%  (n={len(eps)})")
