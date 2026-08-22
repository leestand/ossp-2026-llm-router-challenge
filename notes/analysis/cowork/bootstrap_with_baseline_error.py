# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""1순위: 기준선 오차항을 포함한 부트스트랩 — 실제 초과 확률 산출"""
import json, sys, math, numpy as np
sys.path.insert(0,'src')
from ossp_router.protocol import parse_input, load_bundled_policy
from ossp_router import our_router as R
from ossp_router.heuristic import classify_main_type
policy=load_bundled_policy(); art=R.load_bundled_artifact()
RATES={'ax31-light':(1.0,4.0),'ax31':(2.127,8.509),'axk1-think':(6.565,26.260)}
M=['ax31-light','ax31','axk1-think']; L,A,T=0,1,2
def tc(m,r): i,o=RATES[m]; return (r['input_tokens']*i+r['output_tokens']*o)/1e6
MULT={'fast':1.25,'balanced':2.0,'premium':4.0}

def load(sp):
    b=parse_input(json.load(open(f'data/{sp}/inputs-base.json')))
    o={e['episode_id']:e['models'] for e in json.load(open(f'data/{sp}/outcomes.json'))['episodes']}
    eps=[e for e in b.episodes if e.episode_id in o]
    P=[R.predict_episode(e,art) for e in eps]
    PS=np.array([[p[0][m] for m in M] for p in P])
    PC=np.array([[p[1][m] for m in M] for p in P])
    TC=np.array([[tc(m,o[e.episode_id][m]) for m in M] for e in eps])
    sym=np.array([classify_main_type(e.prompt or ' '.join(x.content for x in e.messages))=='symbolic-math' for e in eps])
    return eps,PS,PC,TC,sym

def sel_vec(PS,PC,mult,safety):
    lt=PC[:,L].sum(); cap=lt*max(1.0,mult*safety)
    def ch(p): 
        idx=np.argmax(PS-p*PC/lt,axis=1); return idx, PC[np.arange(len(idx)),idx].sum()
    idx,tot=ch(0.0)
    if tot>cap:
        lo,hi=0.0,1.0; idx,tot=ch(hi)
        while tot>cap and hi<2**60: lo,hi=hi,hi*2; idx,tot=ch(hi)
        for _ in range(80):
            mid=(lo+hi)/2; c,ct=ch(mid)
            if ct<=cap: hi=mid; idx,tot=c,ct
            else: lo=mid
    if tot>cap: idx=np.zeros(len(PS),dtype=int)
    return idx

def fill_vec(idx,PS,PC,mult,safety):
    lt=PC[:,L].sum(); cur=PC[np.arange(len(idx)),idx].sum()
    cap=max(cur,lt*max(1.0,mult*safety))
    ds=PS[:,A]-PS[:,L]; dc=PC[:,A]-PC[:,L]; islight=(idx==L)
    def ch(p):
        f=idx.copy(); up=islight&((ds-p*dc/lt)>0); f[up]=A
        return f, PC[np.arange(len(f)),f].sum()
    f,tot=ch(0.0)
    if tot>cap:
        lo,hi=0.0,1.0; f,tot=ch(hi)
        while tot>cap and hi<2**60: lo,hi=hi,hi*2; f,tot=ch(hi)
        for _ in range(80):
            mid=(lo+hi)/2; c,ct=ch(mid)
            if ct<=cap: hi=mid; f,tot=c,ct
            else: lo=mid
    return idx if tot>cap else f

def shrink_vec(idx,PS,PC,sym,factor):
    sub=np.where((idx==T)&sym)[0]
    if len(sub)==0: return idx
    lt=PC[:,L].sum(); cur=PC[sub,T].sum(); cap=cur*factor
    ds=PS[sub,T]-PS[sub,A]; dc=PC[sub,T]-PC[sub,A]
    def ch(p):
        k=sub[(ds-p*dc/lt)>0]; return k, PC[k,T].sum()
    k,tot=ch(0.0)
    if tot>cap:
        lo,hi=0.0,1.0; k,tot=ch(hi)
        while tot>cap and hi<2**60: lo,hi=hi,hi*2; k,tot=ch(hi)
        for _ in range(80):
            mid=(lo+hi)/2; c,ct=ch(mid)
            if ct<=cap: hi=mid; k,tot=c,ct
            else: lo=mid
    if tot>cap: k=np.array([],dtype=int)
    out=idx.copy(); drop=np.setdiff1d(sub,k); out[drop]=A
    return out

def route(PS,PC,sym,tier,safety):
    idx=sel_vec(PS,PC,MULT[tier],safety)
    if tier=='premium':
        idx=fill_vec(idx,PS,PC,MULT[tier],0.65)
        idx=shrink_vec(idx,PS,PC,sym,0.5)
        idx=fill_vec(idx,PS,PC,MULT[tier],0.65)
    return idx

# --- 검증: 원본 make_submission과 일치하는가
eps,PS,PC,TC,sym=load('dev')
b=parse_input(json.load(open('data/dev/inputs-base.json')))
print("[검증] 벡터화 구현이 원본과 일치하는지")
for t in MULT:
    idx=route(PS,PC,sym,t,art.tier_safety_ratios[t])
    dec={x.episode_id:x.model_id for x in R.make_submission(b,policy,art,t).submission.decisions}
    orig=np.array([M.index(dec[e.episode_id]) for e in eps])
    print(f"   {t:9s} 일치율={np.mean(idx==orig)*100:.1f}%")

# --- 부트스트랩 비교: 기존(예측÷예측) vs 신규(실제÷실제)
rng=np.random.default_rng(0)
def bootstrap(PS,PC,TC,sym,tier,safety,B=1500):
    n=len(PS); old=[];new=[]
    for _ in range(B):
        s=rng.integers(0,n,n)
        idx=route(PS[s],PC[s],sym[s],tier,safety)
        pl=PC[s][:,L].sum(); ps=PC[s][np.arange(n),idx].sum()
        tl=TC[s][:,L].sum(); ts=TC[s][np.arange(n),idx].sum()
        old.append(ps/pl/MULT[tier]); new.append(ts/tl/MULT[tier])
    return np.array(old),np.array(new)

for sp in ['train','dev']:
    eps,PS,PC,TC,sym=load(sp)
    print(f"\n===== {sp} (n={len(eps)}) — 현행 안전계수 =====")
    print(f"{'등급':10s} {'안전계수':>8s} | {'기존 부트스트랩(예측÷예측)':^28s} | {'신규(실제 비용 반영)':^30s}")
    print(f"{'':10s} {'':>8s} | {'평균':>7s}{'p95':>8s}{'초과확률':>10s} | {'평균':>7s}{'p95':>8s}{'p99':>8s}{'초과확률':>9s}")
    for t in MULT:
        sr=art.tier_safety_ratios[t]
        o,nw=bootstrap(PS,PC,TC,sym,t,sr)
        print(f"{t:10s} {sr:8.4f} | {o.mean()*100:6.1f}%{np.percentile(o,95)*100:7.1f}%{(o>1).mean()*100:9.2f}% | "
              f"{nw.mean()*100:6.1f}%{np.percentile(nw,95)*100:7.1f}%{np.percentile(nw,99)*100:7.1f}%{(nw>1).mean()*100:8.2f}%")
