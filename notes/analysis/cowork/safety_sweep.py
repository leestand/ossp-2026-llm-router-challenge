# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

exec(open('/tmp/boot2.py').read().split('# --- 부트스트랩 비교')[0])
import numpy as np
rng=np.random.default_rng(0)
def load2(sp):
    eps,PS,PC,TC,sym=load(sp)
    o={e['episode_id']:e['models'] for e in json.load(open(f'data/{sp}/outcomes.json'))['episodes']}
    S=np.array([[float(o[e.episode_id][m]['score']) for m in M] for e in eps])
    return eps,PS,PC,TC,sym,S
def risk(PS,PC,TC,sym,S,tier,safety,B=600):
    n=len(PS); out=[]
    for _ in range(B):
        s=rng.integers(0,n,n)
        idx=route(PS[s],PC[s],sym[s],tier,safety)
        out.append(TC[s][np.arange(n),idx].sum()/TC[s][:,L].sum()/MULT[tier])
    out=np.array(out)
    idx=route(PS,PC,sym,tier,safety)
    sc=S[np.arange(n),idx].sum()/n
    eff=TC[np.arange(n),idx].sum()/TC[:,L].sum()/MULT[tier]
    return sc,eff,out.mean(),np.percentile(out,95),(out>1).mean()

for sp in ['dev']:
    eps,PS,PC,TC,sym,S=load2(sp)
    for tier,grid in [('balanced',[0.8934,0.87,0.85,0.83,0.81,0.79,0.77]),('premium',[0.8893,0.86,0.83,0.80])]:
        print(f"\n=== {sp} / {tier} 안전계수 스윕 ===")
        print(f"{'safety':>7s} {'score':>7s} {'실효사용률':>9s} {'부트평균':>8s} {'p95':>7s} {'초과확률':>8s}")
        for sr in grid:
            sc,eff,m,p95,pf=risk(PS,PC,TC,sym,S,tier,sr)
            mark=" <= 현행" if abs(sr-art.tier_safety_ratios[tier])<1e-6 else ""
            print(f"{sr:7.4f} {sc:7.4f} {eff*100:8.1f}% {m*100:7.1f}% {p95*100:6.1f}% {pf*100:7.2f}%{mark}")
