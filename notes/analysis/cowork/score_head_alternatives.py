# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""대상 아티팩트: challenger/ridge-lagrangian-pipeline 기준으로 작성됨.
방법론 근거 자료이며 현행 아티팩트 값의 재현용이 아니다."""

import json, sys, math, numpy as np
sys.path.insert(0,'src')
from ossp_router.protocol import parse_input
from ossp_router import our_router as R
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsRegressor
art=R.load_bundled_artifact()
RATES={'ax31-light':(1.0,4.0),'ax31':(2.127,8.509),'axk1-think':(6.565,26.260)}
M=['ax31-light','ax31','axk1-think']
def tc(m,r): i,o=RATES[m]; return (r['input_tokens']*i+r['output_tokens']*o)/1e6
MULT={'fast':1.25,'balanced':2.0,'premium':4.0}; W={'fast':.4,'balanced':.3,'premium':.3}
def load(sp):
    b=parse_input(json.load(open(f'data/{sp}/inputs-base.json')))
    o={e['episode_id']:e['models'] for e in json.load(open(f'data/{sp}/outcomes.json'))['episodes']}
    eps=[e for e in b.episodes if e.episode_id in o]
    txt=[e.prompt or ' '.join(m.content for m in e.messages) for e in eps]
    X=np.array([R.raw_feature_vector(e,256) for e in eps])
    S=np.array([[float(o[e.episode_id][m]['score']) for m in M] for e in eps])
    C=np.array([[tc(m,o[e.episode_id][m]) for m in M] for e in eps])
    PC=np.array([[R.predict_episode(e,art)[1][m] for m in M] for e in eps])
    PS=np.array([[R.predict_episode(e,art)[0][m] for m in M] for e in eps])
    return eps,txt,X,S,C,PC,PS
etr,ttr,Xtr,Str,Ctr,_,_=load('train')
edv,tdv,Xdv,Sdv,Cdv,PCdv,PSdv=load('dev')
N=len(edv); base=Cdv[:,0].sum()
mu,sd=Xtr.mean(0),Xtr.std(0); sd[sd==0]=1
Ztr,Zdv=(Xtr-mu)/sd,(Xdv-mu)/sd
def final(SS,CC):
    tot=0
    for k,mult in MULT.items():
        lo,hi=1e-6,1e8
        for _ in range(90):
            L=(lo*hi)**.5; idx=np.argmax(SS-L*CC,axis=1)
            if Cdv[np.arange(N),idx].sum()>base*mult: lo=L
            else: hi=L
        idx=np.argmax(SS-hi*CC,axis=1)
        tot+=W[k]*Sdv[np.arange(N),idx].sum()/N
    return tot
def mae(P): return np.abs(P-Sdv).mean()
print(f"{'점수 예측기':38s} {'dev final':>10s} {'점수 MAE':>9s}")
print("-"*60)
print(f"{'현재 Ridge (아티팩트 그대로)':38s} {final(PSdv,PCdv):10.4f} {mae(PSdv):9.4f}")
# Ridge 재현
P=np.column_stack([Ridge(alpha=1.0).fit(Ztr,Str[:,j]).predict(Zdv) for j in range(3)])
print(f"{'Ridge 271 (재현)':38s} {final(P,PCdv):10.4f} {mae(P):9.4f}")
# TF-IDF char n-gram
v=TfidfVectorizer(analyzer='char_wb',ngram_range=(2,4),min_df=2,max_features=40000,sublinear_tf=True)
A=v.fit_transform(ttr); B=v.transform(tdv)
P2=np.column_stack([Ridge(alpha=1.0).fit(A,Str[:,j]).predict(B) for j in range(3)])
print(f"{'TF-IDF char(2-5) + Ridge':38s} {final(P2,PCdv):10.4f} {mae(P2):9.4f}")
# 결합
import scipy.sparse as sp
A2=sp.hstack([A,sp.csr_matrix(Ztr)]).tocsr(); B2=sp.hstack([B,sp.csr_matrix(Zdv)]).tocsr()
P3=np.column_stack([Ridge(alpha=1.0).fit(A2,Str[:,j]).predict(B2) for j in range(3)])
print(f"{'TF-IDF + dense 결합':38s} {final(P3,PCdv):10.4f} {mae(P3):9.4f}")
# kNN 템플릿 매칭
P4=np.column_stack([KNeighborsRegressor(n_neighbors=5,metric='cosine',weights='distance').fit(A,Str[:,j]).predict(B) for j in range(3)])
print(f"{'kNN(k=5, 코사인) 템플릿 매칭':38s} {final(P4,PCdv):10.4f} {mae(P4):9.4f}")
# GBM
P5=np.column_stack([GradientBoostingRegressor(random_state=0,n_estimators=100,max_depth=3,subsample=0.8).fit(Ztr,Str[:,j]).predict(Zdv) for j in range(3)])
print(f"{'GradientBoosting (dense 271)':38s} {final(P5,PCdv):10.4f} {mae(P5):9.4f}")
print("-"*60)
print(f"{'[상한] 점수 실제 · 비용 예측':38s} {final(Sdv,PCdv):10.4f} {0.0:9.4f}")
