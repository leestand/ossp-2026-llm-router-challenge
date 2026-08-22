# SPDX-FileCopyrightText: Copyright 2026 To the Infinity and 비용
# SPDX-License-Identifier: Apache-2.0

"""대상 아티팩트: challenger/ridge-lagrangian-pipeline 기준으로 작성됨.
방법론 근거 자료이며 현행 아티팩트 값의 재현용이 아니다."""

import json, sys, math
sys.path.insert(0,'src')
from ossp_router.protocol import parse_input, load_bundled_policy
from ossp_router import our_router as R
policy=load_bundled_policy(); art=R.load_bundled_artifact()
RATES={'ax31-light':(1.0,4.0),'ax31':(2.127,8.509),'axk1-think':(6.565,26.260)}
def tc(m,r): i,o=RATES[m]; return (r['input_tokens']*i+r['output_tokens']*o)/1e6
MULT={'fast':1.25,'balanced':2.0,'premium':4.0}
print(f"{'split/tier':16s} {'목표':>6s} {'light예측/실제':>12s} {'선택분실제/예측':>13s} {'실효사용률':>9s}")
for split in ['dev','train']:
    b=parse_input(json.load(open(f'data/{split}/inputs-base.json')))
    out={e['episode_id']:e['models'] for e in json.load(open(f'data/{split}/outcomes.json'))['episodes']}
    eps=[e for e in b.episodes if e.episode_id in out]
    pc=[R.predict_episode(e,art)[1] for e in eps]
    pl=math.fsum(r['ax31-light'] for r in pc)
    tl=sum(tc('ax31-light',out[e.episode_id]['ax31-light']) for e in eps)
    for t in ['fast','balanced','premium']:
        plan=R.make_submission(b,policy,art,t)
        dec={x.episode_id:x.model_id for x in plan.submission.decisions}
        ps=math.fsum(pc[i][dec[e.episode_id]] for i,e in enumerate(eps))
        ts=sum(tc(dec[e.episode_id],out[e.episode_id][dec[e.episode_id]]) for e in eps)
        tgt=ps/pl/MULT[t]; eff=ts/tl/MULT[t]
        print(f"{split+'/'+t:16s} {tgt*100:5.1f}% {pl/tl:11.4f} {ts/ps:12.4f} {eff*100:8.1f}%")
