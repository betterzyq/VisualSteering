"""Independent post-screen distance check on calibration folds only, no writes to h."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from numpy.linalg import norm

from clk.data import load_group, read_head, require
from clk.evaluate import summary
from clk.fit import C, CONFIG, bases, folds, fit
from clk.data import digest
from run_cross_layer import encode


def distance_check(h,U,g,gap):
    # Arc from current direction to the closest feasible parallel on the sphere.
    z,a = U.T@h,U.T@g
    r,s = norm(z),norm(a)
    axis = a/s
    first = axis@z/r
    last = first+gap/(r*s)
    if not -1<=first<last<=1:
        raise ValueError('Expected a reachable OOF trigger')
    start,end = np.arccos([first,last])
    mid = (start+end)/2
    perp = z/r-first*axis
    direction = U@(np.sin(mid)*axis-np.cos(mid)*perp/norm(perp))
    return gap/(s*norm(h)),2*r*np.sin((start-end)/2)/norm(h),direction


def audit(source,model,run):
    torch.set_num_threads(4)
    screen = json.loads((run/'aggregate.json').read_text())
    require(screen['protocol_sha256']==digest(CONFIG),'Protocol mismatch')
    tau = screen['tau']
    scores = np.load(run/'raw-scores.npz')['oof_product']
    signature = json.loads((source/'run.json').read_text())['signature']
    inventory = json.loads((source/'images.json').read_text())
    head = read_head(model,signature['model'])
    (d,signed),log,_ = load_group(source,'calibration',inventory,{},head)
    require(log==screen['audit']['calibration'],'Calibration snapshot mismatch')
    nonzero = signed!=0
    out = dict(zero_margins=int((~nonzero).sum()),
               nonzero_sign_disagreement=int((np.sign(signed[nonzero])!=d.pred[nonzero]).sum()))
    records = []
    for k,(t,v) in enumerate(folds(d.ids),1):
        train = d.take(t)
        seed = C['seed']+k
        variants = bases(train,seed)[0]
        B,g = fit(train,seed)[0]['product'].score(d.x[v],d.h[v])
        np.testing.assert_allclose(B,scores[v],atol=1e-11,rtol=0)
        for j in np.flatnonzero(B < -tau):
            i = v[j]
            check = {name:distance_check(d.h[i],U,g[j],tau-B[j]) for name,(_,U) in variants.items()}
            row = {'error':bool(d.y[i]!=d.pred[i])}
            for name,(lower,chord,axis) in check.items():
                require(chord>C['rho'] and lower<=chord+1e-12,'Unexpected distance')
                row[name] = dict(lower=lower,required=chord,cos_vs_none=axis@check['none'][2])
            records.append(row)
    require(len(records)==screen['oof']['geometry']['protected']['all']['triggered'],'Trigger count')
    for group,value in [('all',None),('errors',True),('correct',False)]:
        rows = [r for r in records if value is None or r['error']==value]
        out[group] = {name:{metric:summary([r[name][metric] for r in rows])
                            for metric in ['lower','required','cos_vs_none']} for name in variants}
    return out


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage2-dir',type=Path,required=True)
    p.add_argument('--model-dir',type=Path,required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    args = p.parse_args()
    result = audit(args.stage2_dir,args.model_dir,args.run_dir)
    with (args.run_dir/'calibration-distances.json').open('x') as f:
        print(json.dumps(result,default=encode,allow_nan=False,indent=2),file=f)
