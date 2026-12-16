"""Stage 1 CPU replay, using the frozen cached QA protocol only."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from clk.data import load, digest
from clk.fit import C, CONFIG, ROOT, folds
from clk.evaluate import train, measure, diagnostic, decision, cutoffs


def encode(x):
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x))


def screen(data,audit):
    d,margin = data['calibration']
    g,wrong = np.empty_like(d.h),np.full(len(margin),np.nan)
    oof = {k:np.full(len(margin),np.nan) for k in C['kernels']+['margin','question']}
    stats,parts = [],[]
    seen = np.zeros(len(margin),int)
    seed = C['seed']
    for index,(t,v) in enumerate(folds(d.ids),1):
        model,log = train(d.take(t),seed+index)
        scores,g[v],wrong[v] = measure(model,d.take(v),margin[v],seed+index)
        for name,vector in scores.items():
            oof[name][v] = vector
        parts.append((v,model['bases']))
        stats.append(dict(log,train_images=len(set(d.ids[t])),held_images=len(set(d.ids[v]))))
        seen[v]+=1
        print('Completed calibration fold',index,flush=True)
    if not np.all(seen==1):
        raise RuntimeError('Invalid OOF coverage')
    cuts = cutoffs(d,oof)
    report = dict(audit=audit,folds=stats,trigger_below=cuts,tau=-cuts['product'],
                  oof=diagnostic(d,oof,g,wrong,cuts,parts))
    raw = {'oof_'+k:a for k,a in oof.items()}
    model,report['full_fit'] = train(d,seed)
    verified = all(log['bases']['testable'] for log in [*stats,report['full_fit']])
    for group in ['development','development-pairs']:
        v,signed = data[group]
        scores,grad,mis = measure(model,v,signed,seed)
        raw.update({group+'_'+k:a for k,a in scores.items()})
        report[group] = diagnostic(v,scores,grad,mis,cuts,[(np.arange(len(v.q)),model['bases'])])
        verified &= audit[group]['parity']['verified']
    report['decision'] = decision(report['development'],verified)
    return report,raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-root',type=Path,required=True)
    parser.add_argument('--model-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a fresh output directory')
    data,audit = load(args.archive_root,args.model_dir)
    print('Verified archived QA inputs',flush=True)
    report,raw = screen(data,audit)
    report.update(protocol_sha256=digest(CONFIG),numpy=np.__version__,
                  code=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    payload = json.dumps(report,default=encode,allow_nan=False,indent=2)
    args.output.mkdir(parents=True,mode=0o700)
    (args.output/'aggregate.json').write_text(payload+'\n')
    # Local only. Matches the order of the historical score files, without identifiers.
    np.savez_compressed(args.output/'raw-scores.npz',**raw)
    print(json.dumps(report['decision'],default=encode))


if __name__=='__main__':
    main()
