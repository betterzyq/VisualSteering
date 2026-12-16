"""One calibration-only CPU replay. No decoder, full model or development inputs."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import time
START = time.perf_counter()
import argparse
import json
from pathlib import Path
import resource
import subprocess

import numpy as np
import torch

from clk.data import digest
from clk.fit import ROOT
from last31 import F,CONFIG31
from last31.cache import load_calibration,parity,readout
from last31.experiment import screen


def encode(x):
    if isinstance(x,np.generic):
        return x.item()
    raise TypeError(type(x))


def main():
    root = Path('/root/autodl-tmp')
    hist = root/'outputs/visualsteering'
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage2-dir',type=Path,default=hist/'stage2-coco-llava')
    p.add_argument('--model-dir',type=Path,default=root/'models/llava-1.5-7b-hf')
    p.add_argument('--old-scores',type=Path,default=hist/'cross-layer-kernel-cpu/raw-scores.npz')
    p.add_argument('--output',type=Path,default=hist/'conditional-last-block-pilot')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Choose a new output path')
    torch.set_num_threads(F['cpu_threads'])
    d,H,signed,tokens,head,audit = load_calibration(args.stage2_dir,args.model_dir)
    print('Verified calibration cache and head',flush=True)
    logits = head.vocab(H)
    check,failures = parity(logits,tokens,d.pred,signed)
    print('First token parity',check,flush=True)
    if len(failures):
        ids,gaps,values = readout(logits)
        report = dict(decision=dict(consider_cpu_development=False,reason='alignment_failed'))
        details = [dict(row=i,stored=tokens[i],argmax=ids[i],gap=gaps[i],margin=signed[i],
                        from_full=values[i],prediction=d.pred[i],failed=bool(i in failures)) for i in range(len(H))]
    else:
        report,details = screen(d,H,signed,head,logits,args.old_scores)
    report.update(audit=audit,parity=check,config_sha256=digest(CONFIG31),
                  code=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                  torch=str(torch.__version__),numpy=np.__version__)
    args.output.mkdir(mode=0o700,parents=True)
    with (args.output/'local-only.jsonl').open('x') as f:
        for row in details:
            print(json.dumps(row,allow_nan=False,default=encode),file=f)
    report.update(seconds=time.perf_counter()-START,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (args.output/'aggregate.json').write_text(json.dumps(report,allow_nan=False,default=encode,indent=2)+'\n')
    print(report['decision'],report['seconds'],report['peak_rss_kib'])


if __name__=='__main__':
    main()
