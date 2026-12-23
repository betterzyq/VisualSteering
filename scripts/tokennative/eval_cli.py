"""Run HulluEdit's own eval_chair.py with the same pinned DeCo evaluator."""
import json
import os
from pathlib import Path
import subprocess
import sys
from .prepare import verify,check,digest,load,dump,PANEL


def caption_rows(file,prior):
    check(digest(prior/'sampling.json')==PANEL,'Sampling order')
    ids = [int(Path(x).stem.split('_')[-1]) for x in load(prior/'sampling.json')]
    rows = [json.loads(line) for line in file.read_text().splitlines()]
    check([r['image_id'] for r in rows]==ids and len(ids)==len(set(ids))==500,'Generation order')
    check(all(r['caption'].strip() and '###' not in r['caption'] for r in rows),'Empty or truncated template')
    return rows


def run(repo,prior,out,arm,repeat):
    check(arm in ('base','hullu','tilt','revis'),'Arm')
    verify(repo)
    setup = load(out/'setup.json')
    check(digest(out/'paths.yaml')==setup['paths'] and
          digest(repo/'hulluedit/eval/generate_chair_captions.py')==setup['generator'],'Source or settings')
    work = out/'scoring'
    cache = work/'chair.pkl'
    receipts = load(work/'receipt.json')
    ext = prior/'external'
    code = repo/'hulluedit/eval/eval_chair.py'
    check(digest(cache)==receipts['cache'] and digest(code)==receipts['wrapper']
          and digest(ext/'chair.py')==receipts['deco'],'Scoring files')
    source = out/(arm+'.jsonl')
    rows = caption_rows(source,prior)
    if arm!='hullu':
        done = load(out/(arm+'.done.json'))
        check(done['captions']==digest(source) and done['steps']==digest(out/(arm+'.steps.jsonl')),'Receipt')
    else:
        log = (out/'hullu.log').read_text()
        check('Complete! Generated 500 captions' in log and '[ERROR]' not in log,'HulluEdit log')
    env = dict(os.environ,PYTHONHASHSEED='0',CUDA_VISIBLE_DEVICES='',NLTK_DATA=os.pathsep.join(
        [str(ext/'verified'),str(repo.parent/'Revis/utils')]))
    target = work/(arm+('.repeat' if repeat else '')+'.json')
    check(not target.exists(),'Destination exists')
    args = [sys.executable,str(code),'--input',str(source),'--output',str(target),
            '--cache',str(cache),'--chair-code-dir',str(ext),'--coco-annotations',str(work/'annotations')]
    proc = subprocess.run(args,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    (work/(target.stem+'.log')).write_text(proc.stdout)
    check(proc.returncode==0 and 'loaded evaluator from cache' in proc.stdout,'Author CLI')
    data = load(target)
    evaluated = data['full_chair_output']['sentences']
    check(data['num_samples']==len(rows) and
          [(i['image_id'],i['caption']) for i in evaluated]==[(r['image_id'],r['caption']) for r in rows],
          'Evaluated captions')
    if repeat:
        primary = load(work/(arm+'.json'))
        check(data==primary,'Author CLI reproducibility')
    else:
        dump(work/(arm+'.done.json'),dict(generated=digest(source),evaluated=digest(target)))
    print(arm,'repeat' if repeat else 'primary',data['overall_metrics'],flush=True)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4],sys.argv[5]=='repeat')
