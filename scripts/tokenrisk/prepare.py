"""Reconcile all 1,400 prior training and development questions without reading test cases."""
from pathlib import Path
import sys
from transformers import AutoProcessor
from last31.cache import verify_model
from localview.extension import inputs,summarize
from llava_runtime import user_prompt
from paired.audit import object_ids
from . import C,ROOT,GROUPS,active,paths,save,load,stamp,require,digest


def prepare(base,prior,out):
    sig = stamp()
    out.mkdir(parents=True)
    source,model = paths(base)
    for fn,key in [('audit.json','prior_audit'),('extension-report.json','prior_extension')]:
        require(digest(prior/fn)==C[key],'Round 9')
    old,_,_,_ = verify_model(source,model)
    audit = load(prior/'audit.json')
    proc = AutoProcessor.from_pretrained(model,local_files_only=True)
    inventory = load(source/'images.json')
    ids,hashes,groups = set(),set(),{}
    for group in GROUPS:
        if group!='extension':
            f = prior/(group+'.json')
            require(digest(f)==audit['groups'][group]['digest'],'Input archive')
            rows = load(f)
            for r in rows:
                r['tie'] = r['margin']==0
        else:
            meta = inputs(source,prior)
            trials = [load(prior/'extension'/('trial-%04d.json'%i)) for i in range(len(meta))]
            require(summarize(meta,trials)['metrics']==load(prior/'extension-report.json')['metrics'],'Replay')
            rows = []
            for i,(a,t) in enumerate(zip(meta,trials)):
                require(t['index']==i+600,'Order')
                rows.append(dict(index=i+600,image=a['image'],text=a['text'],truth=a['label'],
                    sha=inventory[a['image']]['sha256'],prompt=user_prompt(proc,a['text']+
                    ' Please answer yes or no.',True),**t['base']))
        seen,keys = set(),set()
        for r in rows:
            img = inventory[r['image']]
            require(img['sha256']==r['sha'] and img['image_id'] not in ids and r['sha'] not in hashes,'Overlap')
            if r['sha'] not in seen:
                require(digest(source/'images'/r['image'])==r['sha'],'Image file changed')
                seen.add(r['sha'])
                keys.add(img['image_id'])
            r['ids'] = object_ids(proc,r['text'],r['prompt'])
        ids.update(keys)
        hashes.update(seen)
        require(len(keys)==len(seen)==len(rows)//2,'Set size')
        f = out/(group+'.json')
        save(f,rows)
        groups[group]=dict(n=len(rows),active=sum(map(active,rows)),images=len(keys),digest=digest(f))
    require(len(hashes)==700 and sum(g['active'] for g in groups.values())==336,'Counts')
    save(out/'audit.json',dict(signature=sig,groups=groups,unique_images=len(ids)))
    print(groups)


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
