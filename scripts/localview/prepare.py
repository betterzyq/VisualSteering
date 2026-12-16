"""Audit cached margins, revisions, set membership, and eligible inputs before GPU."""
import sys
import json
from collections import Counter
import numpy as np
from transformers import AutoProcessor
from clk.data import load as groups
from last31.cache import verify_model
from last31 import YES,NO
from paired.audit import object_ids
from . import C,GROUPS,Path,save,stamp,load,require,digest,paths,active


def prepare(root,previous,out):
    sig = stamp()
    out.mkdir(parents=True)
    source,model = paths(root)
    require(digest(previous/'split.json')==C['old_split'] and
            digest(previous/'A/mean.npy')==C['old_mean'],'Round eight')
    r8 = load(previous/'split.json')
    prev = sorted(r8['A']+r8['B'],key=lambda p:p['index'])
    old,_,_,_ = verify_model(source,model)
    data,audit = groups(source.parent,model)
    require(audit==old['audit'],'Archive mismatch')
    inv = load(source/'images.json')
    processor = AutoProcessor.from_pretrained(model,local_files_only=True)
    verified = set()
    stats = {}
    for group in GROUPS:
        d,m = data[group]
        hashes = set()
        rows = []
        for i,line in enumerate((source/(group+'-scores.jsonl')).read_text().splitlines()):
            r = json.loads(line)
            sha = inv[r['image']]['sha256']
            if sha not in hashes:
                require(sha not in verified and sha==digest(source/'images'/r['image']),'Hash or overlap')
                hashes.add(sha)
            token = r['generated_token_ids'][0]
            require(token==(YES if d.pred[i]==1 else NO) and
                    (m[i]==0 or np.sign(m[i])==d.pred[i]),'Baseline mismatch')
            row = dict(index=i,sha=sha,image=r['image'],prompt=r['prompt'],text=r['text'],
                       ids=object_ids(processor,r['text'],r['prompt']),length=r['input_tokens'],
                       cohort=r['cohort'],truth=r['label'],token=token,margin=float(m[i]))
            rows.append(row)
        if group=='calibration':
            require(len(prev)==568 and [rows[r['index']] for r in prev]==prev,'Cache differs from round eight')
        verified.update(hashes)
        file = out/(group+'.json')
        save(file,rows)
        stats[group] = dict(digest=digest(file),n=len(rows),images=len(hashes),
                            active=sum(map(active,rows)),ties=sum(r['margin']==0 for r in rows),
                            cohorts=Counter(r['cohort'] for r in rows))
    n = sum(a['active'] for a in stats.values())
    require(5*n<=C['max_prefill'] and 12*n+2<=C['max_tail'],'Budget')
    save(out/'audit.json',dict(signature=sig,groups=stats,unique_images=len(verified)))
    print(stats)


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
