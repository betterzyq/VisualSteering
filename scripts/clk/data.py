"""Read-only QA cache checks. Retain only the two input layers and signed margin."""
from collections import Counter
from hashlib import sha256
import json
import numpy as np
import torch
from safetensors import safe_open

from .fit import C, ROOT, GROUPS, Training


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def require(ok,why):
    if not ok:
        raise ValueError(why)


def check_split(a,b):
    require(not (a[0]&b[0] or a[1]&b[1]),'Shared calibration and evaluation images')


def read_head(path,model):
    index = json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
    key = 'language_model.lm_head.weight'
    norm = 'language_model.model.norm.weight'
    shard = path/index[key]
    require(index[key]==index[norm] and digest(shard)==model['shards'][shard.name],
            'Unexpected output shard')
    with safe_open(shard,framework='pt',device='cpu') as f:
        w = f.get_tensor(norm)
        head = f.get_slice(key)
        rows = torch.cat([head[k:k+1,:] for k in (C['answer_ids']['yes'],C['answer_ids']['no'])])
    eps = json.loads((path/'config.json').read_text())['text_config']['rms_norm_eps']
    require(eps==1e-5 and rows.shape==(2,4096) and w.shape==(4096,), 'Unexpected RMSNorm or head')
    return w.half(),rows.float(),eps


def margins(states,w,head,eps):
    x = states.float()
    normalized = (x*torch.rsqrt(x.square().mean(dim=1,keepdim=True)+eps)).half()
    logits = ((w*normalized).float()@head.float().T).half().double().numpy()
    return logits[:,0]-logits[:,1]


def margin_parity(est,stored):
    diff = abs(est-stored)
    disagree = int((np.sign(est)!=np.sign(stored)).sum())
    return dict(rows=len(diff),exact=int((diff==0).sum()),max_error=diff.max(),
                mae=diff.mean(),sign_mismatches=disagree,
                verified=bool(not disagree and diff.max()<=C['margin_max_abs_error']))


def load_group(path,group,inventory,archive,head):
    # The calibration manifest contains a larger, unused tail. Only load scored cases.
    m = path/'manifests'/(group+'.jsonl')
    require(digest(m)==C['manifest_sha256'][group],'Manifest hash mismatch')
    limits = C['counts_TP_TN_FP_FN'][group]
    with m.open() as f:
        manifest = [json.loads(next(f)) for _ in range(sum(limits))]
    score_file = path/(group+'-scores.jsonl')
    rows = [json.loads(line) for line in score_file.open()]
    require(len(rows)==len(manifest)==len({r['id'] for r in rows}), 'Unexpected score coverage')
    tensors,hashes,stored = [],set(),[]
    counts = Counter()
    cache_hash = sha256()
    for row,meta in zip(rows,manifest):
        file = path/'cases'/group/(row['id'].replace(':','-')+'.pt')
        cache_hash.update(bytes.fromhex(digest(file)))
        entry = torch.load(file,map_location='cpu',weights_only=True)
        state = entry.pop('state')
        require(meta.items()<=entry.items()<=row.items() and row['status']=='ok','Case identity')
        require(state.shape==(32,4096) and state.dtype==torch.float16 and
                torch.isfinite(state).all().item(),'Invalid raw block outputs')
        require(row['read_position']==row['input_tokens']-1 and row['image_tokens']==576 and
                row['read_token_id']==29901 and row['prompt']==
                'USER: <image>\n'+row['text']+' Please answer yes or no. ASSISTANT:', 'Prefill mismatch')
        img = inventory[row['image']]
        require(img['image_id']==row['image_id'],'Image ID')
        hashes.add(img['sha256'])
        require(row['prediction'] in C['answer_ids'] and row['label'] in C['answer_ids'],'Nonbinary')
        name = ('T' if row['prediction']==row['label'] else 'F')+('P' if row['prediction']=='yes' else 'N')
        require(name==row['cohort'],'Wrong cohort')
        counts[name]+=1
        if group!='calibration':
            saved = archive[row['id']]
            require(saved['generated_token_ids']==row['generated_token_ids'] and
                    saved['prompt']==row['prompt'] and saved['image_sha256']==img['sha256'],
                    'Stage 5 QA mismatch')
            stored.append(saved['yes_no_logit_margin'])
        tensors.append(state[C['layers']])
    require([counts[k] for k in GROUPS]==limits,'Unexpected confusion counts')
    raw = torch.stack(tensors)
    def column(k):
        return np.array([r[k] for r in rows])
    d = Training(column('image_id'),column('text'),np.where(column('label')=='yes',1,-1),
                 np.where(column('prediction')=='yes',1,-1),raw[:,0].double().numpy(),raw[:,1].double().numpy())
    ids = set(d.ids)
    require(len(ids)==len(hashes)==(80 if group=='development-pairs' else len(rows)//2),
            'Image coverage')
    if group=='development-pairs':
        pair = column('pair_id')
        require(len(set(pair))==40 and all(len(set(d.q[pair==i]))==1 and
                sorted(d.y[pair==i])==[-1,1] for i in set(pair)),'Bad pair')
    else:
        require(all(sorted(d.y[d.ids==i])==[-1,1] for i in ids),'Missing image question')
    signed = margins(raw[:,2],*head)
    audit = dict(rows=len(rows),images=len(ids),counts=counts,categories=len(set(column('category_id'))),
                 questions=len(set(d.q)),scores_sha256=digest(score_file),cache_digest=cache_hash.hexdigest(),
                 sign_vs_prediction_mismatches=int((np.sign(signed)!=d.pred).sum()))
    if stored:
        audit['parity'] = margin_parity(signed,np.array(stored))
    return (d,signed),audit,(ids,hashes)


def load(root,model):
    torch.set_num_threads(4)
    path = root/'stage2-coco-llava'
    old = root/'stage5-development'
    s = json.loads((path/'run.json').read_text())['signature']
    b = json.loads((old/'baseline.json').read_text())
    require(s['git_sha']==C['stage2'] and not s['git_dirty'] and
            s['model']['revision']==C['revision'] and
            s['config_sha256']==digest(ROOT/'configs/stage2.json') and
            all(s['manifests'][k+'.jsonl']==v for k,v in C['manifest_sha256'].items()),
            'Unexpected Stage 2 signature')
    require(b['signature']['git_sha']==C['stage5'] and not b['signature']['git_dirty'] and
            b['signature']['model']==s['model'] and b['answer_ids']==C['answer_ids'] and
            b['status']=='passed' and b['stage2_qa_token_parity']==480,'Unexpected Stage 5 signature')
    archive = {}
    for line in (old/'baseline/results.jsonl').open():
        if '"yes_no_logit_margin"' in line:
            row = json.loads(line)
            if row['task']=='qa':
                archive[row['id']] = row
    require(len(archive)==480,'Incomplete archived margins')
    inventory = json.loads((path/'images.json').read_text())
    head = read_head(model,s['model'])
    data,audit,seen = {},{},{}
    for k in C['manifest_sha256']:
        data[k],audit[k],seen[k] = load_group(path,k,inventory,archive,head)
        if k!='calibration':
            check_split(seen['calibration'],seen[k])
            unseen = ~np.isin(data[k][0].q,data['calibration'][0].q)
            audit[k].update(unseen_questions=len(set(data[k][0].q[unseen])),unseen_rows=int(unseen.sum()))
    require(all(a<=b for a,b in zip(seen['development-pairs'],seen['development'])),
            'Unexpected paired images')
    return data,audit
