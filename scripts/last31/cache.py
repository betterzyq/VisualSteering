"""Read only the 600 archived calibration rows. No model or tokenizer construction."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from clk.data import digest, load_group, margins, read_head, require
from clk.fit import C, CONFIG, ROOT
from . import F, YES, NO


def binary(ids,yes=YES,no=NO):
    return np.where(ids==yes,1,np.where(ids==no,-1,0))


def normalize(states,w,eps):
    x = torch.as_tensor(states,dtype=torch.float32)
    return (w*(x*torch.rsqrt(x.square().mean(1,keepdim=True)+eps)).half()).float()


def project(x,rows,chunk):
    """rows may be a lazy safetensors slice."""
    size = rows.shape[0] if torch.is_tensor(rows) else rows.get_shape()[0]
    result = torch.empty((len(x),size),dtype=torch.float16)
    for i in range(0,size,chunk):
        result[:,i:i+chunk] = x@rows[i:i+chunk,:].float().T
    return result.float().numpy()


class Head:
    def __init__(self,path,spec):
        self.path = path
        self.w,self.rows,self.eps = spec
        self.axis = self.w.double().numpy()*(self.rows[0].double()-self.rows[1].double()).numpy()

    def vocab(self,states):
        with safe_open(self.path,framework='pt',device='cpu') as f:
            rows = f.get_slice('language_model.lm_head.weight')
            require(rows.get_shape()==[32064,4096],'Output head shape')
            return project(normalize(states,self.w,self.eps),rows,F['vocab_chunk'])

    def two(self,states):
        return margins(torch.as_tensor(states),self.w,self.rows,self.eps)


def verify_model(source,path):
    old = json.loads((ROOT/'docs/cross-layer/aggregate.json').read_text())
    require(digest(CONFIG)==F['parent_config_sha256']==old['protocol_sha256'] and
            F['tau']==old['tau'] and F['margin_threshold']==old['trigger_below']['margin'],
            'Frozen protocol mismatch')
    for old_key,key in [('layers','layers'),('seed','seed'),('folds','folds'),('rho','rho'),
                        ('protection_rank','projection_rank'),('edit_rank','edit_rank'),
                        ('fp16_relative_norm_tol','norm_tol'),('fp16_relative_projection_tol','projection_tol')]:
        require(C[old_key]==F[key],key)
    sig = json.loads((source/'run.json').read_text())['signature']
    model,runtime = sig['model'],sig['runtime']
    require(sig['git_sha']==C['stage2'] and not sig['git_dirty'] and
            sig['config_sha256']==digest(ROOT/'configs/stage2.json') and
            sig['manifests']['calibration.jsonl']==C['manifest_sha256']['calibration'] and
            model['revision']==C['revision'] and model['id']=='llava-hf/llava-1.5-7b-hf','Stage 2')
    require(runtime['layers']==32 and runtime['dtype']=='torch.float16' and
            runtime['layer_numbering']=='zero-based raw decoder block outputs before model final norm'
            and runtime['generation']==dict(do_sample=False,eos_token_id=2,max_new_tokens=5,
                                             num_beams=1,use_cache=True),'Runtime')
    gen = json.loads((path/'generation_config.json').read_text())
    require(set(gen)<=set('_from_model_config bos_token_id eos_token_id pad_token_id transformers_version'.split())
            and gen['eos_token_id']==2,'Unexpected generation constraints')
    index = json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
    key = 'language_model.lm_head.weight'
    layers = {int(k.split('.')[3]) for k in index if k.startswith('language_model.model.layers.')}
    require(layers==set(range(32)) and 'language_model.model.norm.weight' in index and
            [k for k in index if 'lm_head' in k]==[key] and set(index.values())==set(model['shards']),
            'Expected separate RMSNorm and bias-free output')
    for name,expected in model['shards'].items():
        if name!=index[key]:  # read_head verifies the final shard
            require(digest(path/name)==expected,'Shard digest mismatch '+name)
    spec = read_head(path,model)
    return old,Head(path/index[key],spec),spec,model


def load_calibration(source,path):
    old,head,spec,model = verify_model(source,path)
    rows = [json.loads(x) for x in (source/'calibration-scores.jsonl').read_text().splitlines()]
    files = [source/'cases/calibration'/(r['id'].replace(':','-')+'.pt') for r in rows]
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    # Only the historical hash index is needed, never image bytes or other QA splits.
    inventory = json.loads((source/'images.json').read_text())
    (d,signed),log,_ = load_group(source,'calibration',{r['image']:inventory[r['image']] for r in rows},{},spec)
    require(log==old['audit']['calibration'],'Calibration score or case digest changed')
    states,tokens,lengths = [],[],[]
    for row,file in zip(rows,files):
        case = torch.load(file,map_location='cpu',weights_only=True)
        require(case['id']==row['id'] and case['generated_token_ids']==row['generated_token_ids'],'Order')
        states.append(case['state'][31])
        tokens.append(case['generated_token_ids'][0])
        lengths.append(len(case['generated_token_ids']))
    H = torch.stack(states).double().numpy()
    require(np.array_equal(head.two(H),signed),'Margin alignment')
    nz = signed!=0
    require(nz.sum()==597 and np.all(np.sign(signed[nz])==d.pred[nz]),'Original margin parity')
    log.update(model=model,verified_shards=len(model['shards']),generation_lengths=Counter(lengths),
               multi_token_continuations=sum(n>1 for n in lengths),original_margin_ties=int((~nz).sum()),
               sign_nonzero_matches=int(nz.sum()),old_bounds={})
    distances = json.loads((ROOT/'docs/cross-layer/calibration-distances.json').read_text())
    for name,a in old['oof']['geometry'].items():
        energy = min(a[k]['trigger_energy']['min'] for k in ('FP','FN'))
        log['old_bounds'][name] = distances['errors'][name]['lower']['min']*np.sqrt(energy)
    return d,H,signed,np.array(tokens),head,log


def readout(logits,yes=YES,no=NO):
    token = logits.argmax(1)
    gap = np.partition(logits,-2,axis=1)[:,-2:]
    return token,gap[:,1]-gap[:,0],logits[:,yes]-logits[:,no]


def parity(logits,tokens,pred,signed,yes=YES,no=NO):
    raw,gap,margin = readout(logits,yes,no)
    answer = binary(tokens,yes,no)
    problems = {'first_id_mismatch':raw!=tokens,'mapping_mismatch':answer!=pred,
                'stored_nonbinary':answer==0,'replay_nonbinary':binary(raw,yes,no)==0,
                'two_row_disagreement':margin!=signed}
    failures = np.logical_or.reduce(list(problems.values()))
    report = {k:int(v.sum()) for k,v in problems.items()}
    report.update(top_ties=int((gap==0).sum()),aligned=int((~failures).sum()),
                  max_margin_error=float(abs(margin-signed).max()),passed=not failures.any())
    return report,np.flatnonzero(failures)
