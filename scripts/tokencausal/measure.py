"""Train-only cached CHAIR labels and component-paired trajectory scoring."""
import ast
from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
import re
import sys
import inflect
import nltk
import numpy as np
from transformers import AutoTokenizer
from . import load,save,stamp,require,digest,paths,groups,POOL
from .screen import indicators,first

ARMS = ['archive','clean','token','activation']


def parser(root,stage):
    meta = load(stage/'pool.json')['scorer']
    d = root/'visualsteering-upstream/Revis/utils'
    code,words = d/'chair.py',d/'synonyms.txt'
    require(digest(code)==meta['evaluator_sha256'] and digest(words)==meta['synonyms_sha256'],'CHAIR')
    nltk.data.path.insert(0,str(d))
    for name,sha in meta['punkt_tab_sha256'].items():
        require(digest(d/'tokenizers/punkt_tab/english'/name)==sha,'Tokenizer')
    tree = ast.parse(code.read_text())
    tree.body = [n for n in tree.body if getattr(n,'name',None) in ['CHAIR','singularize']]
    env = dict(nltk=nltk,os=os,DEFAULT_SYNONYMS_FILE=str(words),_chair_inflect_engine=inflect.engine())
    exec(compile(tree,str(code),'exec'),env)
    env['singularize'] = lru_cache(maxsize=40000)(env['singularize'])
    obj = env['CHAIR']([],None,str(words))
    return lru_cache(maxsize=8192)(obj.caption_to_words)


def caption(ids,label,tok,parse):
    text = tok.decode(list(ids),skip_special_tokens=True).strip()
    words = re.findall(r'\b\w+\b',text.casefold())
    trigrams = list(zip(words,words[1:],words[2:]))
    categories = parse(text)[1]
    true = set(label['instances'])
    hits = set(categories)&true
    h = sum(c not in label['union'] for c in categories)
    return np.array([h,len(categories),int(h>0),1,len(hits),len(true),len(words),
        len(ids)-int(ids[-1]==2),int(ids[-1]==2),len(trigrams)-len(set(trigrams)),len(trigrams)]),hits


RATIOS = dict(chair_i=(0,1),chair_s=(2,3),recall=(4,5),words=(6,3),
              tokens=(7,3),eos=(8,3),repetition=(9,10))


def totals(block):
    a = block.sum(0)
    return dict(**dict(zip(['h','mentions','bad_images','images','true','instances','words_total',
        'token_count','eos_count','repeated','trigrams'],a.tolist())),
        **{k:float(a[i]/max(a[j],1)) for k,(i,j) in RATIOS.items()})


def paired(table,ids,baseline='clean',pairs=None):
    unique,index = np.unique(ids,return_inverse=True)
    draws = np.random.default_rng(1219).integers(len(unique),size=(10000,len(unique)))
    # A matrix of component multiplicities keeps all four arms on the same bootstrap draws.
    weights = np.empty((len(draws),len(unique)),float)
    for i,row in enumerate(draws):
        weights[i] = np.bincount(row,minlength=len(unique))
    def samples(block):
        sums = np.zeros((len(unique),block.shape[1]))
        np.add.at(sums,index,block)
        a = weights@sums
        return {k:a[:,i]/np.maximum(a[:,j],1) for k,(i,j) in RATIOS.items()}
    all_scores = {k:samples(v) for k,v in table.items()}
    result = {}
    for name,control in pairs or [('activation',baseline),('token',baseline),('activation','token'),('clean','archive')]:
        base,other = totals(table[control]),totals(table[name])
        result[name+'_minus_'+control] = {k:dict(delta=other[k]-base[k],
            ci95=np.quantile(all_scores[name][k]-all_scores[control][k],[.025,.975]).tolist()) for k in RATIOS}
    return result


def summarize(stage,out,phase,parse,tok):
    rows = load(out/'rows.json')
    subset = groups(rows,phase)
    labels = load(stage/'labels.json')
    vocab = load(out/'vocab.json')
    keep = np.array([(r['split']=='fit')==(phase=='fit') for r in rows])
    v = np.load(out/'scores.npy')[keep]
    threshold = load(out/'screen.json')['threshold']
    folder = out/phase
    receipt = load(folder/'finished.json')
    require(receipt['signature']['screen']==digest(out/'screen.json'),'Lock')
    results = {k:[] for k in ARMS}
    counts,losses,trial = Counter(),Counter(),Counter()
    matched,steps = [],[]
    receipt_files = receipt.pop('files')
    for r,e in zip(subset,v):
        label = labels[str(r['id'])]
        pos = first(r['ids'],vocab,e,threshold)
        file = folder/(str(r['id'])+'.json')
        case = {}
        if file.name in receipt_files:
            require(digest(file)==receipt_files[file.name],'Receipt')
            case = load(file)
            require(pos==case['pos'],'Position')
            counts[case['status']]+=1
        success = case.get('status')=='ok'
        if 'trials' in case:
            chosen = {}
            for key,actions in case['trials'].items():
                last = actions[-1] if actions else {}
                trial[key+'_tested'] += int(bool(actions))
                trial[key+'_flipped'] += int(any(a['changed'] for a in actions))
                if last.get('safe'):
                    trial[key+'_accepted']+=1
                    chosen[key] = last
            if len(chosen)==2:
                matched.append(chosen)
            require(success==('protected' in chosen),'Write accounting')
        if success:
            before,forced,steered = [case[k] for k in ARMS[1:]]
            require(before[:pos+1]==r['ids'][:pos+1] and forced[:pos]==steered[:pos]==before[:pos]
                    and forced[pos]==steered[pos]==case['target']!=before[pos],'Token matching')
            require(all(len(a)<=128 and 2 not in a[:-1] for a in [before,forced,steered]),'Stop')
            losses['archived_replay_different']+=int(before!=r['ids'])
            losses['different_continuation']+=int(forced!=steered)
            losses['different_next']+=int(forced[pos+1:pos+2]!=steered[pos+1:pos+2])
            losses['with_later_token']+=int(len(forced)>pos+1)
            losses['trigger_unsupported']+=int(vocab[str(before[pos])]['label'] not in label['union'])
            steps.append(case)
        hits = {}
        for key in ARMS:
            ids = case[key] if success and key!='archive' else r['ids']
            value,hits[key] = caption(ids,label,tok,parse)
            results[key].append(value)
        for key,ref in [('activation','clean'),('activation','token'),('token','clean')]:
            name = key+'_vs_'+ref
            losses[name+'_lost']+=len(hits[ref]-hits[key])
            losses[name+'_gained']+=len(hits[key]-hits[ref])
            losses[name+'_fewer_h']+=int(results[key][-1][0]<results[ref][-1][0])
            losses[name+'_more_h']+=int(results[key][-1][0]>results[ref][-1][0])
    require(dict(counts)==receipt['counts'],'Counts')
    table = {k:np.stack(x) for k,x in results.items()}
    scores = {k:totals(x) for k,x in table.items()}
    a,b = scores['activation'],scores['clean']
    advance = len(steps)>=8 and not (a['chair_i']>b['chair_i'] and a['recall']<b['recall'])
    geometry = dict(matched=len(matched),trial=trial)
    if matched:
        for key in ['protected','free']:
            geometry[key] = {m:float(np.mean([s[key][m] for s in matched]))
                             for m in ('kl','eos','drift','chord','mass')}
    if steps:
        vals = [s['next_kl'] for s in steps if s['next_kl'] is not None]
        geometry.update(max_drift=max(s['trials']['protected'][-1]['drift'] for s in steps),
            mean_next_kl=float(np.mean(vals)) if vals else None,kv_layers=Counter(s['kv_layers'] for s in steps))
    return dict(receipt=receipt,scores=scores,geometry=geometry,changes=losses,advance=advance,
        screen=indicators(subset,vocab,v,labels,threshold),
        wrong_image=indicators(subset,vocab,np.roll(v,1,axis=0),labels,threshold),
        intervals=paired(table,[r['component'] for r in subset]))


def run(root,stage,out,phase):
    sig = stamp()
    require(digest(stage/'pool.json')==POOL and digest(stage/'labels.json')==
        load(stage/'pool.json')['inputs']['labels.json'],'Training metadata')
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    stats = summarize(stage,out,phase,parser(root,stage),tok)
    stats['signature'] = sig
    save(out/(phase+'-report.json'),stats)
    print(stats['scores'],stats['changes'],stats['geometry'],stats['advance'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
