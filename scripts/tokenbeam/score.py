"""Paired post-generation CHAIR, unique instance recall and auxiliary corpus BLEU."""
from collections import defaultdict
from pathlib import Path
import json
import sys
from zipfile import ZipFile
import numpy as np
from nltk.tokenize import TreebankWordTokenizer
from nltk.translate.bleu_score import corpus_bleu
from transformers import AutoTokenizer
from stage2_data import image_id
from tokencausal import POOL
from tokencausal.measure import parser,caption,totals,paired
from . import paths,require,digest,save,load,ARMS
from .run import BATCH,ORDER


def references(root,stage,rows,parse):
    file = root/'DATA/coco2014-annotations/annotations_trainval2014.zip'
    require(digest(stage/'pool.json')==POOL and digest(file)==
            load(stage/'pool.json')['scorer']['annotations_archive_sha256'],'Annotations')
    keys = [image_id(r['image']) for r in rows]
    labels = {k:dict(instances=set(),union=set(),captions=[]) for k in keys}
    with ZipFile(file) as z:
        info = json.loads(z.read('annotations/instances_val2014.json'))
        names = parse.__wrapped__.__self__.inverse_synonym_dict
        cats = {c['id']:names[c['name']] for c in info['categories']}
        for a in info['annotations']:
            k = a['image_id']
            if k in labels:
                labels[k]['instances'].add(cats[a['category_id']])
        del info
        for a in json.loads(z.read('annotations/captions_val2014.json'))['annotations']:
            k = a['image_id']
            if k in labels:
                labels[k]['union'].update(parse(a['caption'])[1])
                labels[k]['captions'].append(a['caption'])
    for ref in labels.values():
        ref['union'].update(ref['instances'])
        require(len(ref['captions'])>=5,'Reference captions')
    return [labels[k] for k in keys]


def records(work,name):
    folder = work/name
    receipt = load(folder/'finished.json')
    meta = receipt['signature']
    require(meta==load(folder/'started.json') and meta['arm']==name and
            meta['panel']==digest(work/'rows.json') and meta['beams']==3,'Run')
    result = []
    n = len(load(work/'rows.json'))
    for i in range(0,n,BATCH):
        f = folder/f'{i:04d}.json'
        require(digest(f)==receipt['files'][f.name],'Generated file')
        batch = load(f)
        require(len(batch)==min(BATCH,n-i) and all(0<len(r['ids'])<=64 and 2 not in r['ids'][:-1] for r in batch),
                'Batch size or stop')
        result.extend(r['ids'] for r in batch)
    return result,{k:receipt[k] for k in ['seconds','peak','stats','signature']}


def expand(arms):
    a,b = arms['tilt'],arms['base']
    return a['chair_i']<b['chair_i'] and a['chair_s']<=b['chair_s'] and a['recall']>=b['recall']-.01


def evaluate(root,stage,out,phase,names=ARMS):
    cut = {'pilot':slice(0,100),'remaining':slice(100,500),'combined':slice(0,500)}[phase]
    roles = {'pilot':['pilot'],'remaining':['extension'],'combined':['pilot','extension']}
    folders = [out/k for k in roles[phase]]
    require(digest(out/'sampling.json')==ORDER,'Panel')
    rows = [r for folder in folders for r in load(folder/'rows.json')]
    n = len(rows)
    require(n==cut.stop-cut.start and [r['image'] for r in rows]==load(out/'sampling.json')[cut],
            'Order')
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    parse = parser(root,stage)
    labels = references(root,stage,rows,parse)
    path = root/'outputs/visualsteering/stage6-shared/chair/manifest.jsonl'
    old = {json.loads(line)['image_sha256'] for line in path.read_text().splitlines()}
    result = dict(n=n,historical_overlap=sum(r['sha'] in old for r in rows),arms={},runs={},differences={})
    tokenizer = TreebankWordTokenizer()
    def words(text):
        return tokenizer.tokenize(text.strip().lower())
    refs = [[words(x) for x in r['captions']] for r in labels]
    table,streams = {},{}
    for name in names:
        cases = [records(f,name) for f in folders]
        streams[name] = seqs = [r for x,_ in cases for r in x]
        result['runs'][name] = [m for _,m in cases]
        counts,hyps = [],[]
        for ids,ref in zip(seqs,labels):
            text = tok.decode(ids,skip_special_tokens=True).strip()
            require(text and '###' not in text,'Unexpected template terminator or empty answer')
            v,_ = caption(ids,ref,tok,parse)
            counts.append(v)
            hyps.append(words(text))
        table[name] = np.stack(counts)
        result['arms'][name] = dict(totals(table[name]),bleu4=float(corpus_bleu(refs,hyps)))
    if tuple(names)==ARMS:
        pairs = [('tilt',k) for k in names if k!='tilt']+[('sphere','base'),('direct','base')]
        result['paired'] = paired(table,np.arange(n),pairs=pairs)
        for a,b in pairs:
            delta = table[a]-table[b]
            result['differences'][a+'_minus_'+b] = dict(
                changed=sum(x!=y for x,y in zip(streams[a],streams[b])),
                fixed=int((delta[:,2]<0).sum()),hurt=int((delta[:,2]>0).sum()),
                hits_gained=int(delta[:,4].clip(min=0).sum()),hits_lost=int((-delta[:,4]).clip(min=0).sum()))
        result['direction'] = expand(result['arms'])
        if phase=='pilot':
            result['expand'] = result['direction']
            gate = load(out/'pilot/gate.json')
            require(gate['expand']==result['expand'] and all(gate['arms'][k]==result['arms'][k]
                   for k in ['tilt','base']),'Gate changed')
    return result


if __name__=='__main__':
    root,stage,out = map(Path,sys.argv[1:4])
    phase = sys.argv[4]
    report = evaluate(root,stage,out,phase)
    (out/phase).mkdir(exist_ok=True)
    path = out/phase/'results.json'
    if sys.argv[5]=='check':
        require(report==load(path),'Reproducibility')
    else:
        save(path,report)
    print(phase,report['n'],report['direction'])
    for k,m in report['arms'].items():
        print(k,m['h'],m['mentions'],*[round(100*m[key],2) for key in ['chair_i','chair_s','recall','bleu4']],round(m['tokens'],2))
