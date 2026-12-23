"""Auditable paired comparisons from the official per-image DeCo output."""
import csv
import json
from pathlib import Path
import sys
from collections import Counter
import numpy as np
from tokenbeam.deco import counts,aggregate,DECO
from tokencausal.measure import paired
from .prepare import load,digest,dump,check
from .eval_cli import caption_rows

ARMS = ('base','hullu','tilt')
PAIRS = [('tilt','hullu'),('tilt','base'),('hullu','base')]


def instances(prior,work,ids):
    check(digest(prior/'external/chair.py')==DECO,'DeCo code')
    sys.path.insert(0,str(prior/'external'))
    from chair import synonyms_txt
    syn = {}
    for line in synonyms_txt.splitlines():
        words = line.strip().split(', ')
        for word in words:
            syn[word] = words[0]
    data = load(work/'annotations/instances_val2014.json')
    names = {x['id']:syn[x['name']] for x in data['categories']}
    labels = {i:set() for i in ids}
    for row in data['annotations']:
        i = row['image_id']
        if i in labels:
            labels[i].add(names[row['category_id']])
    return [labels[i] for i in ids]


def performance(data,inst):
    a = aggregate(data)
    total = data.sum(axis=0)
    return dict(a,instance_recall=aggregate(inst)['Recall'],mean_words=100*a['Len'],
                false_mentions=int(total[0]),mentions=int(total[1]),bad=int(total[2]),
                union_hits=int(total[4]),union_total=int(total[5]),
                instance_hits=int(inst[:,4].sum()),instance_total=int(inst[:,5].sum()))


def passes(new,other):
    return new['CHAIRi']<other['CHAIRi'] and new['CHAIRs']<other['CHAIRs'] and new['Recall']>other['Recall']


def partition(table,inst,items,interval,*,arms=ARMS,pairs=PAIRS):
    a = {k:v[interval] for k,v in table.items()}
    b = {k:v[interval] for k,v in inst.items()}
    n = len(a['base'])
    scores = {k:performance(a[k],b[k]) for k in arms}
    boot = paired(a,np.arange(n),pairs=pairs)
    iboot = paired(b,np.arange(n),pairs=pairs)
    result = dict(n=n,arms=scores,passes=passes(scores['tilt'],scores['hullu']),paired={},turnover={})
    for left,right in pairs:
        key = left+'_minus_'+right
        result['paired'][key] = {k:boot[key][k] for k in ('chair_i','chair_s','recall','words')}
        result['paired'][key]['instance_recall'] = iboot[key]['recall']
        stat = Counter()
        for l,r in zip(items[left][interval],items[right][interval]):
            def hall(row):
                return Counter(x[1] for x in row['mscoco_hallucinated_words'])
            def hits(row):
                return set(row['mscoco_generated_words']) & set(row['mscoco_gt_words'])
            x,y = hall(l),hall(r)
            stat['fixed']+=int(bool(y) and not x)
            stat['introduced']+=int(bool(x) and not y)
            stat['removed']+=sum((y-x).values())
            stat['added']+=sum((x-y).values())
            stat['union_gained']+=len(hits(l)-hits(r))
            stat['union_lost']+=len(hits(r)-hits(l))
            stat['changed']+=int(l['caption']!=r['caption'])
        check(stat['fixed']-stat['introduced']==scores[right]['bad']-scores[left]['bad'] and
              stat['removed']-stat['added']==scores[right]['false_mentions']-scores[left]['false_mentions'] and
              stat['union_gained']-stat['union_lost']==scores[left]['union_hits']-scores[right]['union_hits'],
              'Paired accounting')
        result['turnover'][key] = dict(stat)
    return result


def analyze(prior,out,*,arms=ARMS,pairs=PAIRS):
    work = out/'scoring'
    table,inst,items = {},{},{}
    summary = dict(source=load(out/'setup.json')['source'],panel=load(out/'setup.json')['panel'],
                   scorer=load(work/'receipt.json'),runs={})
    for arm in arms:
        file = work/(arm+'.json')
        target = out/(arm+'.jsonl')
        receipts = load(work/(arm+'.done.json'))
        check(receipts['generated']==digest(target) and receipts['evaluated']==digest(file)
              and load(file)==load(work/(arm+'.repeat.json')),'Output provenance')
        data = load(file)
        rows = caption_rows(target,prior)
        if arm=='base':
            truth = instances(prior,work,[r['image_id'] for r in rows])
        items[arm] = records = data['full_chair_output']['sentences']
        table[arm] = np.array([counts(row) for row in records])
        check(aggregate(table[arm])==data['overall_metrics'],'Official metrics')
        inst[arm] = table[arm].copy()
        for i,(row,ref) in enumerate(zip(records,truth)):
            check(ref<=set(row['mscoco_gt_words']) and
                  set(row['mscoco_gt_words'])==set(items['base'][i]['mscoco_gt_words']),'References')
            inst[arm][i,4:6] = len(ref & set(row['mscoco_generated_words'])),len(ref)
        summary['runs'][arm] = receipts
        if arm!='hullu':
            steps = [json.loads(line) for line in (out/(arm+'.steps.jsonl')).read_text().splitlines()]
            check(len(steps)==500,'Step logs')
            if arm=='base':
                prompts = [s['prompt'] for s in steps]
            check([s['prompt'] for s in steps]==prompts and len(set(prompts))==1,'Prompt')
            summary['runs'][arm]['steps'] = {k:sum(s[k] for s in steps) for k in
                ('tokens','seconds','attempts','accepted','local_change','context_actions') if k in steps[0]}
    for name,idx in [('combined',slice(None)),('pilot',slice(0,100)),('remaining',slice(100,None))]:
        summary[name] = partition(table,inst,items,idx,arms=arms,pairs=pairs)
    return summary


if __name__=='__main__':
    prior,out = map(Path,sys.argv[1:3])
    report = analyze(prior,out)
    if sys.argv[3]=='check':
        check(report==load(out/'report.json'),'Recompute')
    else:
        dump(out/'report.json',report)
        with (out/'metrics.csv').open('x',newline='') as f:
            fields = ['panel','arm','n','CHAIRi_pct','CHAIRs_pct','Recall_pct','instance_recall_pct','mean_words']
            w = csv.writer(f,lineterminator='\n')
            w.writerow(fields)
            for name in ['combined','pilot','remaining']:
                part = report[name]
                for k,v in part['arms'].items():
                    w.writerow([name,k,part['n'],*[round(100*v[i],5) for i in
                        ('CHAIRi','CHAIRs','Recall','instance_recall')],round(v['mean_words'],3)])
    print('Tilt wins all three:',report['combined']['passes'])
