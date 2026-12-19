"""Score only after the from-prompt run ends. Compare common prefixes and new decisions."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from transformers import AutoTokenizer
from . import load,save,digest,stamp,require,paths,POOL,groups
from .measure import caption,parser,totals,paired
from .live import MODES
from .screen import first


def run(root,s,out):
    sig = stamp()
    folder = out/'live'
    receipt = load(folder/'finished.json')
    require(digest(out/'live-input.json')==receipt['signature']['manifest'] and
            digest(out/'screen.json')==receipt['signature']['gate'],'Signature')
    require(digest(s/'pool.json')==POOL and digest(s/'labels.json')==
        load(s/'pool.json')['inputs']['labels.json'],'Labels')
    parse = parser(root,s)
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    labels,vocab = load(s/'labels.json'),load(out/'vocab.json')
    rows = groups(load(out/'rows.json'),'review')
    data = load(out/'live-input.json')['images']
    ev = np.load(out/'scores.npy')
    results = []
    for key,sha in sorted(receipt.pop('files').items()):
        require(digest(folder/key)==sha and len(results)==int(key[:-5]),'Batch')
        results.extend(load(folder/key))
    require(len(rows)==len(results)==len(data)==325,'Complete')
    history = Counter()
    counts = {k:Counter() for k in MODES[1:]}
    table = {k:[] for k in MODES}
    for r,item,res in zip(rows,data,results):
        require(item['sha']==r['sha'],'Match')
        label = labels[str(r['id'])]
        events = res['events']
        feature = ev[item['idx']]
        old_t = first(r['ids'],vocab,feature,-2)
        pos = first(res['base'],vocab,feature,-2)
        require(pos==(events[0]['t'] if events else None),'First trigger')
        history['base_archive_diff']+=int(res['base']!=r['ids'])
        history['old_alert']+=int(old_t is not None)
        history['live_alert']+=int(pos is not None)
        history['same_first_alert']+=int(pos is not None and pos==old_t and res['base'][pos]==r['ids'][pos])
        history['one_three_diff']+=int(res['one']!=res['three'])
        history['checks_'+str(len(events))]+=1
        true = {}
        for key in MODES:
            seq = res[key]
            require(0<len(seq)<=128 and 2 not in seq[:-1],'Sequence')
            val,true[key] = caption(seq,label,tok,parse)
            table[key].append(val)
            if key=='base':
                continue
            a = counts[key]
            checks = events[:1] if key=='one' else events
            wins = [v for v in checks if v['status']=='ok']
            a['checks']+=len(checks)
            a['actions']+=len(wins)
            a['written_images']+=int(bool(wins))
            a['lost']+=len(true['base']-true[key])
            a['gained']+=len(true[key]-true['base'])
            a['fewer_h']+=int(val[0]<table['base'][-1][0])
            a['more_h']+=int(val[0]>table['base'][-1][0])
            for event in checks:
                idx = vocab[str(event['original'])]
                require(feature[idx['idx']]< -2,'Eligibility')
                a['status_'+event['status']]+=1
                if event['status']=='ok':
                    require(seq[event['t']]==event['selected']!=event['original'] and event['safe'],'Write')
                    a['alert_supported']+=int(idx['label'] in label['union'])
            if not wins:
                require(seq==res['base'],'No changes')
    arrays = {k:np.stack(a) for k,a in table.items()}
    stats = dict(signature=sig,receipt=receipt,history=history,changes=counts,
       scores={k:totals(a) for k,a in arrays.items()},
       intervals=paired(arrays,[r['component'] for r in rows],
                        pairs=[('one','base'),('three','base'),('three','one')]))
    save(out/'online.json',stats)
    print(history,counts,stats['scores'])


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
