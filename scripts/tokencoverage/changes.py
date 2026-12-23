"""Post-hoc paired state audit. Never used to select or change a beam."""
from collections import Counter
from pathlib import Path
import sys
from transformers import AutoTokenizer
from tokenbeam import load,save,require,paths,digest
from tokenbeam.score import records
from tokencausal.measure import parser

ARMS = ('base','tilt','risk')


def analyze(refs,streams,decode,parse):
    states = Counter()
    changed = {}
    for ref,*seqs in zip(refs,*streams):
        labels = [set(parse(decode(seq))[1]) for seq in seqs]
        errors = [s.difference(ref['union']) for s in labels]
        state = ''.join(str(int(bool(s))) for s in errors)
        states[state] += 1
        if state[1]==state[2]:
            continue
        a,b = seqs[1:]
        pos = next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
        src,dst = labels[1:]
        lost = src-dst
        added = dst-src
        item = changed.setdefault(state,Counter())
        item['n']+=1
        item['first_difference_second_half']+=int(pos>=32)
        item['lost_instance']+=int(bool(lost.intersection(ref['instances'])))
        item['lost_supported']+=int(bool(lost.intersection(ref['union'])))
        item['new_unsupported']+=int(bool(added.difference(ref['union'])))
    return dict(state_order=list(ARMS),states=states,changed=changed)


def run(root,stage,work):
    ref = load(work/'references.json')
    results = load(work/'results.json')
    require(digest(work/'references.json')==results['reference_hash'],'Reference drift')
    streams = [records(work,k)[0] for k in ARMS]
    require(all(len(s)==len(ref['items']) for s in streams),'Lengths')
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    report = analyze(ref['items'],streams,lambda x:tok.decode(x,skip_special_tokens=True).strip(),parser(root,stage))
    for i,k in enumerate(ARMS):
        require(sum(n for state,n in report['states'].items() if state[i]=='1')==
                results['arms'][k]['bad_images'],'State drift')
    return report


if __name__=='__main__':
    work = Path(sys.argv[3])
    result = run(*map(Path,sys.argv[1:4]))
    if sys.argv[4]=='check':
        require(load(work/'changes.json')==result,'Audit drift')
    else:
        save(work/'changes.json',result)
    print(result)
