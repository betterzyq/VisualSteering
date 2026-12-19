"""Post-generation token ambiguity audit. Never imported by the decoder."""
from collections import Counter
from pathlib import Path
import sys
from transformers import AutoTokenizer
from . import stamp,require,load,save,paths,groups,digest,POOL
from .measure import parser


def end(pieces,p):
    if p+1==len(pieces):
        return None
    nxt = pieces[p+1]
    return bool(nxt=='</s>' or nxt.startswith('▁') or (nxt and nxt[0] in '.,:!?;()[]"\n'))


def run(root,stage,out):
    sig = stamp()
    require(digest(stage/'pool.json')==POOL and digest(stage/'labels.json')==
        load(stage/'pool.json')['inputs']['labels.json'],'Training labels')
    vocab = load(out/'vocab.json')
    labels = load(stage/'labels.json')
    tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
    parse = parser(root,stage)
    report = {}
    for phase in ['fit','review']:
        rows = groups(load(out/'rows.json'),phase)
        base = out/phase
        receipt = load(base/'finished.json')
        counts = Counter()
        for r in rows:
            f = base/(str(r['id'])+'.json')
            if f.name not in receipt['files']:
                continue
            require(digest(f)==receipt['files'][f.name],'Trial')
            trial = load(f)
            if trial['status']!='ok':
                continue
            p = trial['pos']
            origin = trial['clean'][p]
            label = vocab[str(origin)]['label']
            unsupported = label not in labels[str(r['id'])]['union']
            def mentions(key):
                return parse(tok.decode(trial[key],skip_special_tokens=True).strip())[1].count(label)
            before,after = mentions('clean'),mentions('activation')
            is_word = end(tok.convert_ids_to_tokens(trial['clean']),p)
            counts['n']+=1
            counts['unsupported_label']+=int(unsupported)
            counts['unresolved_end']+=int(is_word is None)
            counts['fragment']+=int(is_word is False)
            counts['absent_category']+=int(not before)
            counts['fragment_and_absent']+=int(not before and is_word is False)
            counts['word_and_absent']+=int(not before and is_word is True)
            counts['word_and_unsupported_mention']+=int(is_word is True and unsupported and before>0)
            counts['word_unsupported_decline']+=int(is_word is True and unsupported and before>after)
            counts['unsupported_persists']+=int(unsupported and before>0 and after>0)
            counts['supported_decline']+=int(not unsupported and before>after)
        report[phase] = counts
    print(report)
    save(out/'boundaries.json',dict(signature=sig,groups=report))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
