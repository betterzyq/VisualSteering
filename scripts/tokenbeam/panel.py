"""Separate caption metadata sampling from post-generation scoring."""
from pathlib import Path
import hashlib
import json
import random
import sys
from zipfile import ZipFile
from collections import Counter,defaultdict
from transformers import AutoTokenizer
from evidence.probe import class_index
from tokencausal import POOL,FIT
from tokencausal.measure import parser
from tokencausal.screen import encode
from tokenbench import ROWS
from tokenbench.prefixcheck import occurrences
from tokenbench.fit import lexicon
from tokenbench.steer import LEX
from . import stamp,load,save,digest,require,paths,source


def samples(images):
    names = {a['id']:'val2014/'+a['file_name'] for a in images}
    require(len(names)==40504 and len(names)==len(images),'COCO val2014')
    return [names[k] for k in random.Random(0).sample(list(names),500)]


def prepare(root,s,e,old,b,out,archive,phase):
    sig = stamp()
    require(digest(s/'pool.json')==POOL and digest(e/'fit.json')==FIT and
            digest(e/'presence.pt')==load(e/'fit.json')['model'] and
            digest(e/'study.json')==load(e/'vision.json')['study'],'Model')
    require(digest(old/'rows.json')==ROWS and digest(b/'lex.json')==LEX,'Lexical inputs')
    annotation = root/'DATA/coco2014-annotations/annotations_trainval2014.zip'
    require(digest(annotation)==load(s/'pool.json')['scorer']['annotations_archive_sha256'],'Metadata')
    with ZipFile(annotation) as z:
        ordered = samples(json.loads(z.read('annotations/captions_val2014.json'))['images'])
    if phase=='pilot':
        out.mkdir(parents=True)
        save(out/'sampling.json',ordered)
        tok = AutoTokenizer.from_pretrained(paths(root)[1],local_files_only=True)
        study = load(e/'study.json')
        cls = class_index(study)
        labels = {v:cls[int(k)] for k,v in study['categories'].items()}
        pairs = defaultdict(Counter)
        for _,p,t,c in occurrences(load(old/'rows.json'),tok,parser(root,s)):
            pairs[(p,t)][c]+=1
        both = lexicon(pairs,labels)
        ids = load(b/'lex.json')
        context = defaultdict(dict)
        for p,t in pairs:
            if str(t) not in ids and str((p,t)) in both:
                context[p][t]=both[str((p,t))]['idx']
        save(out/'context.json',context)
        save(out/'lex.json',ids)
    else:
        from .score import expand
        gate = load(out/'pilot/gate.json')
        require(phase=='extension' and gate['expand'] and expand(gate['arms']),'Expansion gate')
    require(ordered==load(out/'sampling.json') and digest(out/'lex.json')==LEX,'Order')
    work = out/phase
    (work/'1/images/val2014').mkdir(parents=True)
    chosen = ordered[:100] if phase=='pilot' else ordered[100:]
    rows = []
    seen = set(load(e/'hashes.json'))|set(load(e/'study.json')['exclude'])
    if phase=='extension':
        seen.update(r['sha'] for r in load(out/'pilot/rows.json'))
    for parent in (old,):
        seen.update(r['sha'] for r in load(parent/'rows.json'))
    with ZipFile(archive) as z:
        for i,name in enumerate(chosen):
            require(name.startswith('val2014/COCO_val2014_') and Path(name).parent==Path('val2014'),'Path')
            raw = z.read(name)
            key = hashlib.sha256(raw).hexdigest()
            require(key not in seen,'Image overlap')
            seen.add(key)
            row = dict(idx=i,block=1,sha=key,image=name)
            with source(work,row).open('xb') as f:
                f.write(raw)
            rows.append(row)
    save(work/'rows.json',rows)
    meta = dict(signature=sig,rows=digest(work/'rows.json'),order=digest(out/'sampling.json'),
                context=digest(out/'context.json'),lex=LEX,fit=FIT,images=len(rows))
    save(work/'prepare.json',meta)
    print(meta,flush=True)
    if phase=='pilot':
        encode(root,work,e,work)


if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:-1]),sys.argv[-1])
