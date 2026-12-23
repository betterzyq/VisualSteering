"""Descriptive equal-prefix re-scoring. Never used to decide the outcome."""
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer
from .prepare import check,dump,load,digest
from .revis_run import panel,install_imports
from .revis_panel import verify_revis


def evaluate(root,out):
    repo = root/'visualsteering-upstream/Revis'
    verify_revis(repo)
    install_imports(repo)
    from utils.chair import CHAIR
    work = out/'revis'
    main = load(work/'summary.json')
    ids = [int(Path(x['image']).stem.split('_')[-1]) for x in panel(work)]
    obj = CHAIR(ids,str(out/'scoring/annotations'))
    obj.get_annotations()
    tok = AutoTokenizer.from_pretrained(root/'models/llava-1.5-7b-hf',local_files_only=True)
    streams = {}
    for name in ['revis','base','tilt']:
        path, = (work/name).glob('chair/*/chair_captions.jsonl')
        check(digest(path)==main['runs'][name]['captions'],'Predictions')
        streams[name] = [tok.encode(json.loads(line)['caption'],add_special_tokens=False)
                         for line in path.read_text().splitlines()]
    report = {}
    for left,right in [('revis','base'),('tilt','revis'),('tilt','base')]:
        a,b = streams[left],streams[right]
        lengths = [min(len(x),len(y)) for x,y in zip(a,b)]
        stats = dict(same_prefix=sum(x[:k]==y[:k] for x,y,k in zip(a,b,lengths)),
            left_shorter=sum(len(x)<len(y) for x,y in zip(a,b)),
            right_shorter=sum(len(y)<len(x) for x,y in zip(a,b)),mean_tokens=sum(lengths)/len(ids))
        for name in (left,right):
            caps = [dict(image_id=i,caption=tok.decode(x[:k],skip_special_tokens=True).strip())
                    for i,x,k in zip(ids,streams[name],lengths)]
            stats[name] = obj.compute_chair(caps)
        report[left+'_minus_'+right] = stats
    return report


if __name__=='__main__':
    root,out = map(Path,sys.argv[1:3])
    result = evaluate(root,out)
    path = out/'revis/length.json'
    if sys.argv[3]=='check':
        check(result==load(path),'Prefix recompute')
    else:
        dump(path,result)
    print(result)
