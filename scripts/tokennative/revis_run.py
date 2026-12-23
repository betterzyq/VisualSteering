"""Use the REVIS author's CHAIR entry point unmodified. Only Tilt installs an extra hook."""
from pathlib import Path
from types import ModuleType
from unittest.mock import patch
import os
import runpy
import sys
import json
import time
import torch
from .prepare import check,digest,load,dump
from .revis_panel import verify_revis,REVIS

ROWS = '8e6316301a39bd2d8bcc5b2a9a3770067766d9520e0534b3cbbb499d68f750a3'
QUESTIONS = 'e28852654c232bc89264b7eca6c78afe8cd051892575a013788d7e7414fd42ae'


def missing(*args,**kwargs):
    raise RuntimeError('This unrelated benchmark was not distributed with the repository')


def install_imports(repo):
    # Missing modules for two other benchmarks imported unconditionally at startup.
    sys.path.insert(0,str(repo))
    os.chdir(repo/'utils')  # utils/chair.py opens ./synonyms.txt
    for name,symbol in [('text_halu','calculate_ocr_metric'),('mmhal_bench','calculate_mmhal_metric')]:
        check(not (repo/'utils'/(name+'.py')).exists(),'Unexpected module')
        obj = ModuleType('utils.'+name)
        setattr(obj,symbol,missing)
        sys.modules[obj.__name__] = obj


class GreedyTilt:
    def __init__(self,width,policy):
        self.width = width
        self.policy = policy
        self.step = 0
        self.ready = False

    def capture(self,head,args,output):
        check(not self.ready and output.ndim==3,'Head')
        self.h = args[0][:,-1]
        self.z = output[:,-1].float()
        self.ready = True

    def __call__(self,input_ids,scores):
        check(self.ready and input_ids.shape==(1,self.width+self.step),'Greedy prefix')
        check(torch.equal(scores,self.z) and int(scores.argmax())<32000,'HF native scores')
        self.ready = False
        self.step += 1
        # With one live hypothesis Policy always indexes image zero.
        edited = self.policy.apply(input_ids[:,self.width:],self.h,scores[:,:32000])
        result = scores.new_full(scores.shape,-torch.inf)
        result[:,:32000] = edited
        return result


def panel(work):
    check(digest(work/'rows.json')==ROWS and digest(work/'questions.jsonl')==QUESTIONS,'Panel')
    rows = load(work/'rows.json')
    for i,row in enumerate(rows):
        check(row['idx']==i and digest(work/'1/images'/row['image'])==row['sha'],'Input')
    return rows


def encode(root,work):
    from tokencausal.screen import encode
    from tokencausal import FIT
    e = root/'outputs/visualsteering/consistent-evidence/r20261219-01'
    check(digest(e/'fit.json')==FIT and digest(e/'presence.pt')==load(e/'fit.json')['model'],'Visual classifier')
    encode(root,work,e,work)


def tilt_cli(code,prior,work,rows,policy_factory=None):
    from tokenbeam.policy import Policy
    from tokenbeam.run import CONTEXT
    from transformers import LlavaForConditionalGeneration as LLaVA,LogitsProcessorList,AutoProcessor
    check(digest(prior/'context.json')==CONTEXT,'Frozen context')
    original = LLaVA.generate
    processor = AutoProcessor.from_pretrained(sys.argv[3],local_files_only=True)
    policy = None
    trace = []
    def generate(model,*args,**kwargs):
        nonlocal policy
        try:
            if policy is None:
                policy = (policy_factory or Policy)(model,processor,prior,work,'tilt',{})
            check(kwargs['max_new_tokens']==512 and kwargs['do_sample'] is False and
                  'logits_processor' not in kwargs and not args,'Author generation settings')
            row = rows[len(trace)]
            policy.start([row],None,None)
            width = kwargs['input_ids'].shape[1]
            op = GreedyTilt(width,policy)
            with model.lm_head.register_forward_hook(op.capture):
                value = original(model,logits_processor=LogitsProcessorList([op]),**kwargs)
            check(not op.ready and value.shape[1]-width==op.step,'Output length')
            trace.append(op.step)
            return value
        except Exception as exc:
            raise SystemExit(f'Tilt failed: {exc}') from exc
    with patch.object(LLaVA,'generate',generate):
        runpy.run_path(str(code),run_name='__main__')
    check(len(trace)==len(rows),'Calls')
    return dict(tokens_with_eos=sum(trace),stats=policy.stats)


def run(root,prior,out,arm,*,policy_factory=None):
    repo = root/'visualsteering-upstream/Revis'
    verify_revis(repo)
    work = out/'revis'
    rows = panel(work)
    if policy_factory is not None:
        check(arm=='tilt','Only apply custom steering to our own arm')
    elif arm!='imports':
        check(not load(out/'report.json')['combined']['passes'],'HulluEdit comparison already won')
    if arm=='encode':
        return encode(root,work)
    check(arm in ('base','revis','tilt','imports'),'Arm')
    install_imports(repo)
    code = repo/'main_all_visual_only.py'
    if arm=='imports':
        runpy.run_path(str(code),run_name='import_check')
        print('REVIS imports OK')
        return
    vector = str(repo/'vector/llava15_none_image.pt') if arm=='revis' else 'none'
    folder = work/arm
    folder.mkdir()
    sys.argv = [str(code),'run','--model_path',str(root/'models/llava-1.5-7b-hf'),
                '--vector_file',vector,'--benchmark','chair','--results_dir',str(folder),
                '--question_dir',str(work/'questions.jsonl'),'--image_folder',str(work/'1/images'),
                '--gt_dir',str(out/'scoring')]
    start = time.monotonic()
    extra = {}
    if arm=='tilt':
        extra = tilt_cli(code,prior,work,rows,policy_factory)
    else:
        runpy.run_path(str(code),run_name='__main__')
    pred, = folder.glob('chair/*/chair_captions.jsonl')
    items = [json.loads(line) for line in pred.read_text().splitlines()]
    check([r['image_id'] for r in items]==[int(Path(x['image']).stem.split('_')[-1]) for x in rows] and
          all(r['caption'].strip() and not r['caption'].startswith('Error') for r in items),'Responses')
    cfg = load(pred.parent/'config.json')
    check(cfg['vis_layers']=='27' and cfg['alpha_visual']==2.5 and cfg['tau_low']==.2 and
          cfg['risk_gamma']==1 and cfg['vector_file']==vector,'Default settings')
    scores = pred.parent/'chair_captions_chair_results.json'
    verify_revis(repo)
    dump(folder/'done.json',dict(arm=arm,source=REVIS,captions=digest(pred),metrics=digest(scores),
        seconds=time.monotonic()-start,extra=extra,peak=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4])
