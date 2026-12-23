"""Native control arms. The upstream HulluEdit arm runs in a separate unmodified process."""
from contextlib import ExitStack
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch
import torch
from .prepare import check,load,verify,digest,dump,PANEL

SCORES = {'pilot':'02a5e56ca5d0fced3af41807a79c90f9f8bf48265a0b0bb2f4e9c61402869694',
          'extension':'abceca4570c2712faa159d3dfaed2472e11aa05114c7f52b80169ad4080333f5'}
TOKENS = '317117d0ed0fa2d643533e2ad16aa34e72ec0091cba4a88a2b582c9e37f4458d'


class Readout:
    """Read the final position of native prefill/decode and track actual beam parents."""
    def __init__(self,width,policy):
        self.width = width
        self.policy = policy
        self.step = 0
        self.ready = False

    def capture(self,module,args,output):
        check(not self.ready and output.ndim==3,'Duplicate head call')
        self.h = args[0][:,-1]
        self.z = output[:,-1].float()
        self.ready = True

    def __call__(self,input_ids,scores):
        check(self.ready and scores.shape==self.z.shape and
              input_ids.shape==(3,self.width+self.step),'Position')
        check(torch.equal(self.z.log_softmax(-1),scores),'Native unedited beam scores')
        self.step += 1
        self.ready = False
        return self.policy.apply(input_ids[:,self.width:],self.h,self.z).log_softmax(-1)


def verify_panel(prior,out):
    check(digest(prior/'sampling.json')==PANEL and digest(out/'paths.yaml')==load(out/'setup.json')['paths'],
          'Frozen setup')
    lookup = {}
    for phase,sha in SCORES.items():
        work = prior/phase
        check(digest(work/'scores.npy')==sha and
              digest(work/'rows.json')==load(work/'prepare.json')['rows'],'Aligned scores')
        for r in load(work/'rows.json'):
            check(r['idx']==sum(1 for p,_ in lookup.values() if p==phase),'Index')
            lookup[r['image']] = (phase,r)
    check(list(lookup)==load(prior/'sampling.json'),'Full order')
    return lookup


def run(repo,prior,out,arm,limit=500,*,policy_factory=None,intervention=None):
    verify(repo)
    check(arm in ('base','tilt','revis') and limit in (2,500),'Mode')
    check((arm=='revis')==(intervention is not None),'Intervention adapter')
    import transformers
    from hulluedit.eval import generate_chair_captions as cli
    from tokenbeam.policy import Policy
    from tokenbeam.run import CONTEXT
    check(Path(transformers.__file__).resolve().is_relative_to(repo/'transformers'),'Native library')
    check(Path(cli.__file__).resolve()==repo/'hulluedit/eval/generate_chair_captions.py','Native generator')
    check(digest(prior/'context.json')==CONTEXT,'Lookup')
    lookup = verify_panel(prior,out)
    name = arm if limit==500 else 'smoke_'+arm
    target = out/(name+'.jsonl')
    stat = out/(name+'.steps.jsonl')
    start = time.monotonic()
    signatures = {}
    check(not target.exists() or stat.is_file(),'Missing log')
    if stat.exists():
        check(len(stat.read_text().splitlines())==len(target.read_text().splitlines()),'Receipt synchronization')

    class Control(cli.LLaVAHullueditEngine):
        def __init__(self,cfg,editor):
            # Author code has a no-edit path when the two fixed strengths are zero.
            super().__init__(cfg,replace(editor,use_fixed_strengths=True,fixed_lambda_n=0.,fixed_lambda_p=0.))
            vocab = self.tokenizer.convert_ids_to_tokens(list(range(32000)))
            check(hashlib.sha256(json.dumps(vocab).encode()).hexdigest()==TOKENS,'Token IDs')
            check(self.model.lm_head.weight.shape==(32000,4096),'Readout shape')
            self.policies = {}
            if intervention is not None:
                intervention.attach(self.model)
                signatures[arm] = intervention.settings
            if arm=='tilt':
                for phase in SCORES:
                    signatures[phase] = {}
                    self.policies[phase] = (policy_factory or Policy)(self.model,self,prior,prior/phase,'tilt',signatures[phase])

        def generate(self,prompt,image,max_new_tokens=None):
            try:
                return self.checked(prompt,image,max_new_tokens)
            except Exception as exc:
                # Do not let the upstream convenience loop silently skip a failed image.
                raise SystemExit(f'Control arm failed: {exc}') from exc

        def checked(self,prompt,image,max_new_tokens):
            before = time.monotonic()
            key = str(Path(image).relative_to(out/'DATA'))
            phase,row = lookup[key]
            check(digest(Path(image))==row['sha'],'Image')
            trial = dict(index=row['idx']+(100 if phase=='extension' else 0),
                         prompt=hashlib.sha256(prompt.encode()).hexdigest())
            with ExitStack() as stack:
                if arm=='tilt':
                    editor = self.policies[phase]
                    editor.start([row],None,None)
                    counts = editor.stats.copy()
                    original = self.model.generate
                    processors = []
                    def generate(ids,**options):
                        check(options['num_beams']==3 and options['max_new_tokens']==64 and
                              'logits_processor' not in options,'Decoding')
                        op = Readout(ids.shape[1],editor)
                        processors.append(op)
                        with self.model.lm_head.register_forward_hook(op.capture):
                            return original(ids,logits_processor=transformers.LogitsProcessorList([op]),**options)
                    stack.enter_context(patch.object(self.model,'generate',generate))
                if intervention is not None:
                    stack.enter_context(intervention.trace(self.model,trial))
                result = super().generate(prompt,image,max_new_tokens)
                check(not result['certs'] and result['text'].strip() and 0<len(result['tokens'])<=64,'Native stop')
                if arm=='tilt':
                    check(len(processors)==1 and not processors[0].ready and
                          len(result['tokens'])<=processors[0].step<=64,'Beam steps')
                    trial.update(steps=processors[0].step,
                        **{k:editor.stats[k]-counts[k] for k in ('attempts','accepted','local_change','context_actions')})
            trial.update(tokens=len(result['tokens']),seconds=time.monotonic()-before)
            with stat.open('a') as f:
                print(json.dumps(trial),file=f)
            return result

    ids = [int(Path(x).stem.split('_')[-1]) for x in list(lookup)[:limit]]
    sys.argv = [cli.__file__,'--config',str(out/'paths.yaml'),'--output-file',str(target)]
    if limit<500:
        sys.argv.extend(['--image-ids',','.join(map(str,ids))])
    with patch.object(cli,'LLaVAHullueditEngine',Control):
        cli.main()
    rows = [json.loads(line) for line in target.read_text().splitlines()]
    steps = [json.loads(line) for line in stat.read_text().splitlines()]
    check([r['image_id'] for r in rows]==ids and [r['index'] for r in steps]==list(range(limit)),'Control order')
    verify(repo)
    dump(out/(name+'.done.json'),dict(arm=arm,images=limit,captions=digest(target),steps=digest(stat),
         signatures=signatures,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated()))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:4]),sys.argv[4],int(sys.argv[5]))
