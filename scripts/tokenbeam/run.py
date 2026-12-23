"""HF three-beam search with prompt prefill shared across siblings of each image."""
from pathlib import Path
import sys
import time
from PIL import Image
import torch
from transformers import LogitsProcessorList
from . import ARMS,AUX,stamp,digest,require,save,load,MODEL,source,paths,PROMPT

BEAMS = 3
BATCH = 8
SYSTEM = ("A chat between a curious human and an artificial intelligence assistant. "
          "The assistant gives helpful, detailed, and polite answers to the human's questions.")
ORDER = 'f71ac5c59c7a9002e5cb0a538a047abc41296e6dff81b6fb060db199c6bdaf4a'
CONTEXT = '4dc5762d774c5365bb38977fc274dcb1b1b8695fe9445fdac6dd99d5775284f3'


def prompt_ids(tok,image_id):
    left = tok(SYSTEM+' USER: ').input_ids
    right = tok('\n'+PROMPT+' ASSISTANT:').input_ids
    require(left[0]==right[0]==1,'Prompt BOS')
    return left+[image_id]*576+right[1:]


class BeamReadout:
    def __init__(self,editor,width,head):
        self.editor,self.width,self.head = editor,width,head

    def capture(self,module,args,output):
        self.h = args[0].reshape(-1,args[0].shape[-1])
        self.z = output.reshape(-1,output.shape[-1])

    def __call__(self,input_ids,scores):
        require(self.z.shape==scores.shape,'Current step')
        logits = self.z[:,:32000].float()
        if self.editor:
            logits = self.editor.apply(input_ids[:,self.width:],self.h,logits)
        result = scores.new_full(scores.shape,-torch.inf)
        result[:,:32000] = logits.log_softmax(-1)
        return result


@torch.inference_mode()
def batch(model,proc,images,rows,editor,*,stationary=False):
    from evidence.collect import square
    tokens = prompt_ids(proc.tokenizer,model.config.image_token_index)
    ids = torch.tensor(tokens,device=model.device)[None].repeat(len(rows),1)
    prep = proc.image_processor
    padded = [square(im,prep.image_mean) for im in images]
    pix = prep(images=padded,return_tensors='pt').pixel_values.to(model.device,dtype=torch.float16)
    anchors = []
    def capture(_,args,output):
        anchors.append(output[0])
    with model.model.language_model.layers[23].register_forward_hook(capture):
        pre = model.model(input_ids=ids[:,:-1],pixel_values=pix,use_cache=True)
    if editor:
        editor.start(rows,anchors[0],tokens.index(model.config.image_token_index))
    cache = pre.past_key_values
    del pre,anchors
    if stationary:
        from .cache import BeamCache
        cache = BeamCache(cache,BEAMS,64)
    else:
        cache.batch_repeat_interleave(BEAMS)
    op = BeamReadout(editor,len(tokens),model.lm_head)
    with model.lm_head.register_forward_hook(op.capture):
        seq = model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),past_key_values=cache,
                  num_beams=BEAMS,do_sample=False,max_new_tokens=64,use_cache=True,
                  logits_processor=LogitsProcessorList([op]),length_penalty=1.,early_stopping=False)
    require(torch.equal(seq[:,:len(tokens)],ids),'Beam order')
    records = []
    for item in seq[:,len(tokens):].tolist():
        if 2 in item:
            item = item[:item.index(2)+1]
        require(0<len(item)<=64 and max(item)<32000,'Vocabulary')
        records.append(dict(ids=item))
    return records


def run(root,out,phase,names):
    from llava_runtime import load_llava
    from tokenbench.replicate import mount
    from evidence.collect import square
    signature = stamp()
    work = out/phase
    data = load(work/'prepare.json')
    require(phase in ('pilot','extension') and digest(work/'rows.json')==data['rows'] and
            digest(out/'sampling.json')==data['order']==ORDER and digest(out/'context.json')==CONTEXT,'Panel')
    rows = load(work/'rows.json')
    require(len(rows)==(100 if phase=='pilot' else 400),'Size')
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    model,proc = load_llava(paths(root)[1],MODEL['model'])
    model.requires_grad_(False)
    stationary = False
    test = work/'cache-check.json'
    if not test.exists():
        images = []
        for r in rows[:BATCH]:
            f = source(work,r)
            require(digest(f)==r['sha'],'Image')
            with Image.open(f) as im:
                images.append(im.convert('RGB'))
        results,elapsed,trace = [],[],[]
        for fast in [False,True]:
            t = time.monotonic()
            tokens = []
            def collect(module,args,output):
                tokens.append(output.detach().cpu())
            with model.lm_head.register_forward_hook(collect):
                results.append(batch(model,proc,images,rows[:BATCH],None,stationary=fast))
            elapsed.append(time.monotonic()-t)
            trace.append(torch.cat(tokens))
        identical = results[0]==results[1] and torch.equal(*trace)
        save(test,dict(signature=signature,identical=identical,seconds=elapsed,shape=list(trace[0].shape),
                       stationary=identical and elapsed[1]<elapsed[0]))
        del trace,tokens
    stationary = load(test)['stationary']
    print('Cache audit',load(test),flush=True)
    for name in names:
        require(name in ARMS or (phase=='pilot' and name in AUX),'Arm')
        t = time.monotonic()
        sig = dict(signature,arm=name,panel=data['rows'],beams=BEAMS,batch=BATCH,stationary=stationary)
        folder = work/name
        folder.mkdir()
        hook = editor = None
        if name in ('revis','revis31'):
            hook = mount(model,root/'visualsteering-upstream/Revis',name,sig)
        elif name=='hullu':
            from .hullu import PromptEditor
            editor = PromptEditor(model,root/'visualsteering-upstream/HulluEdit',sig)
        elif name!='base':
            from .policy import Policy
            editor = Policy(model,proc,out,work,name,sig)
        save(folder/'started.json',sig)
        files = {}
        try:
            for start in range(0,len(rows),BATCH):
                part = rows[start:start+BATCH]
                images = []
                for r in part:
                    require(set(r)=={'image','idx','block','sha'} and r['image'].startswith('val2014/'),'Images only')
                    f = source(work,r)
                    require(digest(f)==r['sha'],'Image')
                    with Image.open(f) as im:
                        images.append(im.convert('RGB'))
                result = batch(model,proc,images,part,editor,stationary=stationary)
                f = folder/f'{start:04d}.json'
                save(f,result)
                files[f.name] = digest(f)
                print(name,start+len(part),round(time.monotonic()-t,2),flush=True)
            save(folder/'finished.json',dict(signature=sig,seconds=time.monotonic()-t,files=files,
                 peak=torch.cuda.max_memory_allocated(),stats=editor.stats if editor else {}))
        finally:
            if hook:
                hook.detach()


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4:])
