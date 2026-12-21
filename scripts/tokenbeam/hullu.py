"""HulluEdit beam protocol: static prompt text, current per-beam visual fit."""
from copy import copy
import torch
import torch.nn.functional as F
from tokenbench.hullu import author,dual,edit
from .run import BEAMS
from . import require


class PromptEditor:
    def __init__(self,model,path,sig):
        self.head = model.lm_head
        self.raw = author(path,sig)
        self.fast = copy(self.raw)
        self.fast._weighted_svd = dual
        self.stats = dict(states=0,audited=0,top1_diff=0,top3_set_diff=0,
                          max_relative_error=0.,mean_logp_error_sum=0.,changed=0)

    def start(self,rows,anchor,start):
        # Anchor excludes the last prompt position, which is decoded as the first step.
        self.visual = anchor[:,start:start+576].clone()
        self.text = anchor[:,start+576:].clone()
        require(len(rows)==len(anchor) and self.text.shape[1]>0,'Prompt states')
        self.stats.update(visual_start=start,text_len=self.text.shape[1])

    def apply(self,prefix,h,z):
        out = []
        s = self.stats
        for i,x in enumerate(h):
            args = self.visual[i//BEAMS],self.text[i//BEAMS],x
            q = edit(self.fast,*args)
            if s['states']%53==0:
                ref = edit(self.raw,*args)
                pair = F.linear(torch.stack([q,ref]),self.head.weight).float()[:,:32000]
                best = pair.topk(3).indices.tolist()
                s['audited']+=1
                s['top1_diff']+=int(best[0][0]!=best[1][0])
                s['top3_set_diff']+=int(set(best[0])!=set(best[1]))
                s['mean_logp_error_sum']+=float((pair[0].log_softmax(0)-pair[1].log_softmax(0)).abs().mean())
                s['max_relative_error'] = max(s['max_relative_error'],
                    float((q.float()-ref.float()).norm()/ref.float().norm()))
                q = ref
            s['states']+=1
            out.append(q)
        logits = F.linear(torch.stack(out),self.head.weight)[:,:32000].float()
        require(logits.isfinite().all(),'HulluEdit readout')
        s['changed']+=int((logits.argmax(-1)!=z.argmax(-1)).sum())
        return logits
