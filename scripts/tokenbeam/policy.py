"""Evidence-dependent reweighting on one token, for a beam's actual prefix."""
from collections import Counter
import torch
import torch.nn.functional as F
from tokenbench.steer import Editor,nearest,metrics,select,transport,acceptable
from . import load,require,digest
from .run import BEAMS


def tilt(top,scores,seen,allowed,article,vocab,ev):
    if top[0] not in allowed:
        return None
    weak = {t for t in top[:3] if t in vocab and ev[vocab[t]] < -1}
    if not weak and not (article and top[0] not in vocab):
        return None
    ids,weights = [],[]
    for t,s in zip(top,scores):
        gap = scores[0]-s
        if t not in allowed or gap>5:
            continue
        ids.append(t)
        c = vocab.get(t)
        value = float(ev[c]) if c is not None else None
        w = 0.
        if weak and value is not None and value < -1:
            w = max(-3.,value+1)
        if value is not None and value>=3 and c not in seen and gap<=1.5:
            w = min(1.5,value/2)
        weights.append(w)
    if len(ids)<2 or max(weights)==min(weights):
        return None
    return ids,weights


def ablate(weights,name):
    if name=='no_boost':
        return [min(0.,w) for w in weights]
    if name=='no_penalty':
        return [max(0.,w) for w in weights]
    return weights


def balanced(z,w):
    moved = z+z.new_tensor(w)
    return moved+(z.logsumexp(0)-moved.logsumexp(0))


def decision(weight,h,z,group,b,legacy,guard=None):
    x = h.float()
    fixed = [i for i in z.topk(64).indices.tolist() if i not in group and i!=2][:32]+[2]
    A = weight[group+fixed].float()
    rhs = A@x
    rhs[:len(group)] = b
    q = nearest(x,A,rhs)
    if q is None:
        return None,None
    q = q.to(h.dtype)
    actual = F.linear(q[None],weight)[0,:len(z)].float()
    m = metrics(x,q.float(),z,actual,group)
    safe = acceptable(dict(m,win=m['win'] if legacy else True))
    if safe and guard is not None:
        safe = guard(h,q)
    return (actual if safe else None),m


class Policy(Editor):
    def __init__(self,model,proc,folder,work,name,sig):
        score_hash = load(work/'vision.json')['scores']
        super().__init__(model,proc,work,folder,'sphere',sig,score_hash=score_hash)
        self.name = name
        self.context = {int(k):{int(i):v for i,v in d.items()} for k,d in load(folder/'context.json').items()}
        self.allow = {i for i in self.allow if i<32000}
        self.stats = Counter()
        sig['context'] = digest(folder/'context.json')

    def start(self,rows,anchor,start):
        shift = int(self.name=='shift_image')
        self.values = self.ev[[(r['idx']+shift)%len(self.ev) for r in rows]]
        self.history = {}

    def guard(self,image):
        return None

    def mapping(self,t):
        return self.vocab if self.name in ('sphere','no_context') else self.vocab | self.context.get(t,{})

    def propose(self,top,scores,seen,article,vocab,ev,pos):
        return tilt(top,scores,seen,self.allow,article,vocab,ev)

    def permit(self,old,vocab,ev,weights,output):
        return True

    def apply(self,prefix,h,z):
        output = z.clone()
        raw,indices = z.topk(16)
        parents = {}
        for j,(ids,top,scores) in enumerate(zip(prefix.tolist(),indices.tolist(),raw.tolist())):
            i = j//BEAMS
            key = (i,tuple(ids))
            # Never carry state in a beam slot: beam search can permute the parents.
            count,recovered,seen = self.history[(i,tuple(ids[:-1]))] if ids else (0,False,frozenset())
            if ids:
                previous = ids[-2] if len(ids)>1 else -1
                c = self.mapping(previous).get(ids[-1])
                if c is not None:
                    seen = seen | {c}
            if not ids and j%BEAMS:
                output[j] = output[j-j%BEAMS]
                continue
            parents[key] = (count,recovered,seen)
            if self.name=='sphere' and (count>=6 or scores[0]==scores[1]):
                continue
            last = ids[-1] if ids else -1
            article = last in self.articles
            vocab = self.mapping(last)
            ev = self.values[i]
            legacy = self.name=='sphere'
            if legacy:
                action = select(top,scores,seen,self.allow,article,vocab,ev,recovered)
                if action is None:
                    continue
                group,rescue = action
                parents[key] = (count+1,recovered or rescue,seen)
                b = transport(self.head.weight[group].float()@h[j].float())
            else:
                action = self.propose(top,scores,seen,article,vocab,ev,len(ids))
                if action is None:
                    continue
                group,weights = action
                weights = ablate(weights,self.name)
                if max(weights)==min(weights):
                    continue
                b = balanced(z[j,group],weights)
            self.stats['attempts']+=1
            new,m = decision(self.head.weight,h[j],z[j],group,b,legacy,self.guard(i))
            if new is not None and not legacy and not self.permit(top[0],vocab,ev,weights,new):
                self.stats['replacement_veto']+=1
                new = None
            if new is None:
                self.stats['rejected']+=1
                continue
            self.stats['accepted']+=1
            self.stats['context_actions']+=int(any(k not in self.vocab and k in vocab for k in group))
            self.stats['kl_sum']+=m['kl']
            self.stats['max_chord'] = max(self.stats['max_chord'],m['chord'])
            self.stats['max_drift'] = max(self.stats['max_drift'],m['drift'])
            if self.name=='direct':
                output[j,group] = b
            else:
                output[j] = new
            self.stats['local_change']+=int(int(output[j].argmax())!=top[0])
        self.history = parents
        return output
