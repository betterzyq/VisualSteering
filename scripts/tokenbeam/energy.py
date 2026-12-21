"""Train-panel transfer with a signed visual energy guard and its reverse."""
import sys
import time
from pathlib import Path
from PIL import Image
import torch
from llava_runtime import load_llava
from tokenbench.replicate import PANEL,SCORE
from tokenbench.hullu import author
from . import stamp,save,load,digest,require,source,paths,MODEL
from .policy import Policy
from .run import batch,BATCH,CONTEXT

ARMS = ('base','tilt','keep','reverse')


def energy(x,basis):
    x = x.float()
    return (basis.T@x).square().sum()/x.square().sum()


class Guarded(Policy):
    def __init__(self,model,proc,folder,work,name,sig,root):
        super().__init__(model,proc,folder,work,name,sig)
        self.author = author(root/'visualsteering-upstream/HulluEdit',sig)

    def start(self,rows,anchor,start):
        super().start(rows,anchor,start)
        self.visual = anchor[:,start:start+576].clone()

    def guard(self,image):
        def test(h,q):
            u = self.author.compute_evidence_subspace(self.visual[image],h)
            require(u.shape==(h.numel(),8),'Visual rank')
            basis,r = torch.linalg.qr(u.float(),mode='reduced')
            require(r.diag().abs().min()>.1,'Visual rank deficiency')
            delta = float(energy(q,basis)-energy(h,basis))
            self.stats['nondecrease']+=int(delta>=0)
            self.stats['decrease']+=int(delta<0)
            return delta>=0 if self.name=='keep' else delta<0
        return test


@torch.inference_mode()
def run(root,work,method):
    sig = stamp()
    require(digest(work/'rows.json')==PANEL and digest(work/'scores.npy')==SCORE and
            digest(method/'context.json')==CONTEXT,'Training inputs')
    rows = load(work/'rows.json')
    require(len(rows)==120 and all(r['image'].startswith('train2014/') and r['idx']==i
            and digest(source(work,r))==r['sha'] for i,r in enumerate(rows)),'Training images')
    out = method/'train_energy'
    out.mkdir()
    save(out/'rows.json',rows)
    require(digest(out/'rows.json')==PANEL,'Manifest')
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    model,proc = load_llava(paths(root)[1],MODEL['model'])
    model.requires_grad_(False)
    for name in ARMS:
        meta = dict(sig,arm=name,panel=PANEL,batch=BATCH,beams=3,stationary=True)
        folder = out/name
        folder.mkdir()
        editor = None
        if name=='tilt':
            editor = Policy(model,proc,method,work,name,meta)
        elif name!='base':
            editor = Guarded(model,proc,method,work,name,meta,root)
        save(folder/'started.json',meta)
        files = {}
        t = time.monotonic()
        for start in range(0,len(rows),BATCH):
            images = []
            part = rows[start:start+BATCH]
            for row in part:
                with Image.open(source(work,row)) as im:
                    images.append(im.convert('RGB'))
            result = batch(model,proc,images,part,editor,stationary=True)
            f = folder/f'{start:04d}.json'
            save(f,result)
            files[f.name] = digest(f)
            print(name,start+len(part),round(time.monotonic()-t,2),flush=True)
        save(folder/'finished.json',dict(signature=meta,seconds=time.monotonic()-t,
             peak=torch.cuda.max_memory_allocated(),files=files,stats=editor.stats if editor else {}))


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
