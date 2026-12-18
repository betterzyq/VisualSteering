"""One frozen vision pass per training image, using padded full-field inputs."""
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from io import BytesIO
import sys
import time
import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
from transformers import CLIPVisionModel,CLIPVisionConfig
from . import paths,load,save,stamp,require,digest
from .training import N,M
from .collect import square


class Images(torch.utils.data.Dataset):
    def __init__(self,zipfile,items,mean):
        self.file,self.items,self.mean = zipfile,items,mean
        self.z = None
        with ZipFile(zipfile) as z:
            self.order = sorted(range(len(items)),key=lambda i:z.getinfo(items[i]['image']).header_offset)

    def __len__(self):
        return len(self.items)

    def __getitem__(self,index):
        if self.z is None:
            self.z = ZipFile(self.file)
        i = self.order[index]
        item = self.items[i]
        raw = self.z.read(item['image'])
        key = sha256(raw).hexdigest()
        require(key==item.get('sha',key),'Archive image')
        with Image.open(BytesIO(raw)) as im:
            pix = square(im.convert('RGB'),self.mean).resize((336,336),Image.Resampling.BICUBIC)
        return i,key,np.array(pix)


def vision(path):
    conf = CLIPVisionConfig(**load(path/'config.json')['vision_config'])
    conf._attn_implementation = 'sdpa'
    model = CLIPVisionModel(conf).half().eval()
    state = {}
    files = load(path/'model.safetensors.index.json')['weight_map']
    for file in sorted(set(v for k,v in files.items() if k.startswith('vision_tower.'))):
        with safe_open(path/file,framework='pt',device='cpu') as f:
            for k in f.keys():
                if k.startswith('vision_tower.'):
                    state[k[13:]] = f.get_tensor(k)
    model.load_state_dict(state,strict=True)
    # Skip the final residual block. LLaVA selects layer -2.
    model.vision_model.encoder.layers = model.vision_model.encoder.layers[:-1]
    return model.cuda()


def pool(x):
    grid = x[:,1:].reshape(len(x),8,3,8,3,1024).float().mean((2,4))
    return torch.cat([x[:,:1],grid.flatten(1,2).half()],1)


@torch.inference_mode()
def run(root,archive,out):
    sig = stamp()
    _,path = paths(root)
    obj = load(out/'study.json')
    items = obj['items']
    require(len(items)==N+M+700 and len(items)<29000,'Limit')
    prep = load(path/'preprocessor_config.json')
    ds = Images(archive,items,prep['image_mean'])
    stream = iter(torch.utils.data.DataLoader(ds,batch_size=32,num_workers=6,prefetch_factor=2))
    cache = out/'features.npy'
    require(not cache.exists(),'New run')
    features = np.lib.format.open_memmap(cache,'w+',dtype='float16',shape=(len(items),65,1024))
    hashes = ['']*len(items)
    start = time.monotonic()
    model = vision(path)
    avg,std = [torch.tensor(prep['image_'+k],device='cuda') for k in ['mean','std']]
    n = 0
    for idx,keys,images in stream:
        require(time.monotonic()-start<1100,'Vision deadline')
        pix = ((images.cuda().float()/255.-avg)/std).permute(0,3,1,2).contiguous().half()
        feats = pool(model(pix).last_hidden_state).cpu().numpy()
        require(np.isfinite(feats).all(),'Feature')
        features[idx.numpy()] = feats
        for i,key in zip(idx.tolist(),keys):
            hashes[i] = key
        n += len(keys)
        if n==32 or n%1024==0 or n==len(items):
            print(n,round(time.monotonic()-start,2),flush=True)
    features.flush()
    a,b,c = set(hashes[:N]),set(hashes[N:N+M]),set(obj['exclude'])
    require(n==len(items) and all(hashes) and not (a&b or a&c or b&c),'Split overlap')
    stats = dict(seconds=time.monotonic()-start,images=n,unique=[len(a),len(b),len(c)],
                 peak=torch.cuda.max_memory_allocated(),signature=sig,study=digest(out/'study.json'))
    del model
    save(out/'hashes.json',hashes)
    stats.update(features=digest(cache),archive=archive.name)
    save(out/'vision.json',stats)
    print(stats)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
