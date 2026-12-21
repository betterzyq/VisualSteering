"""Keep image and instruction KV stationary; reorder the generated suffix only."""
import torch
from transformers import DynamicCache
from . import require


class BeamCache(DynamicCache):
    def __init__(self,past,beams,steps):
        super().__init__()
        self.width = past.get_seq_length()
        self.beams = beams
        self.capacity = self.width+steps
        self._seen_tokens = self.width
        self.lengths = [self.width]*len(past)
        for key,value in past:
            for dest,x in ((self.key_cache,key),(self.value_cache,value)):
                b,h,n,d = x.shape
                require(n==self.width,'Unaligned prefix')
                item = x.new_empty((b*beams,h,self.capacity,d))
                item.view(b,beams,h,self.capacity,d)[:,:,:,:n,:].copy_(x[:,None])
                dest.append(item)

    def get_seq_length(self,layer_idx=0):
        return self.lengths[layer_idx]

    def update(self,key_states,value_states,layer_idx,cache_kwargs=None):
        a = self.lengths[layer_idx]
        b = a+key_states.shape[-2]
        require(b<=self.capacity,'Cache overflow')
        self.lengths[layer_idx] = b
        if layer_idx==0:
            self._seen_tokens=b
        k,v = self.key_cache[layer_idx],self.value_cache[layer_idx]
        k[:,:,a:b].copy_(key_states)
        v[:,:,a:b].copy_(value_states)
        return k[:,:,:b],v[:,:,:b]

    def reorder_cache(self,beam_idx):
        parent = beam_idx//self.beams
        require(torch.equal(parent,torch.arange(len(parent),device=parent.device)//self.beams),'Cross-image parent')
        for tensors in [self.key_cache,self.value_cache]:
            for x,n in zip(tensors,self.lengths):
                tail = x[:,:,self.width:n]
                tail.copy_(tail.index_select(0,beam_idx))
