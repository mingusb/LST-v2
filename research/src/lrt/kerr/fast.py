"""Replay a full-cache temporal query without changing scoring batches.

Spatial ViT and output projection still execute in their original batched form.
Each cache belongs to one trajectory, resets on entry, and advances one token
per graph replay. Only graph storage persists across calls.
"""
import torch


class TemporalQuery:
    @torch.no_grad()
    def __init__(self,model,encoded,source,cache,i):
        self.model=model
        self.width=model.cfg.transformer.max_cache_len
        if (not encoded.is_cuda or model.training or source is None or
                not all(k.size(2)==self.width for k,v in cache)):
            raise ValueError("Capture requires a recurrent CUDA model with a full cache")
        self.index=torch.tensor(i,dtype=torch.long,device=encoded.device)
        self.source=source.contiguous().clone()
        self.encoded=encoded.contiguous().clone()
        self.past=[(k.contiguous().clone(),v.contiguous().clone()) for k,v in cache]
        stream=torch.cuda.Stream(device=encoded.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.calculate()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=stream):
            self.result=self.calculate()

    def calculate(self):
        current=list(self.past)
        _,z,_,_=self.model._run_trunk_step(self.encoded,self.source,current,self.index,self.width)
        return z,current

    @torch.no_grad()
    def __call__(self,h,z,cache,i):
        self.encoded.copy_(h)
        self.source.copy_(z)
        self.index.fill_(i)
        for (dest_k,dest_v),(key,val) in zip(self.past,cache):
            dest_k.copy_(key)
            dest_v.copy_(val)
        self.graph.replay()
        return self.result


class Scorer:
    """Exact eager fallback outside the two-layer, all-recurrent video task."""
    def __init__(self,model,capture=True,limit=1536):
        self.model=model
        self.graphs={}
        self.capture=capture
        self.limit=limit

    @torch.no_grad()
    def __call__(self,x):
        if self.model.training:
            raise ValueError("Set eval() before scoring")
        return torch.cat([self.group(v) for v in x.split(max(1,self.limit//x.size(1)))])

    def group(self,x):
        model=self.model
        r=model.cfg.recirculation
        w=model.cfg.transformer.max_cache_len
        if not (self.capture and x.is_cuda and r.enabled and r.dest_layer==0 and
                r.source_layer==model.n_layers-1 and r.block_size==1 and w and
                x.size(1)>w and model.mode=="continuous" and not model.ring):
            return model(x)[0]
        seq=model.encode_inputs(x)
        cache=[None]*model.n_layers
        z=None
        hidden=torch.empty_like(seq)
        key=len(x)
        for i in range(seq.size(1)):
            h=seq[:,i:i+1]
            if i<w:
                _,z,_,_=model._run_trunk_step(h,z,cache,i,w)
            else:
                if key not in self.graphs:
                    self.graphs[key]=TemporalQuery(model,h,z,cache,i)
                z,cache=self.graphs[key](h,z,cache,i)
            hidden[:,i:i+1].copy_(z)
        return model.decode_outputs(hidden,raw_x=x)
