"""Optional fixed-shape CUDA graph replay. Optimizers and probes stay eager."""

import torch

from .model import InferenceState


class TrainingStep:
    """Capture only the deterministic loss and gradient calculation.

    The optimizer, learning rate, data sampler and occasional PCGrad update
    remain outside the graph. Inputs must have fixed shapes for the entire stage.
    """

    def __init__(self, model, objective, example, capture=False):
        self.parameters = tuple(p for p in model.parameters() if p.requires_grad)
        self.objective = objective
        self.graph = None
        if not (capture and example.is_cuda):
            return
        if model.cfg.transformer.dropout:
            raise ValueError("CUDA replay in this trainer requires dropout=0")
        self.batch = torch.empty_like(example)
        self.batch.copy_(example)
        stream = torch.cuda.Stream(device=example.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._compute(self.batch)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self._compute(self.batch)

    def _compute(self, batch):
        task, settling = self.objective(batch)
        grads = torch.autograd.grad(task + settling, self.parameters, allow_unused=True)
        return task.detach(), settling.detach(), grads

    def __call__(self, batch):
        if self.graph is None:
            task, settling, grads = self._compute(batch)
        else:
            if self.batch.shape != batch.shape:
                raise ValueError("A captured training batch must have a fixed shape")
            self.batch.copy_(batch)
            self.graph.replay()
            task, settling, grads = self.output
        for p, grad in zip(self.parameters, grads):
            p.grad = grad
        return task, settling


class CachedStep:
    """Replay an exact one-token step with a full sliding cache.

    Copying the input cache on every call also permits eager, instrumented
    steps between replays. The returned state is valid until the next replay.
    """

    @torch.no_grad()
    def __init__(self, model, x, state):
        t = model.cfg.transformer
        if not x.is_cuda or model.training or not t.use_rope:
            raise ValueError("CachedStep requires a CUDA model in eval mode with RoPE")
        if t.use_attention and any(kv is None or kv[0].size(2) != t.max_cache_len for kv in state.kv_caches):
            raise ValueError("Warm the cache to its full length before capture")
        self.x = x.clone()
        self.state = InferenceState(
            [None if kv is None else (kv[0].clone(), kv[1].clone()) for kv in state.kv_caches],
            None if state.z_prev_s is None else state.z_prev_s.clone(),
            torch.tensor(state.step_idx, device=x.device, dtype=torch.long),
        )
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                model.step(self.x, self.state)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = model.step(self.x, self.state)

    @torch.no_grad()
    def __call__(self, x, state):
        self.x.copy_(x)
        self.state.step_idx.fill_(state.step_idx)
        if state.z_prev_s is not None:
            self.state.z_prev_s.copy_(state.z_prev_s)
        for cache, new_cache in zip(self.state.kv_caches, state.kv_caches):
            if cache is not None:
                cache[0].copy_(new_cache[0])
                cache[1].copy_(new_cache[1])
        self.graph.replay()
        y, next_state, info = self.output
        return y, InferenceState(next_state.kv_caches, next_state.z_prev_s, state.step_idx + 1), info
