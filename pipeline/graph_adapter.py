"""CUDA-graph variant of the Transformers adapter (opt-in; the default adapter is unchanged).

Decoding one token on this laptop is bound by CPU kernel-launch overhead, not by the GPU. This
adapter keeps the same model, quantization and score interface but runs the single-token decode
step as one captured CUDA graph over a StaticCache.

How it differs from `TransformersAdapter`, and what had to be handled:
  * The KV cache is a fixed-size `StaticCache`. Rewinding (the decoder's backtracking and the
    prefix reuse between calls) needs no cropping: entries past the current position are hidden by
    the attention mask and overwritten when the position is reached again.
  * transformers' `StaticLayer` writes at its own `cumulative_length` tensor and ignores the
    `cache_position` argument for that. All layers' counters are therefore views of one device
    buffer that is set before every step.
  * The attention mask is passed as a static 4-D tensor updated in place; a mask built inside the
    captured region would be frozen at its capture-time value.
  * Prefill, and any step that feeds more than one token, run eagerly on the same static cache.

Verified against the dynamic-cache adapter by `tests/test_phase5_graph.py`.
"""

import time

from pipeline.model_adapter import TransformersAdapter, common_prefix


class GraphAdapter(TransformersAdapter):
    def __init__(self, model_path, quantization="nf4", device="cuda", max_context=4096, graph_length=2048):
        if device != "cuda":
            raise ValueError("CUDA graphs need a CUDA device")
        super().__init__(model_path, quantization=quantization, device=device, max_context=max_context)
        self.graph_length = graph_length
        self.stats.graph_replays = 0
        self._graph = None
        self._ready = False

    # Static buffers, created on first use (after the model exists, before the first forward).
    def _build(self):
        torch = self.torch
        from transformers import StaticCache
        dev = self.model.device
        self._cache = StaticCache(config=self.model.config, max_cache_len=self.graph_length)
        self._counter = torch.zeros(len(self._cache.layers), dtype=torch.long, device=dev)
        for index, layer in enumerate(self._cache.layers):
            layer.cumulative_length = self._counter[index]
        self._token = torch.zeros((1, 1), dtype=torch.long, device=dev)
        self._position = torch.zeros((1,), dtype=torch.long, device=dev)
        self._mask = torch.zeros((1, 1, 1, self.graph_length), dtype=torch.bool, device=dev)
        self._causal = torch.tril(torch.ones((self.graph_length, self.graph_length), dtype=torch.bool, device=dev))
        self._ready = True

    def _point_at(self, position):
        """Aim the next decode step at cache index `position`."""
        self._position.fill_(position)
        self._counter.fill_(position)
        self._mask.copy_(self._causal[position:position + 1][None, None])

    def _decode_step(self):
        return self.model(input_ids=self._token, attention_mask=self._mask, cache_position=self._position,
                          past_key_values=self._cache, use_cache=True).logits

    def _capture(self):
        torch = self.torch
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):  # warm-up; rewrites the same cache slot with the same values
                self._decode_step()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._graph_logits = self._decode_step()
        torch.cuda.synchronize()

    def reset(self):
        self._ids, self._logits = [], None  # the static cache is kept; stale entries are masked out
        self.stats.resets += 1

    def scores(self, ids):
        """Next-token logits for ids; same contract as `TransformersAdapter.scores`."""
        torch = self.torch
        ids = list(ids)
        if ids == self._ids and self._logits is not None:
            return self._logits
        if len(ids) > self.graph_length:
            raise ValueError(f"Sequence of {len(ids)} tokens exceeds graph_length {self.graph_length}")
        if not self._ready:
            self._build()
        keep = min(common_prefix(self._ids, ids), len(ids) - 1)  # the last position is always recomputed
        if keep < len(self._ids):
            self.stats.crops += 1
        new = ids[keep:]
        started = time.perf_counter()
        with torch.inference_mode():
            if len(new) == 1 and keep > 0 and self._ids:
                self._token.fill_(new[0])
                self._point_at(keep)
                if self._graph is None:
                    self._capture()
                    self._point_at(keep)  # capture ran the step; aim again before the real replay
                self._graph.replay()
                self.stats.graph_replays += 1
                out = self._graph_logits
            else:
                self._counter.fill_(keep)
                out = self.model(input_ids=torch.tensor([new], device=self.model.device),
                                 cache_position=torch.arange(keep, keep + len(new), device=self.model.device),
                                 past_key_values=self._cache, use_cache=True).logits
            logits = out[0, -1].float().cpu().numpy()
        self.stats.forward_seconds += time.perf_counter() - started
        self.stats.forward_passes += 1
        self.stats.tokens_fed += len(new)
        self._ids, self._logits = ids, logits
        return logits
