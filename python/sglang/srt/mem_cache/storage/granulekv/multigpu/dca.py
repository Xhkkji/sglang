"""Exact first-chunk DCA view; cross-chunk semantics deliberately fail closed."""



def first_chunk_limit(config):
    # SGLang loads the model's separate sparse_attention_config.json during
    # model initialization. Keep that policy on native Prefill unchanged.
    # This bound describes positional semantics only; Mix owns restore/decode
    # selection, while native DCA Prefill owns its original sparse threshold.
    chunk=config['chunk_size']-config['local_size']
    original=config.get('original_max_position_embeddings',chunk)
    if chunk<=0 or original<=0:
        raise ValueError('DCA requires explicit positive first-chunk bounds')
    return min(chunk,original)


from ..sparse_engine import SparseDispatchBackend


def intra_query(q, width):
    if q.ndim != 2 or q.shape[-1] != 5 * width:
        raise ValueError('expected five packed native DCA query views')
    return q[:, :width].contiguous()


class FirstChunkDCADispatch(SparseDispatchBackend):
    """DCA Q contains five RoPE views; first chunk uses only its intra view.

    K positions have not wrapped and DCA length scaling is exactly one within
    this bound. Native Prefill still uses the original DCA backend/config.
    """
    def forward(self,q,k,v,layer,fb,save_kv_cache=True,**kwargs):
        if self.prepared is not None:
            limit=self.coordinator.dca_first_chunk_limit
            # A new Extend can run while a live Decode session is between
            # steps. Only the requests prepared for this forward have a Q span.
            for backend, _ in self.prepared[1]:
                state = backend.request
                if state.query_tokens is None:
                    raise RuntimeError('DCA Sparse forward has no active query')
                if state.history_tokens + state.query_tokens > limit:
                    raise ValueError('cross-chunk DCA Sparse is not implemented')
            width=layer.tp_q_head_num*layer.head_dim
            q = intra_query(q, width)
        return super().forward(q,k,v,layer,fb,save_kv_cache=save_kv_cache,**kwargs)
