"""Explicit benchmark-only wiring; resident Dense and production Mix unchanged."""
import os


def install():
    from sglang.srt.mem_cache.storage.granulekv import sparse_batch
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import Selection
    from sglang.srt.mem_cache.storage.granulekv.sparse_backend import SparseLayerPlan
    from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import initial_prediction
    from sglang.srt.mem_cache.storage.granulekv.dense_streaming import run_dense_streaming_batch

    def plan(self,layer,query):
        history = self.state.history_tokens
        count = len(query)
        return SparseLayerPlan(Selection(tuple(range((history+15)//16)),
            tuple(range((history+count+15)//16)),history,count),self.resources.keys)
    def predict(self,layer,previous,immutable):
        # Same bounded initial placement as Mix. Dense's demand walks all pages;
        # never reserve an unbounded full-history prediction union.
        return initial_prediction(immutable,self.selector.config)
    SparseSession.plan_layer = plan
    SparseSession._predict_prefetch = predict

    def oracle(sessions,inputs,output,layer):
        import torch
        offset = 0
        for session,(_,query,new_k,new_v) in zip(sessions,inputs):
            history = session.state.history_tokens
            if history>2048:
                raise ValueError('short FP32 oracle must not run in long performance samples')
            indices = session.resources.indices[:history]
            keys = torch.cat((session.host.k_buffer[layer.layer_id][indices].to(query.device),new_k))
            values = torch.cat((session.host.v_buffer[layer.layer_id][indices].to(query.device),new_v))
            heads = query.shape[1]
            keys = keys.float().repeat_interleave(heads//keys.shape[1],dim=1)
            values = values.float().repeat_interleave(heads//values.shape[1],dim=1)
            scores = torch.einsum('qhd,khd->hqk',query.float(),keys)*layer.scaling
            mask = torch.arange(len(keys),device=query.device)[None,:] > (history+torch.arange(len(query),device=query.device)[:,None])
            scores.masked_fill_(mask[None],float('-inf'))
            expected = torch.einsum('hqk,khd->qhd',scores.softmax(-1),values)
            torch.testing.assert_close(output[offset:offset+len(query)].float(),expected,atol=.002,rtol=.002)
            offset += len(query)
            session.counters['dense_fp32_oracle_layers'] += 1
    def run(*args,**kwargs):
        return run_dense_streaming_batch(*args,**kwargs,
            chunk_pages=int(os.environ.get('GRANULEKV_DENSE_CHUNK_PAGES','1024')),
            oracle=oracle if os.environ.get('GRANULEKV_DENSE_ORACLE')=='1' else None)
    sparse_batch.run_sparse_batch = run
