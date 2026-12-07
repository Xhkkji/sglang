"""Bounded full Attention over the existing Mix leases and transports.

Benchmark-only until explicit acceptance. No new KV allocator or IO protocol.
Historical chunks are noncausal (all precede Q); the current tail is causal.
FlashInfer LSE merging, also used by native SGLang, combines disjoint chunks.
"""
import torch

from .sparse_policy import Selection
from .sparse_request import LayerView


def history_chunks(history_tokens, query_tokens, capacity, batch, *, maximum=1024):
    """Leave room for every request's private tail, even without prefix sharing."""
    if min(query_tokens, capacity, batch, maximum) <= 0 or history_tokens < 0:
        raise ValueError('invalid streaming geometry')
    tail_pages = (history_tokens % 16 + query_tokens + 15)//16
    size = min(maximum, capacity//batch-tail_pages)
    if size <= 0:
        raise ValueError('GPU lease cannot hold one history chunk and private tails')
    complete = history_tokens//16
    return tuple(tuple(range(start, min(start+size, complete)))
                 for start in range(0, complete, size))


def run_dense_streaming_batch(backends, q, k, v, layer, *, save_kv_cache=True,
                              chunk_pages=1024, oracle=None, **kwargs):
    from sglang.srt.layers.attention.flashinfer_backend import _safe_merge_state
    from .sparse_session import Phase

    if not backends or k is None or v is None:
        raise ValueError('streaming Dense requires active Q/K/V')
    sessions = [backend.executor for backend, _ in backends]
    counts = [s.state.query_tokens for s in sessions]
    if any(n is None or n <= 0 for n in counts) or sum(counts)!=len(q):
        raise ValueError('invalid query spans')
    # Bounded first implementation: the measured pair shares the same prefix.
    # Reject ragged history instead of silently dropping a segment/request.
    if len({(s.state.history_tokens,s.state.query_tokens) for s in sessions})!=1:
        raise ValueError('streaming Dense benchmark requires equal history/query lengths')
    manager = sessions[0].resources.manager
    if any(s.resources.manager is not manager for s in sessions):
        raise ValueError('batch must use the same shared resource manager')
    completions = manager.layer_completions
    completions.progress(wait=True)
    attention = sessions[0].executor.attention
    prepared, inputs = [], []
    try:
        offset = 0
        for (backend, local), session, count in zip(backends,sessions,counts):
            plan, query, new_k, new_v = backend.layer_inputs(
                q[offset:offset+count],k[offset:offset+count],v[offset:offset+count],
                layer,local,save_kv_cache=save_kv_cache,**kwargs)
            expected = tuple(range((session.state.history_tokens+count+15)//16))
            if plan.selection.attention != expected:
                raise ValueError('streaming Dense must consume all logical pages')
            inputs.append((plan,query,new_k,new_v))
            if session.prefetch is not None:
                session.prefetch.before_layer(layer.layer_id,plan.selection)
            offset += count
        history = sessions[0].state.history_tokens
        chunks = history_chunks(history,counts[0],manager.gpu_pages,len(sessions),maximum=chunk_pages)
        query_batch = torch.cat([x[1] for x in inputs],dim=0)
        merged = None
        # Current K/V is written only after history consumption; no dirty tail
        # can be selected as an eviction victim while streaming immutable pages.
        for logical in chunks:
            reservations, readers, views = [], [], []
            for session,(plan,query,_,_) in zip(sessions,inputs):
                ledger = session.resources.gpu.ledgers[layer.layer_id]
                keys = tuple(plan.page_keys[p] for p in logical)
                reservation = ledger.reserve_working_set(keys)
                reservations.append((ledger,reservation))
                hits,cpu,ssd = session.executor._restore(layer.layer_id,ledger,keys,session.resources.rid)
                session.counters.update(dense_history_gpu_hits=hits,dense_history_cpu_reads=cpu,
                                        dense_history_ssd_reads=ssd,dense_history_pages=len(keys))
                if any(not ledger.pages[key].gpu_ready or ledger.pages[key].pending or
                       ledger.pages[key].valid_tokens!=16 for key in keys):
                    raise RuntimeError('history chunk is not complete/ready')
                views.append(LayerView(logical,tuple(ledger.pages[key].gpu_slot for key in keys),
                                       16,history,len(query),16))
                readers.append((ledger,ledger.begin_consume(keys)))
            result = attention.run(query_batch,sessions[0].pool,layer.layer_id,tuple(views),
                                   scale=layer.scaling,causal=False,return_lse=True)
            merged = ((result.output,result.lse) if merged is None else
                      _safe_merge_state(*merged,result.output,result.lse))
            # Completion protects physical KV reuse. Merge reads only separate
            # output/LSE tensors on this stream, never the recycled KV slots.
            result.completion.synchronize()
            for ledger,tickets in readers:
                for ticket in tickets:
                    ledger.complete(ticket,success=True)
            for ledger,reservation in reservations:
                ledger.release_working_set(reservation)
            sessions[0].counters['dense_history_chunk_calls'] += 1
        for session,(plan,query,new_k,new_v) in zip(sessions,inputs):
            first = history//16
            current = tuple(range(first,(history+len(query)+15)//16))
            tail = Selection((first,) if history%16 else (),current,history,len(query))
            item = session.executor.prepare_layer(session.state,layer.layer_id,tail,
                plan.page_keys,query,new_k,new_v,rid=session.resources.rid)
            item.scale = layer.scaling
            prepared.append(item)
        for session,item in zip(sessions,prepared):
            session.executor.begin_attention(item)
        result = attention.run(query_batch,sessions[0].pool,layer.layer_id,
            tuple(item.view for item in prepared),scale=layer.scaling,return_lse=True)
        output = (result.output if merged is None else
                  _safe_merge_state(*merged,result.output,result.lse)[0])
        done = sessions[0].executor._event()
        events = [done]
        for session,item in zip(sessions,prepared):
            events.append(session.enqueue_metadata(item))
            events.append(session.executor.enqueue_backup(item,done))
        for event in events:
            event.synchronize()
        if oracle is not None:
            oracle(sessions,inputs,output,layer)
        # Every read completes before any shared reservation can be released.
        for session,item in zip(sessions,prepared):
            session.executor.complete_attention(item)
        offset = 0
        for (backend,_),session,item,(plan,_,_,_),count in zip(backends,sessions,prepared,inputs,counts):
            backend.last_execution = session.finish_layer(item,output[offset:offset+count])
            if session.prefetch is not None:
                # Full selection is correct feedback; benchmark's deterministic
                # bounded predictor limits speculative candidates independently.
                session.prefetch.observe(layer.layer_id,plan.selection)
            offset += count
        counters = sessions[0].counters
        counters['attention_batch_calls'] += 1
        counters['attention_batch_requests'] += len(sessions)
        counters[f'attention_batch_size_{len(sessions)}'] += 1
        if len(sessions)>1:
            counters['attention_multi_request_calls'] += 1
        return output.reshape(len(q),layer.tp_q_head_num*layer.v_head_dim)
    except BaseException:
        for session in sessions:
            session.phase = Phase.FAILED
            session.executor.failed = True
        raise  # Retain reservations/tickets on unknown DMA/compute completion.
