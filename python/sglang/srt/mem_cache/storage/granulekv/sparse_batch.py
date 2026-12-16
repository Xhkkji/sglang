"""Batch execution only: selections and cache placement remain session policies.

Prepare every independently selected view under a working-set reservation,
then consume them in one FlashInfer call. A failed batch retains all leases.
"""
import torch


def run_sparse_batch(backends, q, k, v, layer, *, save_kv_cache=True, **kwargs):
    from .sparse_session import Phase

    if not backends or k is None or v is None:
        raise ValueError('Sparse batch requires active requests and new K/V')
    counts = [backend.request.query_tokens for backend, _ in backends]
    if (any(count is None or count <= 0 for count in counts)
            or sum(counts) != len(q) or len(k) != len(q) or len(v) != len(q)):
        raise RuntimeError('Sparse query spans differ from model batch')
    sessions = [backend.executor for backend, _ in backends]
    if (len({id(s) for s in sessions}) != len(sessions)
            or any(s.pool is not sessions[0].pool for s in sessions)):
        raise ValueError('Sparse batch requires distinct sessions over the same pool')
    manager = getattr(getattr(sessions[0], 'resources', None), 'manager', None)
    completions = getattr(manager, 'layer_completions', None)
    if completions is not None:
        completions.progress()
    prepared = []
    try:
        offset = 0
        for (backend, local), session, count in zip(backends, sessions, counts):
            plan, query, new_k, new_v = backend.layer_inputs(
                q[offset:offset+count], k[offset:offset+count], v[offset:offset+count],
                layer, local, save_kv_cache=save_kv_cache, **kwargs)
            item = session.prepare_layer(backend.request, layer.layer_id, plan.selection,
                plan.page_keys, query, new_k, new_v, rid=backend.request.owner.request)
            item.scale = layer.scaling
            prepared.append(item)
            offset += count
        # Preparation can make CPU backing or wait on a shared prefetch. Start
        # readers only after that work, while reservations already prevent eviction.
        for session, item in zip(sessions, prepared):
            session.executor.begin_attention(item)
        attention = sessions[0].executor.attention
        query = torch.cat([item.query for item in prepared], dim=0)
        result = attention.run(query, sessions[0].pool, layer.layer_id,
                               tuple(item.view for item in prepared), scale=layer.scaling)
        def finish():
            # Retire EVERY shared reader before releasing any working set.
            for session, item in zip(sessions, prepared):
                session.executor.complete_attention(item)
            offset = 0
            for (backend, _), session, item, count in zip(backends, sessions, prepared, counts):
                backend.last_execution = session.finish_layer(item, result.output[offset:offset+count])
                offset += count

        if completions is None:
            result.completion.synchronize()
            finish()
        else:
            events = [result.completion]
            for session, item in zip(sessions, prepared):
                events.append(session.enqueue_metadata(item))
                events.append(session.executor.enqueue_backup(item, result.completion))
            completions.append(events, finish, (result, *sessions, *prepared))
            # Keep the model/request step boundary unchanged. Within a forward,
            # tail backups overlap subsequent layer compute; physical ownership
            # is not released until the matching events actually complete.
            if layer.layer_id == sessions[0].pool.layer_num - 1:
                completions.progress(wait=True)
            else:
                completions.progress()
        sessions[0].counters['attention_batch_calls'] += 1
        sessions[0].counters['attention_batch_requests'] += len(sessions)
        sessions[0].counters[f'attention_batch_size_{len(sessions)}'] += 1
        if len(sessions) > 1:
            sessions[0].counters['attention_multi_request_calls'] += 1
        return result.output.reshape(len(q), layer.tp_q_head_num * layer.v_head_dim)
    except BaseException:
        for session in sessions:
            session.phase = Phase.FAILED
            session.executor.failed = True
        raise
