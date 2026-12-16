"""Diagnostic observer: FP32 causal reference and independent real SSD reads.

Installs no policy/backend. Not enabled in performance runs. Scratch KV is
released after each check and is never a source for serving.
"""
def install():
    import torch
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession
    from sglang.srt.mem_cache.storage.granulekv.sparse_io import SparseRead

    original = SparseSession.finish_layer

    def checked(self, prepared, output):
        layer, selection, keys, query = prepared.layer, prepared.selection, prepared.page_keys, prepared.query
        scale = prepared.scale
        result = original(self, prepared, output)
        view = result.view
        pool_k,pool_v = self.pool.get_kv_buffer(layer)
        positions = [p*16+i for p in view.physical_pages for i in range(16)]
        length = (len(view.physical_pages)-1)*16+view.last_page_len
        k,v = pool_k[positions[:length]].float(),pool_v[positions[:length]].float()
        heads = query.shape[1]
        k = k.repeat_interleave(heads//k.shape[1],dim=1)
        v = v.repeat_interleave(heads//v.shape[1],dim=1)
        logits = torch.einsum('qhd,khd->hqk',query.float(),k)*scale
        mask = torch.arange(length,device=query.device)[None,:] > (
            length-len(query)+torch.arange(len(query),device=query.device)[:,None])
        logits.masked_fill_(mask[None],float('-inf'))
        expected = torch.einsum('hqk,khd->qhd',logits.softmax(-1),v)
        torch.testing.assert_close(result.output.float(),expected,atol=.002,rtol=.002)
        shared = [(p,keys[p]) for p in selection.history if keys[p].private_owner is None]
        if shared:
            cache = self.resources.manager.cache
            indices = cache.host_pool_group.alloc(len(shared)*16)
            if indices is None:
                raise RuntimeError('diagnostic scratch allocation failed')
            host = self.host
            host.k_buffer[layer][indices] = float('nan')
            host.v_buffer[layer][indices] = float('nan')
            reads = [SparseRead(key.storage_key,layer,host_page=int(indices[i*16])//16)
                     for i,(_,key) in enumerate(shared)]
            # Keep scratch on any unknown completion, just like serving DMA.
            self.runtime.read_sparse_async(self.resources.rid,reads,[]).result(timeout=120)
            ledger = self.resources.gpu.ledgers[layer]
            for i,(_,key) in enumerate(shared):
                slot = ledger.pages[key].gpu_slot
                src = slice(slot*16,slot*16+16)
                dst = indices[i*16:(i+1)*16]
                assert torch.equal(pool_k[src].cpu(),host.k_buffer[layer][dst]), 'shared K differs from SSD'
                assert torch.equal(pool_v[src].cpu(),host.v_buffer[layer][dst]), 'shared V differs from SSD'
            cache.host_pool_group.free(indices)
            self.counters['oracle_ssd_pages'] += len(shared)
        self.counters['oracle_attention_layers'] += 1
        return result

    SparseSession.finish_layer = checked

    # Independently read each completed tail through its request lease. This
    # covers both original and aliased SSD locations without a mock IO path.
    from sglang.srt.mem_cache.storage.granulekv.sparse_tail import TailWriteback, full_host_page
    persist = TailWriteback.persist
    def checked_tail(self, session, page):
        persist(self, session, page)
        key = session.resources.keys[page]
        source = full_host_page(session,key)*16
        cache = session.resources.manager.cache
        indices = cache.host_pool_group.alloc(16)
        if indices is None:
            raise RuntimeError('tail readback scratch allocation failed')
        reads = [SparseRead(key.storage_key,layer,host_page=int(indices[0])//16)
                 for layer in range(session.pool.layer_num)]
        session.runtime.read_sparse_async(session.resources.rid,reads,[]).result(timeout=120)
        for layer in range(session.pool.layer_num):
            for buffers in (session.host.k_buffer,session.host.v_buffer):
                assert torch.equal(buffers[layer][source:source+16].view(torch.uint8),
                                   buffers[layer][indices].view(torch.uint8)), 'tail SSD bytes differ'
        cache.host_pool_group.free(indices)
        self.stats['oracle_tail_pages'] += 1
    TailWriteback.persist = checked_tail
