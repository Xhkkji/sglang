from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import initial_prediction,plan_window
from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig


def test_initial_plan_matches_vllm_static_seed():
    config = SparseConfig()
    for pages in (64,512,2048):
        expected = tuple(sorted(set(tuple(range(2)) + tuple(range(2,min(pages-2,34))) + tuple(range(pages-2,pages)))))
        assert initial_prediction(pages,config) == expected


def test_each_window_uses_union_for_gpu_and_complement_for_cpu():
    config = SparseConfig()
    selections = {i:(0,i+1,63) for i in range(28)}
    plan = plan_window(4,28,64,selections.__getitem__,config)
    assert plan.predicted == tuple(selections[i] for i in range(4,8))
    assert plan.gpu_pages == (0,5,6,7,8,63)
    assert not set(plan.gpu_pages) & set(plan.cpu_pages)
    assert set(plan.gpu_pages) | set(plan.cpu_pages) == set(range(64))
    assert plan.start == 4 and plan.end == 8


def test_completed_backing_skips_only_unused_cpu_complement():
    config = SparseConfig()
    predictions = lambda layer: (0, layer+1, 2047)
    first = plan_window(4, 28, 2048, predictions, config)
    backed = plan_window(4, 28, 2048, predictions, config, include_cpu=False)
    assert first.predicted == backed.predicted
    assert first.gpu_pages == backed.gpu_pages
    assert first.cpu_pages and backed.cpu_pages == ()


def test_rolling_prediction_is_layer_local_and_cannot_evict_hits():
    from types import SimpleNamespace as NS
    from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import VllmMixPrefetch
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import LayerResidency, Owner, PageKey, Transfer
    cfg = SparseConfig(budget=1,initial_pages=0,recent_pages=0,window_layers=2)
    owner = Owner('r',0)
    keys = {i:PageKey('model',str(i)) for i in range(8)}
    ledgers = [LayerResidency(range(4)) for _ in range(2)]
    for ledger in ledgers:
        for i,key in keys.items():ledger.acquire(key,owner,i,host_ready=True)
        reservation = ledger.reserve_working_set([keys[0],keys[1],keys[2]])
        for i in range(3):
            ticket=ledger.begin_transfer(keys[i],Transfer.H2D);ledger.complete(ticket,success=True)
        ledger.release_working_set(reservation)
    submitted=[]
    transport=NS(submit=lambda reads,*a,**kw:submitted.extend(reads))
    manager=NS(admission=NS(config=cfg,query_heads=1,max_query_tokens=1))
    prefetch=VllmMixPrefetch(NS(step=0,layers=2,history_tokens=128),NS(ledgers=ledgers),
        None,keys,'r',cfg,None,prediction=lambda layer,*a: (0,3,5) if layer==0 else (1,4,6),
        mixed_transport=transport,manager=manager)
    prefetch.backed_layers={0,1}
    prefetch._arm(0)
    assert submitted == [(0,keys[3]),(1,keys[4])]
    for ledger in ledgers:
        assert all(ledger.pages[keys[i]].gpu_ready for i in range(3))
        assert not ledger.free
    assert ledgers[0].pages[keys[4]].gpu_slot is None
    assert ledgers[1].pages[keys[3]].gpu_slot is None
    # No free slots: next prediction must not steal existing mappings.
    for layer,reservation in prefetch.windows[0].reservations.items():
        ledgers[layer].release_working_set(reservation)
    prefetch.windows.clear()
    prefetch.prediction=lambda layer,*a:(5,6,7)
    before=[{k:p.gpu_slot for k,p in ledger.pages.items()} for ledger in ledgers]
    submitted.clear();prefetch._arm(0)
    assert not submitted
    assert before==[{k:p.gpu_slot for k,p in ledger.pages.items()} for ledger in ledgers]


def test_rolling_prefetch_skips_pending_and_missing_host_without_waiting():
    from types import SimpleNamespace as NS
    from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import VllmMixPrefetch
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import LayerResidency, Owner, PageKey, Transfer
    cfg=SparseConfig(budget=1,window_layers=1)
    owner=Owner('r',0);keys={i:PageKey('m',str(i)) for i in range(3)}
    ledger=LayerResidency(range(8))
    for i,k in keys.items():ledger.acquire(k,owner,i,host_ready=i!=2,ssd_ready=True)
    pending=ledger.begin_transfer(keys[0],Transfer.H2D)
    reads=[]
    prefetch=VllmMixPrefetch(NS(step=0,layers=1,history_tokens=48),NS(ledgers=[ledger]),
        None,keys,'r',cfg,None,prediction=lambda *a:(0,1,2),
        mixed_transport=NS(submit=lambda x,*a,**kw:reads.extend(x)),
        manager=NS(admission=NS(config=cfg,query_heads=1,max_query_tokens=1)))
    prefetch.backed_layers={0};prefetch._arm(0)
    assert reads==[(0,keys[1])]
    assert ledger.pages[keys[0]].pending is pending
    assert ledger.pages[keys[2]].gpu_slot is None
