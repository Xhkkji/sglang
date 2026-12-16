"""Real Gloo rank union vs the unchanged full-head selector, CPU only."""
from types import SimpleNamespace
from datetime import timedelta
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import pytest
from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import TPContext, TPSelector
from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig, SparseSelector


def _union_worker(rank, rendezvous):
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=2,
                            timeout=timedelta(seconds=45))
    group=SimpleNamespace(world_size=2,rank_in_group=rank,device_group=dist.group.WORLD)
    context=TPContext(group)
    cfg=SparseConfig(budget=3,initial_pages=2,recent_pages=2)
    local=TPSelector(cfg,context)
    full=SparseSelector(cfg)
    torch.manual_seed(731)
    for tokens,history in ((1,1024),(17,1031),(33,33),(1,0)):
        q=torch.randn(tokens,8,16)
        reps=torch.randn(history//16,2,4,16)
        expected=full.select(q,reps,history)
        actual=local.select(q[:,rank*4:(rank+1)*4],reps[:,:,rank*2:(rank+1)*2],history)
        assert actual==expected
    dist.destroy_process_group()


def test_rank_union_preserves_full_head_strategy(tmp_path):
    mp.spawn(_union_worker,args=(str(tmp_path/'gloo'),),nprocs=2,join=True)


def test_stage_failure_never_returns_partial_ready():
    group=SimpleNamespace(world_size=2,rank_in_group=0,
        all_gather_object=lambda item:[item,(item[0],'IO failure on rank1')])
    context=TPContext(group)
    with pytest.raises(RuntimeError,match='do not publish ready'):
        context.stage('commit',lambda:'local record ready')
    assert context.failed
    with pytest.raises(RuntimeError,match='quarantined'):
        context.stage('cold',lambda:None)


def test_mismatched_lifecycle_order_is_rejected():
    context=TPContext(SimpleNamespace(world_size=2,rank_in_group=0,
        all_gather_object=lambda item:[item,('release',None)]))
    with pytest.raises(RuntimeError,match='ordering differs'):
        context.gather('commit',None)

from types import SimpleNamespace as NS
from unittest.mock import Mock
from sglang.srt.mem_cache.storage.granulekv.multigpu.cache import GranuleKVChunkCache
from sglang.srt.mem_cache.storage.granulekv.multigpu.preflight import capacity

def test_chunk_reset_refuses_live_sparse_before_native_reset():
    cache = object.__new__(GranuleKVChunkCache)
    cache.granulekv_sparse = NS(reset=Mock(side_effect=RuntimeError('live request')))
    with pytest.raises(RuntimeError, match='live request'):
        cache.reset()
    assert cache.cache_controller is None
    assert not hasattr(cache, 'host_pool_group')


def test_128k_capacity_accounts_shared_history_and_private_tails():
    model=dict(dual_chunk_attention_config=dict(chunk_size=262144,local_size=8192,
               original_max_position_embeddings=262144),num_hidden_layers=48,
               num_key_value_heads=8,hidden_size=5120,num_attention_heads=40)
    values=dict(input_tokens=131072,output_tokens=32,batch=2,
        rank_bytes=14*1024**3,host_bytes=16*1024**3,gpu_tokens=131584)
    result=capacity(model,**values)
    assert result['kv_bytes_per_token_per_rank']==98304
    assert 12*1024**3 < result['required_bytes'] < 14*1024**3
    with pytest.raises(ValueError,match='SSD/host'):
        capacity(model,**dict(values,rank_bytes=2*1024**3))
    with pytest.raises(ValueError,match='DCA chunk'):
        capacity(model,**dict(values,input_tokens=253940))


def test_first_chunk_bound_preserves_native_prefill_policy():
    import copy
    from sglang.srt.mem_cache.storage.granulekv.multigpu.dca import first_chunk_limit
    config=dict(chunk_size=262144,local_size=8192,original_max_position_embeddings=262144,
                sparse_attention_enabled=True,sparse_attention_config=[{'0':['vertical_and_slash',1000,6096]}])
    before=copy.deepcopy(config)
    assert first_chunk_limit(config)==253952
    assert config==before


def test_dca_checks_only_prepared_requests_during_staggered_extend(monkeypatch):
    import torch
    from sglang.srt.mem_cache.storage.granulekv.multigpu.dca import (
        FirstChunkDCADispatch, SparseDispatchBackend,
    )

    idle = NS(history_tokens=100, query_tokens=None)
    active = NS(history_tokens=48, query_tokens=16)
    coordinator = NS(dca_first_chunk_limit=64, sessions={
        "decoding": NS(state=idle), "incoming": NS(state=active),
    })
    dispatch = FirstChunkDCADispatch(None, coordinator)
    fb = NS(rids=["incoming"])
    dispatch.prepared = fb, [(NS(request=active), NS())]
    monkeypatch.setattr(SparseDispatchBackend, "forward", lambda self, q, *a, **kw: q)
    q = torch.arange(80).reshape(16, 5)
    layer = NS(tp_q_head_num=1, head_dim=1)
    assert torch.equal(dispatch.forward(q, None, None, layer, fb), q[:, :1])
    # An inactive or out-of-bounds member of the actual batch must still fail.
    fb.rids.append("decoding")
    dispatch.prepared[1].append((NS(request=idle), NS()))
    with pytest.raises(RuntimeError, match="no active query"):
        dispatch.forward(q, None, None, layer, fb)
    idle.query_tokens = 1
    with pytest.raises(ValueError, match="cross-chunk"):
        dispatch.forward(q, None, None, layer, fb)
