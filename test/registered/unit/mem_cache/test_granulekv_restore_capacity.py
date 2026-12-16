"""Logical restore length must not masquerade as physical GPU capacity."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import pytest


def scheduler_limit():
    path = Path(__file__).resolve().parents[4]/'python/sglang/srt/managers/scheduler.py'
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name=='Scheduler')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name=='init_req_max_new_tokens')
    namespace = dict(get_parallel=lambda:NS(attn_dcp_size=1))
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(path),'exec'),namespace)
    return namespace[method.name]


@pytest.mark.parametrize('phase,expected',[(None,0),('legacy',0),('populate',0),('cold',512),('hot',512)])
def test_only_restore_exempts_full_native_row(phase,expected):
    scheduler = NS(max_new_tokens_limit=None,max_req_len=263167,max_total_num_tokens=131072,
                   page_size=16,tree_cache=NS(granulekv_sparse=None if phase is None else NS(experiment_phase=phase)))
    req = NS(origin_input_ids=[0]*262144,sampling_params=NS(max_new_tokens=512,min_new_tokens=0))
    scheduler_limit()(scheduler,req)
    assert req.sampling_params.max_new_tokens == expected
    assert scheduler.max_total_num_tokens == 131072


def test_restore_still_caps_logical_context():
    scheduler = NS(max_new_tokens_limit=None,max_req_len=263167,max_total_num_tokens=131072,
                   page_size=16,tree_cache=NS(granulekv_sparse=NS(experiment_phase='cold')))
    req=NS(origin_input_ids=[0]*263160,sampling_params=NS(max_new_tokens=512,min_new_tokens=10))
    scheduler_limit()(scheduler,req)
    assert req.sampling_params.max_new_tokens==req.sampling_params.min_new_tokens==6


@pytest.mark.parametrize('budget,expected',[(None,3860),(8192,8192),(8193,None),(3859,None),(0,None)])
def test_shared_budget_is_total_and_never_silently_clamped(monkeypatch,budget,expected):
    import torch
    from sglang.srt.mem_cache.storage.granulekv.sparse_engine import SparseEngineCoordinator
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig
    from sglang.srt.mem_cache.storage.granulekv import sparse_shared
    monkeypatch.setattr(sparse_shared,'SharedSparseResourceManager',lambda original,catalog,gpu_pages:NS(gpu_pages=gpu_pages))
    state=NS(resources=NS(admission=NS(config=SparseConfig(),query_heads=28)),
             pool=NS(size=131072,layer_num=28,head_dim=128,k_buffer=[torch.empty(1,dtype=torch.float16)]),
             shared_request_capacity=4,shared_gpu_pages=budget,prefix_catalog=None)
    if expected is None:
        with pytest.raises(ValueError): SparseEngineCoordinator.enable_shared(state)
    else:
        SparseEngineCoordinator.enable_shared(state)
        assert state.resources.gpu_pages==expected
