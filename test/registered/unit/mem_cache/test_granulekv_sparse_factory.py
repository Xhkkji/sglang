from types import SimpleNamespace

import pytest

from sglang.srt.mem_cache.storage.granulekv.sparse_factory import attach_to_hicache


def args():
    return SimpleNamespace(disable_cuda_graph=True, disable_overlap_schedule=True,
        enable_mixed_chunk=False, speculative_algorithm=None, enable_priority_scheduling=False,
        disable_priority_preemption=False, tp_size=1, pp_size=1)


@pytest.mark.parametrize('change', [dict(disable_cuda_graph=False),
    dict(disable_overlap_schedule=False),dict(enable_mixed_chunk=True),
    dict(speculative_algorithm='EAGLE'),dict(enable_priority_scheduling=True),
    dict(tp_size=2),dict(pp_size=2)])
def test_unsupported_execution_rejected_before_pool_or_ssd_access(change):
    options=args()
    for name,value in change.items():
        setattr(options,name,value)
    with pytest.raises(ValueError,match='requires eager'):
        attach_to_hicache(None,None,options)


def test_existing_dense_runtime_or_absent_hicache_cannot_get_second_ssd_owner():
    for cache in (SimpleNamespace(granulekv=object()),
                  SimpleNamespace(granulekv=None,granulekv_sparse=object()),
                  SimpleNamespace(granulekv=None,host_pool_group=None)):
        with pytest.raises(ValueError,match='unclaimed'):
            attach_to_hicache(cache,None,args())
