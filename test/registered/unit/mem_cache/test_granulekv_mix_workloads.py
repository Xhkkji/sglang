from pathlib import Path
import runpy

import pytest


HELPER = runpy.run_path(str(Path(__file__).resolve().parents[3]/'manual/granulekv/mix_workloads.py'))


@pytest.mark.parametrize('tokens,batch,host_pages', [(32768,4,8200),(65536,2,16392),(131072,2,32776)])
def test_extended_capacity_covers_prefill_and_independent_sparse_phase(tokens,batch,host_pages):
    result = HELPER['capacities'](tokens,512,batch)
    assert result['native_tokens'] > tokens+512+16
    assert result['native_tokens'] >= result['gpu_pages']*16
    assert result['gpu_pages'] >= 965*batch
    assert result['host_pages'] == host_pages
    assert result['ssd_bytes'] <= 45097156608
    # Same native host pool rounding as the accepted 32K experiment.
    assert (int(result['host_gb']*1e9/57344)//16+1) == host_pages


def test_unreviewed_context_size_is_rejected():
    with pytest.raises(ValueError):
        HELPER['capacities'](262144,512,2)
