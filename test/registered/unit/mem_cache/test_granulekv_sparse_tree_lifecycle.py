from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache


@pytest.mark.parametrize('operation',['reset','release_host_resources'])
def test_sparse_failure_prevents_native_pool_reset_or_destroy(operation):
    target='reset' if operation=='reset' else 'close'
    sparse=SimpleNamespace(**{target:Mock(side_effect=RuntimeError('pending DMA'))})
    tree=SimpleNamespace(granulekv_sparse=sparse,granulekv=None,linker=None,
                         _reset_full=Mock(),host_pool_group=SimpleNamespace(destroy=Mock()))
    with pytest.raises(RuntimeError,match='pending DMA'):
        getattr(UnifiedRadixCache,operation)(tree)
    tree._reset_full.assert_not_called()
    tree.host_pool_group.destroy.assert_not_called()


@pytest.mark.parametrize('operation',['reset','release_host_resources'])
def test_sparse_completes_before_native_pool_recycling(operation):
    order=[]
    target='reset' if operation=='reset' else 'close'
    tree=SimpleNamespace(
        granulekv_sparse=SimpleNamespace(**{target:lambda:order.append('sparse')}),
        granulekv=None,linker=None,_reset_full=lambda:order.append('native'),
        host_pool_group=SimpleNamespace(destroy=lambda:order.append('native')))
    getattr(UnifiedRadixCache,operation)(tree)
    assert order==['sparse','native']
