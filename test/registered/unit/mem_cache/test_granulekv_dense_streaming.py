"""Streaming partition must cover history exactly without crossing Q or budget."""
import pytest
from sglang.srt.mem_cache.storage.granulekv.dense_streaming import history_chunks


@pytest.mark.parametrize('history,query,batch',[(131056,16,2),(131073,1,2),(1023,17,1),(0,16,2)])
def test_partition_is_exact_disjoint_and_bounded(history,query,batch):
    chunks=history_chunks(history,query,2135,batch)
    assert [p for chunk in chunks for p in chunk]==list(range(history//16))
    tail=(history%16+query+15)//16
    assert all((len(chunk)+tail)*batch<=2135 for chunk in chunks)
    assert all(len(chunk)<=1024 for chunk in chunks)


def test_cannot_silently_expand_capacity():
    with pytest.raises(ValueError):
        history_chunks(100,1024,16,2)


def test_128k_history_cannot_fit_in_one_chunk():
    chunks=history_chunks(131056,16,2135,2)
    assert len(chunks)==8 and sum(map(len,chunks))==8191
