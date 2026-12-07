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
