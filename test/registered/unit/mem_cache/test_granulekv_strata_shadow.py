"""CPU checks for the optional observation hook; no model/IO substitution."""
import json
from pathlib import Path
import runpy
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

from sglang.srt.mem_cache.storage.granulekv.sparse_engine import SparseEngineCoordinator
from sglang.srt.mem_cache.storage.granulekv.sparse_prefix import SparsePrefixCatalog

HERE = Path(__file__).resolve().parent
SETUP = runpy.run_path(str(HERE/'test_granulekv_strata_adapter.py'))['setup']
HELPER_PATH = HERE.parents[2]/'manual/granulekv/strata_shadow.py'


def context():
    manager, specs = SETUP()
    catalog = manager.catalog
    catalog.keys = lambda ids, **kwargs: specs[0].record.keys[:len(ids)//16]
    catalog.match_restore = MethodType(SparsePrefixCatalog.match_restore, catalog)
    reqs = [SimpleNamespace(rid=s.request_id, to_finish=None, return_logprob=False,
        input_embeds=None,positional_embed_overrides=None,multimodal_inputs=None,beam_group=None,
        origin_input_ids=list(range(s.prompt_tokens)),extra_key=None,cache_salt=None,
        sampling_params=SimpleNamespace(max_new_tokens=s.max_output_tokens),
        _compute_max_prefix_len=lambda n: max(0,n-1),init_next_round_input=Mock()) for s in specs]
    coordinator = SimpleNamespace(prefix_catalog=catalog, resources=manager, enable_shared=Mock())
    scheduler = SimpleNamespace(waiting_queue=reqs,max_running_requests=2,
        req_to_token_pool=SimpleNamespace(available_size=lambda:2))
    return coordinator,scheduler,SimpleNamespace(reqs=[])


def test_shadow_uses_existing_match_without_initializing_or_removing_requests():
    helper = runpy.run_path(str(HELPER_PATH))
    coordinator,scheduler,running = context()
    before = tuple(scheduler.waiting_queue)
    report = helper['observe'](coordinator,scheduler,running)
    assert report['selected'] == report['candidates'] == ['a','b']
    assert report['cost']['ssd_pages'] == 6 and not report['calibrated']
    assert tuple(scheduler.waiting_queue) == before
    assert not coordinator.resources.active and coordinator.resources.gpu is None
    for req in before:
        req.init_next_round_input.assert_not_called()


def test_unsupported_request_is_only_marked_skipped_not_rejected_by_observer():
    helper = runpy.run_path(str(HELPER_PATH))
    coordinator,scheduler,running = context()
    scheduler.waiting_queue[0].return_logprob=True
    report = helper['observe'](coordinator,scheduler,running)
    assert report['skipped'] == ['a'] and report['selected'] == ['b']
    assert len(scheduler.waiting_queue) == 2


def test_installed_hook_records_proposal_but_returns_actual_batch_unchanged(monkeypatch,tmp_path):
    helper = runpy.run_path(str(HELPER_PATH))
    coordinator,scheduler,running = context()
    actual = SimpleNamespace(reqs=[scheduler.waiting_queue[1]])
    expected = (actual,running)
    original = Mock(return_value=expected)
    monkeypatch.setattr(SparseEngineCoordinator,'prepare_restore_batch',original)
    output = tmp_path/'shadow.jsonl'
    monkeypatch.setenv('GRANULEKV_STRATA_SHADOW',str(output))
    helper['install']()
    result = SparseEngineCoordinator.prepare_restore_batch(coordinator,scheduler,running)
    assert result is expected
    original.assert_called_once_with(coordinator,scheduler,running)
    report = json.loads(output.read_text())
    assert report['selected'] == ['a','b'] and report['actual'] == ['b']
    assert not report['same_order']
    assert [r.rid for r in scheduler.waiting_queue] == ['a','b']
