from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.mem_cache.storage.granulekv.sparse_residency import LayerResidency, Owner, PageKey
from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore
from sglang.srt.mem_cache.storage.granulekv.sparse_tail import TailTokens, TailWriteback


def test_last_token_and_earlier_prefix_both_participate():
    prompt = list(range(32))
    def identity(values, context='model/salt/policy'):
        t=TailTokens(values,16,context)
        t.capture(torch.tensor(values[16:]),16,16)
        return t,t.identity(32)
    a,ak=identity(prompt)
    b,bk=identity(prompt)
    assert ak==bk and a.equal_through(b,32)
    for index in (0,15,16,30,31):
        different=prompt.copy();different[index]+=100
        b,bk=identity(different)
        assert ak!=bk and not a.equal_through(b,32)
    b,bk=identity(prompt,'other salt')
    assert ak!=bk and not a.equal_through(b,32)


def test_forward_tokens_not_delayed_sampled_outputs():
    t=TailTokens(range(16),0,'ctx')
    inputs=torch.arange(16)
    t.capture(inputs,0,16)
    inputs.fill_(999)  # future-map buffer reuse must not alter captured IDs
    t.identity(16)
    for i in range(16,32):
        t.capture(torch.tensor([i]),i,1)
    t.identity(32)
    assert t.tokens==list(range(32)) and not t.pending
    with pytest.raises(RuntimeError,match='missing/repeated'):
        t.capture(torch.tensor([32]),31,1)
    with pytest.raises(RuntimeError,match='full page'):
        t.identity(31)


def test_wrong_extend_or_unresolved_tokens_refuse_publication():
    for values,message in (([9]*16,'original prompt'),([-1]*16,'unresolved')):
        t=TailTokens(range(16),0,'ctx')
        t.capture(torch.tensor(values),0,16)
        with pytest.raises(RuntimeError,match=message): t.identity(16)


def fixture():
    store=SparseBlockStore(12)
    host=NS(k_buffer=[torch.zeros(64,1,2) for _ in range(2)],
            v_buffer=[torch.zeros(64,1,2) for _ in range(2)])
    manager=NS(store=store)
    tail=TailWriteback(manager)
    ledgers=[LayerResidency([1,2,3,4]) for _ in range(2)]
    def session(name,slot,tokens=None):
        owner=Owner(name,1);key=PageKey('model',name,owner)
        assert store.claim_shared(name,[],[key.storage_key])
        for ledger in ledgers: ledger.acquire(key,owner,slot,host_ready=True,valid_tokens=16)
        tracker=TailTokens(list(range(16)) if tokens is None else tokens,0,'ctx')
        tracker.capture(torch.tensor(tracker.prompt),0,16)
        def persist(keys): store.commit(store.reserve([k.storage_key for k in keys]),True)
        return NS(resources=NS(rid=name,keys={0:key},gpu=NS(ledgers=ledgers)),
                  tail_tokens=tracker,pool=NS(layer_num=2),host=host,executor=NS(persist=persist))
    return store,tail,session


@pytest.mark.parametrize('first', ['a','b'])
def test_identical_full_prefix_writes_once_and_survives_either_retirement_order(first):
    store,tail,make=fixture();a,b=make('a',0),make('b',1)
    tail.persist(a,0);tail.persist(b,0)
    ak,bk=a.resources.keys[0].storage_key,b.resources.keys[0].storage_key
    assert store.locations('a',[ak])==store.locations('b',[bk])
    assert tail.stats['written_pages']==tail.stats['deduplicated_pages']==1
    assert len(store.free)==11
    with pytest.raises(RuntimeError,match='immutable'):
        store.reserve([ak])
    with pytest.raises(RuntimeError,match='shared retirement'):
        store.retire('a',quiescent=True)
    second='b' if first=='a' else 'a'
    tail.retire(first);store.retire_shared(first)
    remaining=bk if second=='b' else ak
    assert store.locations(second,[remaining]) and len(store.free)==11
    tail.retire(second);store.retire_shared(second)
    assert len(store.free)==12 and len(set(store.free))==12
    assert not store.entries and not tail.candidates and not store.claims


def test_last_token_mismatch_writes_separately_even_if_kv_bytes_equal():
    store,tail,make=fixture();a=make('a',0);b=make('b',1,list(range(15))+[999])
    tail.persist(a,0);tail.persist(b,0)
    assert tail.stats['written_pages']==2 and not tail.stats['deduplicated_pages']
    assert store.locations('a',[a.resources.keys[0].storage_key])!=store.locations('b',[b.resources.keys[0].storage_key])


def test_same_tokens_different_kv_cannot_share_and_hash_is_only_a_shortlist():
    store,tail,make=fixture();a,b=make('a',0),make('b',1)
    b.host.v_buffer[1][16]=1
    tail.persist(a,0);tail.persist(b,0)
    assert tail.stats['kv_mismatches']==1 and tail.stats['written_pages']==2


def test_forced_hash_collision_still_checks_exact_tokens():
    store,tail,make=fixture();a,b=make('a',0),make('b',1,list(range(15))+[999])
    original=b.tail_tokens.identity
    same=a.tail_tokens.identity(16)
    def collision(end): original(end);return same
    b.tail_tokens.identity=collision
    tail.persist(a,0);tail.persist(b,0)
    assert tail.stats['prefix_mismatches']==1 and tail.stats['written_pages']==2


def test_pending_partial_and_failed_write_never_become_candidates():
    store,tail,make=fixture();a=make('a',0);key=a.resources.keys[0]
    ledger=a.resources.gpu.ledgers[0];ledger.pages[key].valid_tokens=15
    with pytest.raises(RuntimeError,match='full completed'):tail.persist(a,0)
    assert not tail.candidates
    ledger.pages[key].valid_tokens=16
    def fail(keys): raise TimeoutError('DMA unknown')
    a.executor.persist=fail
    with pytest.raises(TimeoutError):tail.persist(a,0)
    assert not tail.candidates and store.claims['a']


def test_pending_store_write_not_promoted_or_aliased_and_shared_history_pin_retired():
    s=SparseBlockStore(5);s.commit(s.reserve(['history']),True);s.lookup('catalog',['history'])
    assert s.claim_shared('a',['history'],['private'])
    reservation=s.reserve(['private'])
    with pytest.raises(RuntimeError):s.promote_claim('a','private','canonical')
    assert 'private' in s.entries  # rejected promotion must not mutate state
    with pytest.raises(RuntimeError):s.retire_shared('a')
    assert s.entries['history'].pins==2
    s.commit(reservation,True);s.promote_claim('a','private','canonical')
    s.retire_shared('a');assert s.entries['history'].pins==1
    s.release('catalog');s.reset();assert len(s.free)==5
