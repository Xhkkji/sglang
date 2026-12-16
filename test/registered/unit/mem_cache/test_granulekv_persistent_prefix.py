import json
import pytest
from sglang.srt.mem_cache.storage.granulekv.persistent_prefix import excluded_slots,protect_writes,registry
from sglang.srt.mem_cache.storage.granulekv.store import BlockStore,Entry
from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore


def record():
 return dict(version=1,state='READY',bdf='0000:49:00.0',serial='PHAO235601Q31P9EGN',start=4096,end=4096+8192,build_token='secret')


def test_partial_slot_intersections_excluded():
 assert excluded_slots({'ssd_offset':4096},4096,10,record())=={0,1}
 r=record();r['start']+=4096;r['end']+=4096
 assert excluded_slots({'ssd_offset':4096},8192,10,r)=={0,1}


def test_write_guard_and_build_scope(monkeypatch):
 d=dict(operations=[0,1],ssd_byte_offsets=[4096,12288],lengths=[4096,4096])
 protect_writes(d,record())
 d['ssd_byte_offsets'][1]=8192
 with pytest.raises(RuntimeError):protect_writes(d,record())
 monkeypatch.setenv('SGLANG_GRANULEKV_PREFIX_BUILD','secret')
 with pytest.raises(RuntimeError):protect_writes(d,record())
 r=record();r['state']='BUILDING';protect_writes(d,r)
 monkeypatch.setenv('SGLANG_GRANULEKV_PREFIX_BUILD','wrong')
 with pytest.raises(RuntimeError):protect_writes(d,r)


@pytest.mark.parametrize('cls',[BlockStore,SparseBlockStore])
def test_reset_and_eviction_cannot_reclaim_corpus(cls):
 s=cls(4);s.exclude({0,1});s.entries['prefix']=Entry(0,valid=True,pins=0)
 r=s.reserve(['a','b']);assert set(r.values())=={2,3};s.commit(r,True)
 r=s.reserve(['c','d']);assert set(r.values())=={2,3};s.commit(r,True)
 s.reset();assert set(s.free)=={2,3}
 if cls is SparseBlockStore:
  assert s.claim('private',['x','y']);assert set(s.claims['private'].values())=={2,3}
  assert not s.claim('too-many',['z'])


def test_corrupt_registry_fails_closed(tmp_path):
 p=tmp_path/'registry.json';p.write_text(json.dumps(record()));assert registry(p)['state']=='READY'
 r=record();r['serial']='wrong';p.write_text(json.dumps(r))
 with pytest.raises(RuntimeError):registry(p)
 p.write_text('{broken')
 with pytest.raises(ValueError):registry(p)


@pytest.mark.parametrize("readback_failure",[False,True])
def test_import_validates_artifacts_before_publishing(monkeypatch,tmp_path,readback_failure):
 import torch
 from types import SimpleNamespace
 from sglang.srt.mem_cache.storage.granulekv import persistent_prefix as module
 from sglang.srt.mem_cache.storage.granulekv.sparse_residency import PageKey
 directory=tmp_path/'corpus';directory.mkdir()
 cfg={'ssd_offset':4096}; keys=(PageKey('test','a'),PageKey('test','b'))
 (directory/'tokens.json').write_text(json.dumps(list(range(32))))
 (directory/'weights.json').write_text(json.dumps({'weights':'hash'}))
 torch.save(torch.zeros((1,2,2,1,2),dtype=torch.float16),directory/'summaries.pt')
 m=dict(namespace='test',slots=[0,1],keys=[dict(namespace=k.namespace,identity=k.identity) for k in keys],
        tokens_sha256=module.sha256_file(directory/'tokens.json'),weights_sha256=module.sha256_file(directory/'weights.json'),
        summary_sha256=module.sha256_file(directory/'summaries.pt'),payload_sha256=['hash'])
 def write_manifest():
  (directory/'manifest.json').write_text(json.dumps(m))
  return module.sha256_file(directory/'manifest.json')
 r=dict(state='READY',config=cfg,page_bytes=917504,tokens=32,directory=str(directory),manifest_sha256=write_manifest())
 monkeypatch.setattr(module,'registry',lambda:r)
 monkeypatch.setattr(module,'weight_identity',lambda _: {'weights':'hash'})
 store=SparseBlockStore(4);store.exclude({0,1})
 pool=SimpleNamespace(layer_num=1,head_num=1,head_dim=2,k_buffer=[torch.zeros(1,dtype=torch.float16)])
 cat=SimpleNamespace(namespace='test',records={},keys=lambda _: keys,
     runtime=SimpleNamespace(config=cfg,gpu=SimpleNamespace(page_bytes=917504),pool=pool,store=store),verify=lambda:2)
 m['namespace']='wrong';r['manifest_sha256']=write_manifest()
 with pytest.raises(ValueError,match='namespace'):module.import_catalog(cat,'model')
 assert not cat.records and not store.entries
 m['namespace']='test';m['slots']=[0,0];r['manifest_sha256']=write_manifest()
 with pytest.raises(ValueError,match='mapping'):module.import_catalog(cat,'model')
 assert not store.entries
 m['slots']=[0,1];r['manifest_sha256']=write_manifest()
 if readback_failure:
  def fail(): raise RuntimeError('readback failed')
  cat.verify=fail
  with pytest.raises(RuntimeError,match='readback failed'):module.import_catalog(cat,'model')
  assert not cat.records and all(e.pins==1 for e in store.entries.values())
  return
 result=module.import_catalog(cat,'model')
 assert result['verified_pages']==2 and len(cat.records)==1
 assert all(e.valid and e.pins==1 for e in store.entries.values())
 assert set(store.free)=={2,3}


def test_building_corpus_cannot_be_imported(monkeypatch):
 from sglang.srt.mem_cache.storage.granulekv import persistent_prefix as module
 from types import SimpleNamespace
 monkeypatch.setattr(module,'registry',lambda:dict(state='BUILDING'))
 with pytest.raises(RuntimeError,match='READY'):
  module.import_catalog(SimpleNamespace(records={}), 'model')
