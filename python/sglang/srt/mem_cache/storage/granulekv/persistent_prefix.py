"""One immutable local experiment corpus. KV stays on SSD; metadata stays here.

No general crash-recovery database: BUILDING is protected but never importable.
The device lock serializes registry creation, building, import and normal IO.
"""
import hashlib
import json
import os
from pathlib import Path
import uuid

LOCAL = Path('/home/xhk/llm-inference/sglang/python/sglang/srt/mem_cache/storage/granulekv/local-prefixes')
REGISTRY = LOCAL/'registry.json'


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.pending')
    with temporary.open('x') as stream:
        json.dump(value,stream,indent=2)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary,path)
    fd = os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def registry(path=REGISTRY):
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    from .config import TARGET,SERIAL,APPROVED_START,APPROVED_END
    if (value.get('version')!=1 or value.get('state') not in ('BUILDING','READY')
            or value.get('bdf')!=TARGET or value.get('serial')!=SERIAL
            or type(value.get('start')) is not int or type(value.get('end')) is not int
            or not APPROVED_START<=value['start']<value['end']<=APPROVED_END
            or value['start']%4096 or value['end']%4096):
        raise RuntimeError('invalid persistent prefix registry; refuse SSD use')
    return value


def builder(record):
    return (record is not None and record['state']=='BUILDING'
            and os.environ.get('SGLANG_GRANULEKV_PREFIX_BUILD')==record['build_token'])


def excluded_slots(config,page_bytes,capacity,record):
    if record is None or builder(record):
        return set()
    base=config['ssd_offset']
    first=max(0,(record['start']-base)//page_bytes)
    end=min(capacity,(record['end']-base+page_bytes-1)//page_bytes)
    return set(range(first,max(first,end)))


def protect_writes(descriptors,record):
    if record is None or builder(record):
        return
    for op,offset,length in zip(descriptors['operations'],descriptors['ssd_byte_offsets'],descriptors['lengths'],strict=True):
        if op and offset<record['end'] and offset+length>record['start']:
            raise RuntimeError('write intersects immutable persistent SSD prefix')


def weight_identity(model):
    model=Path(model)
    index=model/'model.safetensors.index.json'
    names=sorted(set(json.loads(index.read_text())['weight_map'].values()))
    names+=['config.json','model.safetensors.index.json']
    return {name:sha256_file(model/name) for name in names}


def prepare_build(tokens_path,source_path,model,*,page_bytes=917504):
    from .ownership import claim_device
    from .config import load_config
    with claim_device():
        if REGISTRY.exists():
            raise RuntimeError('persistent corpus already exists; never overwrite implicitly')
        ids=json.loads(Path(tokens_path).read_text())
        if len(ids)!=262144 or any(type(x) is not int or x<0 for x in ids):
            raise ValueError('expected exactly 256K token IDs')
        cfg=load_config()
        LOCAL.mkdir(parents=True,exist_ok=True)
        directory=LOCAL/'qwen25-7b-256k-v1'
        directory.mkdir(exist_ok=False)
        (directory/'tokens.json').write_text(json.dumps(ids,separators=(',',':')))
        (directory/'source.json').write_bytes(Path(source_path).read_bytes())
        weights=weight_identity(model)
        atomic_json(directory/'weights.json',weights)
        record=dict(version=1,state='BUILDING',bdf=cfg['bdf'],serial=cfg['serial'],
            start=cfg['ssd_offset'],end=cfg['ssd_offset']+len(ids)//16*page_bytes,
            directory=str(directory),build_token=uuid.uuid4().hex,
            config=cfg,page_bytes=page_bytes,tokens=len(ids),
            tokens_sha256=sha256_file(directory/'tokens.json'))
        if record['end']>cfg['ssd_offset']+cfg['ssd_bytes']:
            raise ValueError('corpus exceeds approved configured storage')
        atomic_json(REGISTRY,record)
        return record


def export_catalog(catalog):
    import torch
    record=registry()
    if not builder(record) or len(catalog.records)!=1:
        raise RuntimeError('export requires the one protected building corpus')
    prefix=next(iter(catalog.records.values()))
    if prefix.tokens!=record['tokens'] or catalog.runtime.gpu.page_bytes!=record['page_bytes']:
        raise ValueError('prefix geometry mismatch')
    slots=catalog.runtime.store.locations(prefix.lease,[k.storage_key for k in prefix.keys])
    expected=list(range(record['tokens']//16))
    if slots!=expected or catalog.runtime.config!=record['config']:
        raise RuntimeError('build did not occupy the reserved contiguous slots')
    checked=catalog.verify()  # Real SSD readback; staging is released afterward.
    if checked!=len(expected): raise RuntimeError('incomplete SSD verification')
    directory=Path(record['directory'])
    summary=directory/'summaries.pt'
    with summary.open('xb') as stream:
        torch.save(prefix.summaries.cpu(),stream);stream.flush();os.fsync(stream.fileno())
    manifest=dict(version=1,namespace=catalog.namespace,tokens=prefix.tokens,slots=slots,
        keys=[dict(namespace=k.namespace,identity=k.identity) for k in prefix.keys],
        payload_sha256=prefix.payload_sha256,summary_sha256=sha256_file(summary),
        weights_sha256=sha256_file(directory/'weights.json'),tokens_sha256=record['tokens_sha256'])
    atomic_json(directory/'manifest.json',manifest)
    record.update(state='READY',manifest_sha256=sha256_file(directory/'manifest.json'))
    atomic_json(REGISTRY,record)
    return dict(tokens=prefix.tokens,verified_pages=checked,start=record['start'],end=record['end'])


def import_catalog(catalog,model):
    import torch
    from .sparse_prefix import CommittedPrefix
    from .store import Entry
    record=registry()
    if record is None or record['state']!='READY' or catalog.records:
        raise RuntimeError('import needs a READY corpus and an empty catalog')
    if catalog.runtime.config!=record['config'] or catalog.runtime.gpu.page_bytes!=record['page_bytes']:
        raise ValueError('storage configuration/geometry differs from persisted corpus')
    directory=Path(record['directory'])
    if sha256_file(directory/'manifest.json')!=record['manifest_sha256']:
        raise ValueError('manifest checksum mismatch')
    manifest=json.loads((directory/'manifest.json').read_text())
    if manifest['namespace']!=catalog.namespace:
        raise ValueError('model configuration/precision namespace mismatch')
    for name,field in [('tokens.json','tokens_sha256'),('summaries.pt','summary_sha256'),('weights.json','weights_sha256')]:
        if sha256_file(directory/name)!=manifest[field]: raise ValueError(name+' checksum mismatch')
    if weight_identity(model)!=json.loads((directory/'weights.json').read_text()):
        raise ValueError('model weight fingerprint mismatch')
    ids=json.loads((directory/'tokens.json').read_text())
    keys=catalog.keys(ids)
    if [dict(namespace=k.namespace,identity=k.identity) for k in keys]!=manifest['keys']:
        raise ValueError('token prefix identity mismatch')
    slots=manifest['slots']
    if slots!=list(range(len(keys))) or len(ids)!=record['tokens']:
        raise ValueError('persisted mapping mismatch')
    summaries=torch.load(directory/'summaries.pt',map_location='cpu',weights_only=True)
    pool=catalog.runtime.pool
    if summaries.shape!=(pool.layer_num,len(keys),2,pool.head_num,pool.head_dim) or summaries.dtype!=pool.k_buffer[0].dtype:
        raise ValueError('summary geometry mismatch')
    store=catalog.runtime.store
    lease='persistent-prefix:'+record['manifest_sha256']
    identity=tuple(k.storage_key for k in keys)
    with store.lock:
        if store.entries or store.leases or not set(slots)<=store.excluded:
            raise RuntimeError('import must precede allocation and reserve every corpus slot')
        for key,slot in zip(identity,slots): store.entries[key]=Entry(slot,valid=True,pins=1)
        store.leases[lease]=dict(zip(identity,slots))
    prefix=CommittedPrefix(keys,len(ids),summaries,tuple(manifest['payload_sha256']),lease)
    catalog.records[identity]=prefix
    # A bad read never becomes a successful import. Keep pins on failure.
    try:
        verified=catalog.verify()
        if verified!=len(keys):
            raise RuntimeError('incomplete persistent SSD readback')
    except BaseException:
        # Keep the SSD pins/staging on unknown IO, but never expose a failed
        # corpus to subsequent prefix matching after the RPC reports an error.
        catalog.records.pop(identity,None)
        raise
    return dict(tokens=len(ids),verified_pages=verified,manifest_sha256=record['manifest_sha256'])
