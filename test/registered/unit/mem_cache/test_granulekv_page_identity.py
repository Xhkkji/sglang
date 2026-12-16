import base64
import os
import pickle
import subprocess
import sys

from sglang.srt.mem_cache.storage.granulekv.sparse_residency import Owner, PageKey


def test_cached_identity_hash_preserves_namespaces_and_private_generations():
    a=PageKey('model','prefix',Owner('request',1))
    b=PageKey('model','prefix',Owner('request',1))
    assert a==b and hash(a)==hash(b)
    assert {a:'value'}[b]=='value'
    assert len({a,PageKey('other','prefix',a.private_owner),
                PageKey('model','prefix',Owner('request',2)),PageKey('model','prefix')})==4


def test_pickled_key_recomputes_hash_under_another_python_hash_seed():
    payload=base64.b64encode(pickle.dumps(PageKey('model','prefix',Owner('request',1)))).decode()
    code='''import base64,pickle,sys
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import PageKey,Owner
key=pickle.loads(base64.b64decode(sys.argv[1]))
fresh=PageKey('model','prefix',Owner('request',1))
assert key==fresh and hash(key)==hash(fresh)
assert {key:1}[fresh]==1
'''
    subprocess.run([sys.executable,'-c',code,payload],check=True,
                   env=dict(os.environ,PYTHONHASHSEED='149'))
