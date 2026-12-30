"""Two real IPC clients under private MPS. Uses fixed isolated SSD49 scratch."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time
import uuid

SG = Path(__file__).resolve().parents[3]
GKV = SG.parent / 'GranuleKV'
DEPLOY = runpy.run_path(str(SG/'scripts/cache_deployment.py'))
GPUS = DEPLOY["TP2_GPUS"]
if os.environ.get("GKV_SEMANTIC_GPUS") == "0,1":
    http_pair = (os.environ.get("GKV_SEMANTIC"), os.environ.get("GKV_LOOGLE_TASK")) == ("http", "serve")
    demand_pair = (
        os.environ.get("GKV_SEMANTIC") == "pressure"
        and os.environ.get("GKV_ARM") == "demand"
        and os.environ.get("GKV_DEMAND_POLICY") in {f"P{i}" for i in range(7)}
        and not os.environ.get("GKV_LOOGLE_TASK")
        and os.environ.get("GRANULEKV_TP_MODEL_GATE") == "1"
        and os.environ.get("GRANULEKV_TP_PERFORMANCE") == "1"
        and os.environ.get("GRANULEKV_TP_GATE_TOKENS") == "131072"
    )
    if not (http_pair or demand_pair or os.environ.get("GKV_AGENT") or "--check-ssd49-489" in sys.argv):
        raise ValueError("alternative pair requires a reviewed HTTP, Agent or demand gate")
    GPUS = (
        "GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c",
        "GPU-cfa93a9f-ec9d-4e1d-7130-4733ac28a5c4",
    )


def child(rank, deployment):
    import torch
    from sglang.srt.mem_cache.storage.granulekv.multigpu.connector import MultiGPUConnector
    torch.cuda.set_device(rank)
    c = MultiGPUConnector([(4*1024*1024,), (4*1024*1024,)], torch.bfloat16,
                         f'cuda:{rank}', deployment=deployment, rank=rank)
    host = c.allocate_host((8*1024*1024,))
    c.start()
    hr, ho = c.region(host.data_ptr(), host.untyped_storage().nbytes())
    gr, go = c.region(c.gpu_tensors[0].data_ptr(), c.gpu_tensors[0].nbytes)
    base, count = c.write_range
    raw = host.view(torch.uint8)
    if c.mapped_scratch:
        from granulekv.multigpu.g202_extents import COUNT, EXTENT
        offsets = [i * EXTENT + d for i in range(COUNT) for d in (0, EXTENT-4096)]
        # A distinct int32 marker for each rank/extent/edge detects aliasing.
        raw[:len(offsets)*4096].view(torch.int32).view(-1,1024).copy_(
            (torch.arange(len(offsets), dtype=torch.int32) + 1000*(rank+1))[:,None])
    else:
        offsets = [i*4096 for i in range(1200)]
        raw[:1200*4096].copy_((torch.arange(1200*4096,dtype=torch.int64)*17+rank*83).to(torch.uint8))
    n = len(offsets)
    expected = raw[:n*4096].clone()
    observations=[]
    def submit(op, entries):
        return c.submit(dict(operations=[op]*len(entries),
            ssd_byte_offsets=[base+offsets[i] for i,_,_ in entries],
            region_ids=[r for _,r,_ in entries],region_offsets=[o for _,_,o in entries],
            lengths=[4096]*len(entries)))
    def wait(handle):
        while True:
            status = c.status(handle)
            observations.append((status.gpu_ready,status.host_ready))
            if status.ready:
                c.client.complete(handle); return
            time.sleep(.001)
    wait(submit(1, [(i,hr,ho+i*4096) for i in range(n)]))
    raw[:n*4096].fill_(0)
    c.gpu_tensors[0].view(torch.uint8).fill_(0)
    torch.cuda.synchronize()
    wait(submit(0, [(i,gr,go+i*4096) if i%2==0 else (i,hr,ho+i*4096)
                    for i in range(n)]))
    gpu = c.gpu_tensors[0].view(torch.uint8).cpu()
    for i in range(n):
        actual = gpu if i%2==0 else raw
        assert torch.equal(actual[i*4096:(i+1)*4096],expected[i*4096:(i+1)*4096])
    handles=[submit(0,[(i,hr,ho+i*4096) for i in range(a,b)]) for a,b in ((0,n//2),(n//2,n))]
    for h in handles: wait(h)
    assert torch.equal(raw[:len(expected)],expected)
    # Reject sibling/protected writes before native submission.
    from granulekv.multigpu.g202 import STARTS
    for forbidden in (4096, STARTS[1-rank], base-4096, base+count):
        from granulekv.regions import RegisteredRegion, validate_descriptors
        try:
            validate_descriptors(dict(descriptors=dict(operations=[1],ssd_byte_offsets=[forbidden],
                region_ids=[hr],region_offsets=[ho],lengths=[4096])),1,
                {hr:RegisteredRegion(hr,'host',ho,host.nbytes)},(base,count))
        except ValueError: pass
        else: raise AssertionError('unsafe descriptor accepted')
    c.close()
    (Path(deployment).parent/f'result-rank-{rank}.json').write_text(json.dumps(dict(
        status='PASS',rank=rank,datatype='bfloat16_bits',bytes=n*4096,
        mixed=True,concurrent_requests=2,partial_gpu_seen=(True,False) in observations,
        dma_closed=True),indent=2)+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--check-ssd49-489', action='store_true',
                   help='Overwrite the first and last 4 KiB of each mapped TP2 scratch extent')
    p.add_argument('--rank',type=int)
    p.add_argument('--deployment',type=Path)
    p.add_argument('--run',type=Path)
    p.add_argument('--curve-trace',type=Path,
                   help='Run independent real IO curves using a closed 128K trace. Overwrites rank scratch.')
    args=p.parse_args()
    sys.path.insert(0, str(GKV/'gids_module'))
    from granulekv.multigpu.g202 import g202_leases
    curve = args.curve_trace is not None
    agent = os.environ.get("GKV_AGENT")
    if args.check_ssd49_489 and (agent or curve or os.environ.get('GRANULEKV_TP_MODEL_GATE')
                               or os.environ.get("GKV_LOOGLE_TASK")):
        p.error("extent check requires a dedicated IO gate")
    if agent and (curve or args.rank is not None or not args.run or not args.run.is_absolute()
                  or any(os.getenv(k) for k in ("GKV_LOOGLE_TASK", "GKV_SEMANTIC", "GKV_SNAPSHOT",
                      "GKV_BOUNDED_BUILD", "GKV_ARM", "GRANULEKV_TP_PRP_MATRIX"))
                  or [os.getenv("GRANULEKV_TP_" + k) for k in
                      ("MODEL_GATE", "GATE_TOKENS", "GATE_OUTPUT", "GATE_OVERLAP")] != ["1","32768","512","1"]):
        p.error("Agent replay requires its dedicated TP2 model gate")
    if curve:
        if (not args.run or not args.run.is_absolute() or args.rank is not None
                or os.environ.get('GRANULEKV_TP_MODEL_GATE') == '1'):
            p.error('IO curves require a dedicated absolute --run and no model/child options')
        if not (args.curve_trace/'analysis.json').is_file():
            p.error('analyze the 128K trace before replay')
        sys.path.insert(0,str(GKV/'tests/manual'))
        from io_geometry import windows
        for rank in (0, 1):
            windows(args.curve_trace,rank)
    if args.rank is not None:
        child(args.rank,args.deployment); return
    DEPLOY["check_checkout"]()
    users=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    if any(line.split(',')[0].strip() in GPUS for line in users.splitlines()):
        raise RuntimeError('selected GPU pair busy')
    args.run.mkdir(parents=True,exist_ok=False)
    control=Path(tempfile.mkdtemp(prefix='gkv-tp2-',dir='/dev/shm'))
    deployment=control/'deployment.json'
    data=dict(version=1,bdf='0000:49:00.0',serial='PHAO235601Q31P9EGN',tp_size=2,
        deployment_id=uuid.uuid4().hex,ranks=[asdict(x) for x in g202_leases(GPUS)])
    if args.check_ssd49_489 or (agent and json.loads(agent).get("ssd_pool", "legacy") != "legacy"):
        from granulekv.multigpu.g202_extents import DIGEST, POOL, mapped_leases
        if agent and json.loads(agent)["ssd_pool"] != POOL:
            p.error("unknown Agent SSD pool")
        data.update(version=2, ssd_pool=POOL, map_sha256=DIGEST,
                    ranks=[asdict(x) for x in mapped_leases(GPUS)])
    loogle = os.environ.get("GKV_LOOGLE_TASK")
    if loogle:
        if loogle not in ("build", "verify", "serve") or curve or os.environ.get("GRANULEKV_TP_MODEL_GATE") != "1":
            p.error("invalid LooGLE launch")
        data["loogle"] = loogle
    deployment.write_text(json.dumps(data,indent=2)+'\n')
    (args.run/'control-path.txt').write_text(str(control)+'\n')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(GPUS),
        CUDA_MPS_PIPE_DIRECTORY=str(control/'mps-pipe'),CUDA_MPS_LOG_DIRECTORY=str(control/'mps-log'),
        SGLANG_GRANULEKV_ROOT=str(GKV),PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=str(GKV/'gids_module')+':'+str(SG/'python'))
    # Fail before opening the controller if a baseline checkout shadows this experiment.
    check_paths = """
import hashlib, json, os, subprocess, sys
from pathlib import Path
import sglang, granulekv
from granulekv.io import granulekv_native
g = Path(os.environ['SGLANG_GRANULEKV_ROOT'])
native = sys.modules['granulekv_native.granulekv_native']
paths = dict(engine=Path(sglang.__file__).resolve(), gkv=Path(granulekv.__file__).resolve(),
             native=Path(native.__file__).resolve(), ipc=(g/'gids_module/build/libgranulekv_cuda_ipc.so').resolve())
for key, path in paths.items():
    expected = g.parent/'sglang' if key=='engine' else g
    if not path.is_file() or not path.is_relative_to(expected):
        raise RuntimeError(f'wrong {key} checkout: {path}')
if not (g/'gids_module/granulekv/multigpu').is_dir() or not hasattr(native, 'SharedController'):
    raise RuntimeError('Rebuild the GranuleKV multi-GPU extension before running TP2')
if sys.argv[2] == "2":
    if not hasattr(granulekv_native.GranuleKVIO, "set_extent_map"):
        raise RuntimeError("rebuild GranuleKV with SSD extent support")
def revision(repo):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    return dict(branch=git('branch', '--show-current'), commit=git('rev-parse', 'HEAD'),
                changes=git('status', '--porcelain'))
output = Path(sys.argv[1])
engine = revision(g.parent/'sglang')
version = revision(g)
version['native_sha256'] = hashlib.sha256(paths['native'].read_bytes()).hexdigest()
output.with_name('sglang-version.json').write_text(json.dumps(engine, indent=2))
output.with_name('granulekv-version.json').write_text(json.dumps(version, indent=2))
Path(sys.argv[1]).write_text(json.dumps(paths, default=str, indent=2))
"""
    subprocess.run([sys.executable,'-c',check_paths,str(args.run/'paths.json'),str(data['version'])],env=env,check=True)
    model_gate=os.environ.get('GRANULEKV_TP_MODEL_GATE')=='1'
    if model_gate:
        runpy.run_path(str(SG/'scripts/dependencies/flashinfer-4401/runtime.py'))['configure'](env)
        cuda=str(Path(sys.prefix)/'lib/python3.11/site-packages/nvidia/cu13')
        env.update(SGLANG_GRANULEKV_TP_DEPLOYMENT=str(deployment),SGLANG_GRANULEKV_POLICY='mix',
            SGLANG_GRANULEKV_CLOSED_RECEIPT=str(args.run/'runtime-closed.json'),
            CUDA_HOME=cuda,PATH=cuda+'/bin:'+env['PATH'],CXX='/usr/bin/g++-13',CC='/usr/bin/gcc-13',
            NVCC_CCBIN='/usr/bin/g++-13',
            SGLANG_JIT_CACHE_DIR=str(Path.home()/'.cache/sglang/jit-multigpu'),
            TORCH_EXTENSIONS_DIR=str(Path.home()/'.cache/torch_extensions/sglang-multigpu'),
            FLASHINFER_WORKSPACE_BASE=str(SG.parent/'dependencies/flashinfer-multigpu-workspace'),
            OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
        # Before MPS/controller/DMA: prove range/protected-prefix identity and
        # exact per-rank model capacity, including recompute/private tails.
        check = '''
import json, os
from types import SimpleNamespace as NS
from pathlib import Path
from sglang.srt.mem_cache.storage.granulekv.multigpu.deployment import read_deployment
from sglang.srt.mem_cache.storage.granulekv.multigpu.preflight import capacity, validate_model
from transformers import AutoConfig
_, leases = read_deployment(os.environ['SGLANG_GRANULEKV_TP_DEPLOYMENT'])
hf=AutoConfig.from_pretrained(os.getenv("GKV_MODEL_14B", "/data/xhk/models/Qwen2.5-14B-Instruct-1M"),local_files_only=True)
from sglang.srt.utils.hf_transformers import get_sparse_attention_config
native_sparse=get_sparse_attention_config(os.getenv("GKV_MODEL_14B", "/data/xhk/models/Qwen2.5-14B-Instruct-1M"))
if native_sparse:
    hf.dual_chunk_attention_config['sparse_attention_config']=native_sparse
    hf.dual_chunk_attention_config.setdefault('sparse_attention_enabled',True)
counts=[int(x) for x in os.environ.get('GRANULEKV_TP_GATE_TOKENS','1024,8192').split(',')]
output=int(os.environ.get('GRANULEKV_TP_GATE_OUTPUT','32'))
longest=max(counts)
args=NS(tp_size=2,pp_size=1,page_size=16,disable_cuda_graph=True,
    disable_overlap_schedule=os.environ.get('GRANULEKV_TP_GATE_OVERLAP')!='1',
    enable_hierarchical_cache=False,enable_mixed_chunk=False,
    speculative_algorithm=None,attention_backend='dual_chunk_flash_attn',
    hicache_size=16*1024**3/1e9 if longest>65536 else 8,chunked_prefill_size=1024)
gpu_tokens=max(65536,longest+2048)
if os.getenv("GKV_AGENT"):
    import sys
    sys.path.insert(0,os.environ["GKV_MANUAL_DIR"])
    from agent_run import budget
    gpu_tokens,args.hicache_size=budget(json.loads(os.environ["GKV_AGENT"]))
validate_model(args,NS(hf_config=hf,dtype='bfloat16',context_len=max(16384,longest+max(output+32,2048))))
from granulekv.multigpu.g202 import write_range
if os.getenv("GKV_SNAPSHOT"):
    if os.environ.get("GKV_ARM")!="demand" or counts!=[131072] or os.getenv("GKV_BOUNDED_BUILD"):
        raise ValueError("invalid bounded experiment")
    import sys
    sys.path.insert(0,os.environ["GKV_MANUAL_DIR"])
    from bounded_trial import preflight
    checks=preflight(hf,leases,output)
else:
    checks=[capacity(hf.to_dict(),input_tokens=n,output_tokens=output,batch=2,
    rank_bytes=write_range(lease)[1],host_bytes=int(args.hicache_size*1e9),
    gpu_tokens=gpu_tokens) for n in counts for lease in leases]
Path(os.environ['GRANULEKV_TP_GATE_RUN'],'preflight.json').write_text(json.dumps(checks,indent=2)+'\\n')
'''
        env["GKV_MANUAL_DIR"]=str(Path(__file__).parent.resolve())
        env['GRANULEKV_TP_GATE_RUN']=str(args.run)
        subprocess.run([sys.executable,'-c',check],env=env,check=True)
    if agent:
        subprocess.run([sys.executable, str(Path(__file__).with_name("agent_run.py")), "check"],
                       env=env, check=True)
    if loogle:
        subprocess.run([sys.executable, str(Path(__file__).with_name("loogle_run.py")), "check"],
                       env=env, check=True)
    if curve:
        env.update(GKV_CURVE_RUN=str(args.run), GKV_CURVE_TRACE=str(args.curve_trace.resolve()),
                   OMP_NUM_THREADS='6', MKL_NUM_THREADS='6')
    helper=GKV/'.agents/skills/granulekv-bam-bringup/scripts/mps_control.py'
    mps=[sys.executable,str(helper)]
    options=['--pipe',env['CUDA_MPS_PIPE_DIRECTORY'],'--log',env['CUDA_MPS_LOG_DIRECTORY'],
             '--gpu-uuid',env['CUDA_VISIBLE_DEVICES']]
    users = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    if any(line.split(',')[0].strip() in GPUS for line in users.splitlines()):
        raise RuntimeError('selected GPU pair became busy during preflight')
    subprocess.run(mps+['start']+options,env=env,check=True)
    with (args.run/'owner.log').open('x') as log:
        owner_entry = ([str(GKV/'tests/manual/io_curve_owner.py')] if curve else
                       ['-m','sglang.srt.mem_cache.storage.granulekv.multigpu.owner'])
        owner=subprocess.Popen([sys.executable,'-u',*owner_entry,'--deployment',str(deployment)],
            env=env,stdout=log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+120
        while not all((control/'control'/f'rank-{i}'/'control.bin').exists() for i in range(2)):
            # Protocol filename is authoritative, do not guess from class name.
            from pathlib import Path as _Path
            from granulekv.protocol import CONTROL_FILE
            if all((control/'control'/f'rank-{i}'/CONTROL_FILE).exists() for i in range(2)): break
            if owner.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError('owner startup failed; inspect owner.log and retain MPS')
            time.sleep(.1)
        children=[]
        if model_gate:
            model_log=(args.run/'model.log').open('x')
            command=[sys.executable,'-u',str(Path(__file__).with_name('agent_run.py' if agent else 'loogle_run.py' if loogle else 'run_multigpu_model_gate.py')),
                     '--worker',str(args.run)]
            children.append(subprocess.Popen(command,env=env,stdout=model_log,stderr=subprocess.STDOUT))
        else:
            entry = str(GKV/'tests/manual/io_curve.py') if curve else __file__
            for rank in range(2):
                flags = ['--check-ssd49-489'] if args.check_ssd49_489 else []
                childlog=(args.run/f'client-{rank}.log').open('x')
                children.append(subprocess.Popen([sys.executable,'-u',entry,*flags,'--rank',str(rank),
                    '--deployment',str(deployment)],env=env,stdout=childlog,stderr=subprocess.STDOUT))
        # The paired PRP matrix has its own per-request progress watchdog.
        # Keep the DMA owner supervised through all measured requests.
        matrix = model_gate and (os.environ.get('GRANULEKV_TP_PRP_MATRIX') == '1' or os.environ.get('GKV_SEMANTIC') == 'pressure')
        codes=[proc.wait() if curve or matrix or loogle or agent else proc.wait(timeout=1800 if model_gate else 180) for proc in children]
        # Keep the launcher alive through owner teardown even if an engine
        # child fails. Exiting the outer command can make its supervisor reap
        # remaining descendants before the driver's close receipt is emitted.
        deadline=time.monotonic()+150
        while owner.poll() is None:
            if time.monotonic()>deadline:
                print('Owner teardown unconfirmed; retaining launcher and MPS: '+str(control),flush=True)
                deadline=time.monotonic()+60
            time.sleep(.2)
        code=owner.returncode
        if any(codes) and (control/'control'/'owner-closed.json').exists():
            (args.run/'owner-closed.json').write_bytes((control/'control'/'owner-closed.json').read_bytes())
            if Path('/sys/module/libnvm/refcnt').read_text().strip()=='0':
                for attempt in range(10):
                    stopped=subprocess.run(mps+['stop']+options,env=env,capture_output=True,text=True)
                    if stopped.returncode==0: break
                    time.sleep(1)
                if stopped.returncode==0:
                    (args.run/'cleanup.json').write_text(json.dumps(dict(dma_closed=True,mps_stopped=True))+'\n')
            raise RuntimeError(f'client failure {codes}; owner close collected: '+str(args.run))
        if code or not (control/'control'/'owner-closed.json').exists():
            raise RuntimeError('owner close unconfirmed; keep MPS')
    for name in (('deployment.json',) if model_gate else ('result-rank-0.json','result-rank-1.json','deployment.json')):
        (args.run/name).write_bytes((control/name).read_bytes())
    (args.run/'owner-closed.json').write_bytes((control/'control'/'owner-closed.json').read_bytes())
    if curve or loogle or agent or args.check_ssd49_489:
        for rank in (0,1):
            receipt=control/'control'/f'rank-{rank}'/'rank-closed.json'
            record=json.loads(receipt.read_text())
            if (not record.get('dma_closed') or record.get('failed') or record['rank']!=rank
                    or record['deployment_id']!=data['deployment_id']):
                raise RuntimeError('rank closure unconfirmed; retain MPS')
            (args.run/f'rank-{rank}-closed.json').write_bytes(receipt.read_bytes())
    subprocess.run(mps+['stop']+options,env=env,check=True)
    if Path('/sys/module/libnvm/refcnt').read_text().strip()!='0':
        raise RuntimeError('SSD references remain')
    if model_gate and json.loads((args.run/'model-result.json').read_text())['status']!='PASS':
        raise RuntimeError('model gate failed')
    (args.run/'result.json').write_text(json.dumps(dict(status='PASS',ranks=2,
        dma_closed=True,mps_stopped=True,protected_prefix_untouched=True))+'\n')
    print('PASS',args.run,flush=True)

if __name__=='__main__': main()
