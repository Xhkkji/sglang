"""Two real IPC clients under private MPS. Uses fixed isolated SSD49 scratch."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time
import uuid

GPUS = ('GPU-0529adb3-1539-ef40-052c-5f4e3ed26832',
        'GPU-b5512704-0747-e21a-204b-11eee2cae440')
SG = Path(__file__).resolve().parents[3]
GKV = SG.parent/'GranuleKV-multigpu'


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
    base = c.config['ssd_offset']
    raw = host.view(torch.uint8)
    raw[:1200*4096].copy_((torch.arange(1200*4096,dtype=torch.int64)*17+rank*83).to(torch.uint8))
    expected = raw[:1200*4096].clone()
    observations=[]
    def submit(op, entries):
        return c.submit(dict(operations=[op]*len(entries),
            ssd_byte_offsets=[base+i*4096 for i,_,_ in entries],
            region_ids=[r for _,r,_ in entries],region_offsets=[o for _,_,o in entries],
            lengths=[4096]*len(entries)))
    def wait(handle):
        while True:
            status = c.status(handle)
            observations.append((status.gpu_ready,status.host_ready))
            if status.ready:
                c.client.complete(handle); return
            time.sleep(.001)
    wait(submit(1, [(i,hr,ho+i*4096) for i in range(1200)]))
    raw[:1200*4096].fill_(0)
    c.gpu_tensors[0].view(torch.uint8).fill_(0)
    torch.cuda.synchronize()
    wait(submit(0, [(i,gr,go+i*4096) if i%2==0 else (i,hr,ho+i*4096)
                    for i in range(1200)]))
    gpu = c.gpu_tensors[0].view(torch.uint8).cpu()
    for i in range(1200):
        actual = gpu if i%2==0 else raw
        assert torch.equal(actual[i*4096:(i+1)*4096],expected[i*4096:(i+1)*4096])
    handles=[submit(0,[(i,hr,ho+i*4096) for i in range(a,b)]) for a,b in ((0,600),(600,1200))]
    for h in handles: wait(h)
    assert torch.equal(raw[:len(expected)],expected)
    # Reject sibling/protected writes before native submission.
    for forbidden in (4096, 30064775168 if rank==0 else 15032389632):
        from granulekv.regions import RegisteredRegion, validate_descriptors
        try:
            validate_descriptors(dict(descriptors=dict(operations=[1],ssd_byte_offsets=[forbidden],
                region_ids=[hr],region_offsets=[ho],lengths=[4096])),1,
                {hr:RegisteredRegion(hr,'host',ho,host.nbytes)},(base,c.config['ssd_bytes']))
        except ValueError: pass
        else: raise AssertionError('unsafe descriptor accepted')
    c.close()
    (Path(deployment).parent/f'result-rank-{rank}.json').write_text(json.dumps(dict(
        status='PASS',rank=rank,datatype='bfloat16_bits',bytes=1200*4096,
        mixed=True,concurrent_requests=2,partial_gpu_seen=(True,False) in observations,
        dma_closed=True),indent=2)+'\n')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--rank',type=int)
    p.add_argument('--deployment',type=Path)
    p.add_argument('--run',type=Path)
    args=p.parse_args()
    if args.rank is not None:
        child(args.rank,args.deployment); return
    users=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    if any(line.split(',')[0].strip() in GPUS for line in users.splitlines()):
        raise RuntimeError('GPU2/3 busy')
    args.run.mkdir(parents=True,exist_ok=False)
    control=Path(tempfile.mkdtemp(prefix='gkv-tp2-',dir='/dev/shm'))
    deployment=control/'deployment.json'
    starts=(15032389632,30064775168,45097160704)
    data=dict(version=1,bdf='0000:49:00.0',serial='PHAO235601Q31P9EGN',tp_size=2,
        deployment_id=uuid.uuid4().hex,ranks=[dict(rank=i,gpu_uuid=GPUS[i],device_index=i,
        offset=starts[i],length=starts[i+1]-starts[i]) for i in range(2)])
    deployment.write_text(json.dumps(data,indent=2)+'\n')
    (args.run/'control-path.txt').write_text(str(control)+'\n')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=','.join(GPUS),
        CUDA_MPS_PIPE_DIRECTORY=str(control/'mps-pipe'),CUDA_MPS_LOG_DIRECTORY=str(control/'mps-log'),
        SGLANG_GRANULEKV_ROOT=str(GKV),PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=str(GKV/'gids_module')+':'+str(SG/'python'))
    helper=GKV/'.agents/skills/granulekv-bam-bringup/scripts/mps_control.py'
    mps=[sys.executable,str(helper)]
    options=['--pipe',env['CUDA_MPS_PIPE_DIRECTORY'],'--log',env['CUDA_MPS_LOG_DIRECTORY'],
             '--gpu-uuid',env['CUDA_VISIBLE_DEVICES']]
    subprocess.run(mps+['start']+options,env=env,check=True)
    with (args.run/'owner.log').open('x') as log:
        owner=subprocess.Popen([sys.executable,'-u','-m',
            'sglang.srt.mem_cache.storage.granulekv.multigpu.owner','--deployment',str(deployment)],
            env=env,stdout=log,stderr=subprocess.STDOUT)
        deadline=time.monotonic()+120
        while not all((control/'control'/f'rank-{i}'/'control.bin').exists() for i in range(2)):
            # Protocol filename is authoritative, do not guess from class name.
            from pathlib import Path as _Path
            sys.path.insert(0,str(GKV/'gids_module'))
            from granulekv.protocol import CONTROL_FILE
            if all((control/'control'/f'rank-{i}'/CONTROL_FILE).exists() for i in range(2)): break
            if owner.poll() is not None or time.monotonic()>deadline:
                raise RuntimeError('owner startup failed; inspect owner.log and retain MPS')
            time.sleep(.1)
        children=[]
        for rank in range(2):
            childlog=(args.run/f'client-{rank}.log').open('x')
            children.append(subprocess.Popen([sys.executable,'-u',__file__,'--rank',str(rank),
                '--deployment',str(deployment)],env=env,stdout=childlog,stderr=subprocess.STDOUT))
        codes=[proc.wait(timeout=180) for proc in children]
        if any(codes):
            raise RuntimeError(f'client failure {codes}; keep owner/MPS until DMA receipt verified')
        code=owner.wait(timeout=120)
        if code or not (control/'control'/'owner-closed.json').exists():
            raise RuntimeError('owner close unconfirmed; keep MPS')
    for name in ('result-rank-0.json','result-rank-1.json','deployment.json'):
        (args.run/name).write_bytes((control/name).read_bytes())
    (args.run/'owner-closed.json').write_bytes((control/'control'/'owner-closed.json').read_bytes())
    subprocess.run(mps+['stop']+options,env=env,check=True)
    if Path('/sys/module/libnvm/refcnt').read_text().strip()!='0':
        raise RuntimeError('SSD references remain')
    (args.run/'result.json').write_text(json.dumps(dict(status='PASS',ranks=2,
        dma_closed=True,mps_stopped=True,protected_prefix_untouched=True))+'\n')
    print('PASS',args.run,flush=True)

if __name__=='__main__': main()
