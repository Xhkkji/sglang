"""Real SSD acceptance of the production daemon connector, no model/oracle IO shim."""
import json
import time
import torch
from sglang.srt.mem_cache.storage.granulekv.daemon_connector import DaemonConnector


def main():
    from pathlib import Path
    import os
    if os.environ.get("GKV_TP1_BANK_BUILD") or os.environ.get("SGLANG_GRANULEKV_PREFIX_BUILD"):
        raise RuntimeError("IO gate cannot write a persistent pool")
    connector = DaemonConnector([(8*1024*1024//2,), (8*1024*1024//2,)],torch.float16,'cuda:0')
    host = connector.allocate_host((16*1024*1024//2,))
    connector.start()
    torch.manual_seed(42)
    host.copy_(torch.rand_like(host))
    base = connector.write_range[0]
    hr, ho = connector.region(host.data_ptr(),host.untyped_storage().nbytes())
    gr, go = connector.region(connector.gpu_tensors[0].data_ptr(),connector.gpu_tensors[0].nbytes)
    def batch(op, entries):
        return dict(operations=[op]*len(entries),ssd_byte_offsets=[base+i*4096 for i,_,_ in entries],
                    region_ids=[r for _,r,_ in entries],region_offsets=[o for _,_,o in entries],lengths=[4096]*len(entries))
    observations=[]
    def wait(handle):
        while True:
            status=connector.status(handle)
            observations.append((status.gpu_ready,status.host_ready))
            if status.ready:
                connector.client.complete(handle)
                return
            time.sleep(.001)
    expected=host[:1200*2048].clone()
    wait(connector.submit(batch(1,[(i,hr,ho+i*4096) for i in range(1200)])))
    host[:1200*2048].fill_(float('nan'))
    connector.gpu_tensors[0].fill_(float('nan'))
    torch.cuda.synchronize()
    # Same logical request mixes GPU and CPU destinations and exceeds pool capacity.
    entries=[(i,gr,go+i*4096) if i%2==0 else (i,hr,ho+i*4096) for i in range(1200)]
    wait(connector.submit(batch(0,entries)))
    gpu=connector.gpu_tensors[0][:1200*2048].cpu()
    for i in range(1200):
        actual=gpu if i%2==0 else host
        assert torch.equal(actual[i*2048:(i+1)*2048],expected[i*2048:(i+1)*2048])
    # Two simultaneously live logical requests with disjoint destinations.
    handles=[connector.submit(batch(0,[(i,hr,ho+i*4096) for i in range(a,b)]))
             for a,b in ((0,600),(600,1200))]
    for h in handles:
        wait(h)
    assert torch.equal(host[:len(expected)],expected)
    directory=connector.directory
    connector.close()
    Path(os.environ['SGLANG_GRANULEKV_CLOSED_RECEIPT']).write_text(json.dumps(dict(
        dma_closed=True,daemon=str(directory),status='PASS',descriptors=1200,
        mixed=True,concurrent_requests=2,partial_gpu_seen=(True,False) in observations))+'\n')
    print('PASS',directory,flush=True)


if __name__=='__main__':
    main()
