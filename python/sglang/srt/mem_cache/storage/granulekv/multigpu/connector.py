"""Attach one rank to its shared owner; never claim/reset the SSD per rank."""
import json
import math
import os
from pathlib import Path
import time
import torch
from ..daemon_connector import DaemonConnector, ROOT, MODE, bridge, _QUARANTINE
from ..config import load_config, verify_bound_device
from .deployment import read_deployment, identity
from .readv import PlannedRead, select_mode


class RankOwner:
    def __init__(self, directory, deployment_id):
        self.directory = directory
        self.record = json.loads((directory.parent/'owner.json').read_text())
        if self.record['deployment_id'] != deployment_id:
            raise RuntimeError('stale shared owner')

    def poll(self):
        if (self.directory/'failure.txt').exists():
            return 1
        try:
            actual = Path(f"/proc/{self.record['pid']}/stat").read_text().split()[21]
        except FileNotFoundError:
            return 1
        return None if actual == self.record['start_ticks'] else 1


class MultiGPUConnector(DaemonConnector):
    def __init__(self, shapes, dtype, device, *, deployment, rank):
        from granulekv.client import GranuleKVClient
        data, leases = read_deployment(deployment)
        lease = leases[rank]
        from granulekv.multigpu.g202 import write_range
        self.corpus_build = data.get("loogle") == "build"
        self.write_range = write_range(lease, building=self.corpus_build)
        self.identity = identity(data, lease)
        self.device, self.dtype = torch.device(device), dtype
        # Native SGLang pools may pass the unindexed string "cuda" after
        # setting the current TP device. It does not mean local device zero.
        if self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        if self.device.index != lease.device_index:
            raise ValueError('rank/device mismatch')
        self.config = dict(load_config(), ssd_offset=lease.offset, ssd_bytes=lease.length)
        verify_bound_device(self.config)
        self.wrapper = bridge()
        self.closed, self.pinned = False, None
        self.regions, self.gpu_tensors, self.host_tensor = {}, [], None
        self.directory = Path(deployment).parent/'control'/f'rank-{rank}'
        self.evidence = Path(deployment).parent/f'rank-{rank}'
        self.evidence.mkdir(exist_ok=False)
        self.process = RankOwner(self.directory, data['deployment_id'])
        self.client = GranuleKVClient(control_dir=self.directory,
            cuda_library=ROOT/'gids_module/build/libgranulekv_cuda_ipc.so',
            device_index=lease.device_index, timeout_seconds=120)
        self.range = dict(offset=lease.offset, length=lease.length)
        self.capacity = len(shapes)+1
        try:
            sizes = [math.prod(shape)*dtype.itemsize for shape in shapes]
            result = self.client.allocate(self._payload('gpu', sizes))
            self.read_capabilities = tuple(result.manifest.get("capabilities", ()))
            self.read_limit = select_mode(os.environ.get("GRANULEKV_TP_IO_MODE"),
                                          self.read_capabilities)
            for region, record, shape, size in zip(result.gpu_regions,
                    result.manifest['gpu_regions'], shapes, sizes, strict=True):
                strides, stride = [], 1
                for n in reversed(shape):
                    strides.insert(0, stride); stride *= n
                tensor = self.wrapper.tensor_from_cuda_ptr(region.region_ptr, list(shape), strides,
                    str(dtype).split('.')[-1], lease.device_index)
                if tensor.data_ptr() != region.region_ptr or tensor.nbytes != size:
                    raise RuntimeError('imported rank GPU view mismatch')
                self.regions[(tensor.data_ptr(), size)] = (record['region_id'], record['region_offset'])
                tensor.zero_()
                self.gpu_tensors.append(tensor)
            torch.cuda.current_stream(self.device).synchronize()
        except BaseException:
            _QUARANTINE.append(self)
            raise

    def _payload(self, stage, sizes):
        return dict(allocation_mode=MODE, stage=stage, region_bytes=sizes,
                    region_capacity=self.capacity, ssd_range=self.range,
                    device_index=self.device.index or 0, rank_identity=self.identity)

    def submit(self, descriptors):
        if not isinstance(descriptors, PlannedRead):
            if any(descriptors["operations"]):
                start, count = self.write_range
                for addr, length in zip(descriptors["ssd_byte_offsets"], descriptors["lengths"], strict=True):
                    if not start <= addr < addr + length <= start + count:
                        raise ValueError("write outside active rank partition")
            return super().submit(descriptors)
        if self.process.poll() is not None or self.read_limit == 16:
            raise RuntimeError("TP2 readv owner unavailable or disabled")
        return self.client.submit(dict(allocation_mode=MODE,
                                       readv=descriptors.vector.encode()), operation=0)

    def close(self):
        if self.closed:
            return
        if self.client._pending:
            raise RuntimeError('rank has outstanding IO; retain imported KV')
        torch.cuda.synchronize(self.device)
        if self.pinned is not None:
            status = torch.cuda.cudart().cudaHostUnregister(self.pinned)
            if isinstance(status, tuple): status = status[0]
            if int(status) != 0:
                raise RuntimeError('rank host unpin failed')
            self.pinned = None
        for pointer in reversed(self.client.imported_ptrs):
            self.client.cuda.close_handle(pointer)
        self.client.imported_ptrs.clear()
        from granulekv import protocol
        protocol.atomic_write_json(self.directory/'client-closed.json',
            dict(**self.identity, pid=os.getpid(), gpu_imports_closed=True, host_unpinned=True))
        self.client.slot.update(state=protocol.STATE_SHUTDOWN)
        deadline = time.monotonic()+90
        receipt = self.directory/'rank-closed.json'
        while not receipt.exists():
            if self.process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('rank DMA close unconfirmed; retain owners')
            time.sleep(.01)
        record = json.loads(receipt.read_text())
        if (record.get('deployment_id') != self.identity['deployment_id']
                or record.get('rank') != self.identity['rank'] or not record.get('dma_closed')
                or record.get('failed')):
            raise RuntimeError('rank close receipt invalid')
        (self.evidence/'dma-closed.json').write_bytes(receipt.read_bytes())
        self.closed = True
