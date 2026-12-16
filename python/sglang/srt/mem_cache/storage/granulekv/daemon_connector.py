"""Engine-owned control client for GranuleKV's existing independent service.

The daemon owns allocation/DMA; SGLang owns views, page leases and readiness.
No native completion polling runs in the inference process.
"""
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch

from .config import load_config, verify_bound_device
from .ownership import claim_device

MODE = 'registered_regions_v1'
ROOT = Path(os.environ.get('SGLANG_GRANULEKV_ROOT', Path(__file__).resolve().parents[7] / 'GranuleKV')).resolve()
BRIDGE = Path(os.environ.get('SGLANG_GRANULEKV_BRIDGE', Path(__file__).resolve().parents[7] / 'dependencies/sglang-granulekv-torch-bridge')).resolve()
_QUARANTINE = []


def bridge():
    paths = list(BRIDGE.glob('granulekv_torch_bridge*.so'))
    if len(paths) != 1:
        raise RuntimeError('Build the private GranuleKV tensor bridge before startup')
    spec = importlib.util.spec_from_file_location('granulekv_torch_bridge', paths[0])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DaemonConnector:
    def __init__(self, shapes, dtype, device):
        from granulekv.client import GranuleKVClient
        self.config = load_config()
        verify_bound_device(self.config)
        # load_config enforces the reviewed corpus boundary for both Dense and
        # Mix. Pass the explicitly configured subrange unchanged to the daemon.
        self.wrapper = bridge()
        self.claim = claim_device()
        from .persistent_prefix import registry
        from granulekv.multigpu.g202 import TP1_RANGE, PREFIX, tp1_writes
        from .persistent_prefix import builder
        record = registry()
        if (not record or (record["start"], record["end"]) != PREFIX
                or (self.config["ssd_offset"], self.config["ssd_bytes"]) != TP1_RANGE):
            raise RuntimeError("g202 requires the reviewed TP1 lease and 256K registry")
        if builder(record):
            purpose = "prefix256"
        elif record["state"] == "READY":
            purpose = "scratch"
            if os.environ.get("GKV_TP1_BANK_BUILD"):
                from .loogle_tp1 import begin_build
                begin_build()
                purpose = "loogle"
        else:
            raise RuntimeError("incomplete 256K corpus")
        self.write_range = tp1_writes(purpose)
        self.closed = False
        self.pinned = None
        self.regions = {}
        self.gpu_tensors = []
        self.host_tensor = None
        self.device, self.dtype = torch.device(device), dtype
        receipt = os.environ.get('SGLANG_GRANULEKV_CLOSED_RECEIPT')
        parent = Path(receipt).parent if receipt else Path(tempfile.gettempdir())
        self.directory = Path(tempfile.mkdtemp(prefix='granulekv-daemon-', dir='/dev/shm'))
        self.evidence = Path(tempfile.mkdtemp(prefix='granulekv-daemon-', dir=parent))
        (self.evidence/'control-path.txt').write_text(str(self.directory)+'\n')
        self.log = (self.evidence/'daemon.log').open('x')
        env = dict(os.environ, VLLM_GRANULEKV_SERVICE_LIFETIME='resident')
        env.pop('GRANULEKV_SHARED_ORACLE', None)
        env['PYTHONPATH'] = str(ROOT/'gids_module') + ':' + env.get('PYTHONPATH', '')
        self.process = subprocess.Popen([sys.executable, '-m', 'granulekv.daemon',
            '--control-dir', str(self.directory), '--cuda-ipc-library',
            str(ROOT/'gids_module/build/libgranulekv_cuda_ipc.so'), '--max-in-flight', '4', '--g202-tp1', purpose],
            env=env, stdout=self.log, stderr=subprocess.STDOUT)
        self.client = GranuleKVClient(control_dir=self.directory,
            cuda_library=ROOT/'gids_module/build/libgranulekv_cuda_ipc.so',
            device_index=self.device.index or 0, timeout_seconds=120)
        self.range = dict(offset=self.config['ssd_offset'], length=self.config['ssd_bytes'])
        self.capacity = len(shapes)+1
        try:
            sizes = [math.prod(s)*dtype.itemsize for s in shapes]
            result = self.client.allocate(self._payload('gpu', sizes))
            from .readv import select_mode
            self.read_capabilities = tuple(result.manifest.get("capabilities", ()))
            self.read_limit = select_mode(os.environ.get("GRANULEKV_TP1_IO_MODE"),
                                          self.read_capabilities)
            wrapper = self.wrapper
            for region, record, shape, size in zip(result.gpu_regions,
                    result.manifest['gpu_regions'], shapes, sizes, strict=True):
                strides, stride = [], 1
                for n in reversed(shape):
                    strides.insert(0, stride)
                    stride *= n
                tensor = wrapper.tensor_from_cuda_ptr(region.region_ptr, list(shape), strides,
                    str(dtype).split('.')[-1], self.device.index or 0)
                if tensor.data_ptr() != region.region_ptr or tensor.nbytes != size:
                    raise RuntimeError('imported GPU view mismatch')
                self.regions[(tensor.data_ptr(), size)] = (record['region_id'], record['region_offset'])
                tensor.zero_()
                self.gpu_tensors.append(tensor)
            torch.cuda.current_stream(self.device).synchronize()
        except BaseException:
            _QUARANTINE.append(self)
            raise

    def _payload(self, stage, sizes):
        return dict(allocation_mode=MODE, stage=stage, region_bytes=sizes,
                    region_capacity=self.capacity, ssd_range=self.range, device_index=0)

    def allocate_host(self, shape):
        if self.host_tensor is not None:
            raise RuntimeError('host pool already imported')
        size = math.prod(shape)*self.dtype.itemsize
        available = os.statvfs(self.directory)
        if size + 65536 > available.f_bavail * available.f_frsize:
            raise RuntimeError('insufficient private tmpfs capacity for shared host KV')
        result = self.client.allocate(self._payload('host', [size]), additional=True)
        region, = result.host_regions
        record, = result.manifest['host_regions']
        tensor = torch.frombuffer(region.host_buffer, dtype=self.dtype,
            count=math.prod(shape), offset=record['region_offset']).view(shape)
        if tensor.data_ptr() != region.region_ptr:
            raise RuntimeError('host view pointer mismatch')
        status = torch.cuda.cudart().cudaHostRegister(region.imported_ptr or tensor.data_ptr(),
                                                    record['allocation_bytes'], 0)
        if isinstance(status, tuple):
            status = status[0]
        if int(status) != 0:
            raise RuntimeError(f'CUDA registration of shared host KV failed: {int(status)}')
        self.pinned = tensor.data_ptr()
        self.regions[(tensor.data_ptr(), tensor.untyped_storage().nbytes())] = (
            record['region_id'], record['region_offset'])
        # Registration belongs to this connector, not HostKVCache.destroy().
        tensor._sglang_cuda_host_registered_ranges = []
        self.host_tensor = tensor
        return tensor

    def start(self):
        if self.host_tensor is None:
            raise RuntimeError('host pool must be imported before IO starts')
        self.client.start()

    def region(self, pointer, size):
        return self.regions[(pointer, size)]

    def submit(self, descriptors):
        if self.process.poll() is not None:
            raise RuntimeError('GranuleKV daemon exited; inspect '+str(self.directory))
        from .readv import PlannedRead
        if isinstance(descriptors, PlannedRead):
            if self.read_limit == 16:
                raise RuntimeError("readv disabled")
            return self.client.submit(dict(allocation_mode=MODE, readv=descriptors.vector.encode()),
                                      operation=0)
        operations = set(descriptors['operations'])
        if len(operations) != 1:
            raise ValueError('one operation per logical transfer required')
        if any(descriptors['operations']):
            start, size = self.write_range
            if not all(start <= addr < addr + n <= start + size for addr, n in zip(
                    descriptors["ssd_byte_offsets"], descriptors["lengths"], strict=True)):
                raise ValueError("write outside active SSD scratch or build range")
            from .persistent_prefix import protect_writes, registry
            protect_writes(descriptors,registry())
        return self.client.submit(dict(allocation_mode=MODE, descriptors=descriptors),
                                  operation=operations.pop())

    def status(self, handle):
        status = self.client.status(handle)
        if status.state.value == 'error' or self.process.poll() is not None:
            raise RuntimeError('GranuleKV request/daemon failed; retain IO destinations')
        if time.monotonic()-handle.submitted_at > 120 and not status.ready:
            raise TimeoutError('GranuleKV request timed out; retain DMA owners')
        return status

    def close(self):
        if self.closed:
            return
        if self.client._pending:
            raise RuntimeError('cannot release imported KV with outstanding IO')
        torch.cuda.synchronize(self.device)
        if self.pinned is not None:
            status = torch.cuda.cudart().cudaHostUnregister(self.pinned)
            if isinstance(status, tuple):
                status = status[0]
            if int(status) != 0:
                raise RuntimeError('cannot unregister client host mapping')
            self.pinned = None
        # Engine has stopped using every tensor view. GPU imports close before
        # owner release; host mmap may stay mapped until engine views disappear.
        for pointer in reversed(self.client.imported_ptrs):
            self.client.cuda.close_handle(pointer)
        self.client.imported_ptrs.clear()
        from granulekv import protocol
        self.client.slot.update(state=protocol.STATE_SHUTDOWN)
        protocol.atomic_write_json(self.directory/'client-closed.json',
            dict(protocol_version=protocol.GranuleKV_PROTOCOL_VERSION, pid=os.getpid(),
                 gpu_imports_closed=True, host_unpinned=True))
        self.process.wait(timeout=90)
        receipt = self.directory/'dma-closed.json'
        if self.process.returncode != 0 or not receipt.exists():
            raise RuntimeError('daemon did not close DMA cleanly; retain owner records')
        (self.evidence/'dma-closed.json').write_bytes(receipt.read_bytes())
        self.log.close()
        self.closed = True
        self.claim.close()


def create_connector(shapes, dtype, device):
    deployment = os.environ.get('SGLANG_GRANULEKV_TP_DEPLOYMENT')
    if not deployment:
        return DaemonConnector(shapes,dtype,device)
    from sglang.srt.distributed import get_tp_group
    from .multigpu.connector import MultiGPUConnector
    group=get_tp_group()
    if group.world_size != 2:
        raise ValueError('multi-GPU deployment requires native TP2')
    return MultiGPUConnector(shapes,dtype,device,deployment=deployment,rank=group.rank_in_group)
