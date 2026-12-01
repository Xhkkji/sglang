"""Test-only in-memory SSD replacement. Never imports the hardware extension."""

import sys
import types

import torch


def install_mock():
    import sglang.srt.mem_cache.storage.granulekv.runtime as module

    if getattr(module, "_mock_installed", False):
        return
    module._mock_installed = True
    import io

    module.claim_device = io.StringIO
    module.load_config = lambda: dict(ssd_offset=0, ssd_bytes=8 * 1024**3)
    module.verify_bound_device = lambda cfg: None
    original_layout = module.Layout

    class TestLayout(original_layout):
        def __init__(self, pool, page_size, io):
            io.storages = {
                t.untyped_storage().data_ptr(): t.untyped_storage()
                for t in pool.k_buffer + pool.v_buffer
            }
            super().__init__(pool, page_size, io)

    module.Layout = TestLayout
    original_host = module.HostLayout

    class TestHostLayout(original_host):
        def __init__(self, pool, gpu, io):
            storage = pool.kv_buffer.untyped_storage()
            io.storages[storage.data_ptr()] = storage
            super().__init__(pool, gpu, io)

    module.HostLayout = TestHostLayout

    class MockIO:
        def __init__(self, **kwargs):
            self.request_capacity = kwargs["request_capacity"]
            self.regions, self.disk = [], {}
            self.serial = 0
            self.ready = []

        def set_allowed_range(self, offset, length):
            self.begin, self.end = offset, offset + length

        def register_cuda_region(self, ptr, size):
            storage = self.storages[ptr]
            assert size == storage.nbytes()
            self.regions.append(
                torch.empty(0, dtype=torch.uint8, device=storage.device).set_(
                    storage, 0, (size,), (1,)
                )
            )
            return len(self.regions) - 1

        register_host_region = register_cuda_region

        def submit(
            self,
            *,
            operations,
            ssd_byte_offsets,
            region_ids,
            region_offsets,
            lengths,
            stream
        ):
            with torch.cuda.stream(stream):
                for op, ssd, region, offset, size in zip(
                    operations, ssd_byte_offsets, region_ids, region_offsets, lengths
                ):
                    assert self.begin <= ssd < ssd + size <= self.end
                    view = self.regions[region][offset : offset + size]
                    assert view.numel() == size
                    if op == 1:
                        assert view.device.type == "cpu", "Write must originate in CPU"
                        self.disk[ssd, size] = view.cpu().clone()
                    else:
                        view.copy_(self.disk[ssd, size])
            stream.synchronize()
            if operations[0] == 0:
                from diagnostic_hooks import emit

                emit("ssd_mock_completed", bytes=sum(lengths))
            self.serial += 1
            self.ready.append(self.serial)
            return self.serial

        def progress(self):
            return tuple(self.ready)

        def finish(self, handle):
            self.ready.remove(handle)

        def close(self):
            assert not self.ready
            self.regions.clear()
            self.storages.clear()
            self.disk.clear()

    fake = types.ModuleType("granulekv.io")
    fake.GranuleKVIO = MockIO
    package = types.ModuleType("granulekv")
    package.io = fake
    sys.modules["granulekv"] = package
    sys.modules["granulekv.io"] = fake
