"""Map ordinary NHD SGLang K/V pages to bounded SSD descriptors."""

from dataclasses import dataclass

ALIGN = 4096
DMA_ALIGN = 65536
MAX_TRANSFER = 131072


@dataclass(frozen=True)
class Region:
    pointer: int
    size: int
    region_id: int


def split_descriptor(ssd, region, offset, size):
    if min(ssd, offset) < 0 or size <= 0 or any(x % ALIGN for x in (ssd, offset, size)):
        raise ValueError("I/O addresses and lengths must be 4KiB aligned")
    if offset > region.size or size > region.size - offset:
        raise ValueError("Descriptor exceeds registered GPU storage")
    while size:
        count = min(size, MAX_TRANSFER)
        yield ssd, region.region_id, offset, count
        ssd += count
        offset += count
        size -= count


class Layout:
    def __init__(self, pool, page_size, io):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        if type(pool) is not MHATokenToKVPool or pool.kv_cache_layout != "nhd":
            raise ValueError("GranuleKV v1 requires the ordinary NHD MHA KV pool")
        if pool.is_quantized_kv_cache or pool.post_capture_active:
            raise ValueError("GranuleKV v1 requires stable, unquantized allocations")
        self.pool = pool  # retain the allocation owners until I/O closes
        self.page_size = page_size
        self.layers = pool.layer_num
        self.regions = []
        self.layer_bytes = []
        registered = {}
        for layer in range(self.layers):
            parts = []
            for tensor in (pool.k_buffer[layer], pool.v_buffer[layer]):
                if not tensor.is_contiguous():
                    raise ValueError("GranuleKV requires contiguous NHD K/V tensors")
                storage = tensor.untyped_storage()
                pointer, length = storage.data_ptr(), storage.nbytes()
                if not hasattr(io, "region") and (pointer % DMA_ALIGN or length % DMA_ALIGN):
                    raise ValueError(
                        f"KV allocation is not 64KiB aligned/sized: {pointer=:#x}, {length=}"
                    )
                identity = (pointer, length)
                if identity not in registered:
                    if hasattr(io, "region"):
                        rid, offset = io.region(pointer, length)
                        registered[identity] = Region(pointer-offset, length+offset, rid)
                    else:
                        registered[identity] = Region(pointer, length, io.register_cuda_region(pointer, length))
                region = registered[identity]
                stride = tensor.stride(0) * tensor.element_size()
                size = page_size * stride
                if size % ALIGN:
                    raise ValueError("KV page component is not 4KiB aligned")
                parts.append(
                    (region, tensor.data_ptr() - region.pointer, stride, size, tensor.shape[0])
                )
            self.regions.append(parts)
            self.layer_bytes.append(sum(p[3] for p in parts))
        self.page_bytes = sum(self.layer_bytes)

    def descriptors(self, indices, slots, layer, base, operation):
        indices = indices.detach().cpu().tolist()
        if len(indices) != len(slots) * self.page_size:
            raise ValueError("GPU index count does not match SSD page count")
        result = {
            k: []
            for k in (
                "operations",
                "ssd_byte_offsets",
                "region_ids",
                "region_offsets",
                "lengths",
            )
        }
        layer_offset = sum(self.layer_bytes[:layer])
        for page, slot in enumerate(slots):
            rows = indices[page * self.page_size : (page + 1) * self.page_size]
            start = rows[0]
            if start % self.page_size or rows != list(
                range(start, start + self.page_size)
            ):
                raise ValueError("GPU page indices must be aligned and contiguous")
            component_offset = 0
            for region, tensor_offset, stride, size, row_count in self.regions[layer]:
                if start < 0 or start + self.page_size > row_count or slot < 0:
                    raise ValueError("GPU page or SSD slot out of range")
                ssd = base + slot * self.page_bytes + layer_offset + component_offset
                for address, region_id, offset, length in split_descriptor(
                    ssd, region, tensor_offset + start * stride, size
                ):
                    for key, value in zip(
                        result, (operation, address, region_id, offset, length)
                    ):
                        result[key].append(value)
                component_offset += size
        return result


class HostLayout(Layout):
    """Views of the existing HiCache layer-first allocation, not a second pool."""

    def __init__(self, host_pool, gpu_layout, io):
        if host_pool.layout != "layer_first":
            raise ValueError("GranuleKV requires layer_first host KV")
        tensor = host_pool.kv_buffer
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            raise ValueError("Host KV must have contiguous CPU backing")
        storage = tensor.untyped_storage()
        pointer, size = storage.data_ptr(), storage.nbytes()
        if pointer % ALIGN or size % ALIGN:
            raise ValueError("Host backing must be 4KiB aligned and sized")
        if hasattr(io, "region"):
            rid, offset = io.region(pointer, size)
            region = Region(pointer-offset, size+offset, rid)
        else:
            region = Region(pointer, size, io.register_host_region(pointer, size))
        self.pool = host_pool
        self.page_size = gpu_layout.page_size
        self.layers = gpu_layout.layers
        self.regions, self.layer_bytes = [], []
        for layer in range(self.layers):
            parts = []
            for part in (tensor[0, layer], tensor[1, layer]):
                stride = part.stride(0) * part.element_size()
                length = self.page_size * stride
                parts.append(
                    (region, part.data_ptr() - region.pointer, stride, length, part.shape[0])
                )
            self.regions.append(parts)
            self.layer_bytes.append(sum(p[3] for p in parts))
        if self.layer_bytes != gpu_layout.layer_bytes:
            raise ValueError("Host/GPU page geometry differs")
        self.page_bytes = sum(self.layer_bytes)


def mixed_descriptors(gpu, host, gpu_indices, host_indices, slots, base, direct_layers):
    if not 0 <= direct_layers <= gpu.layers:
        raise ValueError("Invalid layer split")
    groups = [[], []]
    for layer in range(gpu.layers):
        target = 0 if layer < direct_layers else 1
        layout, indices = (gpu, gpu_indices) if target == 0 else (host, host_indices)
        descriptors = layout.descriptors(indices, slots, layer, base, 0)
        groups[target].extend(zip(*(descriptors[k] for k in descriptors)))
    # Interleave targets so even a capacity-limited first wave is actually mixed.
    result = {
        k: []
        for k in (
            "operations",
            "ssd_byte_offsets",
            "region_ids",
            "region_offsets",
            "lengths",
        )
    }
    for index in range(max(map(len, groups), default=0)):
        for group in groups:
            if index < len(group):
                for key, value in zip(result, group[index]):
                    result[key].append(value)
    return result
