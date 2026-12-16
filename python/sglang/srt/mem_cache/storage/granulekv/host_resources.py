"""Engine slot ownership over a borrowed or daemon-backed native HostKVCache.

This is a resource adapter, not a cache policy/controller. The standalone
adapter imports the daemon's allocation through the existing MHA host pool;
it never allocates a second full CPU KV tensor.
"""


class HostResources:
    def __init__(self, slots, *, pool=None, evict=None, owned=False):
        self.slots, self._pool, self.evict = slots, pool, evict
        self.owned, self.closed = owned, False

    @property
    def pool(self):
        return self._pool if self._pool is not None else self.slots.anchor_entry.host_pool

    def alloc(self, count):
        if self.closed:
            raise RuntimeError('host resources are closed')
        return self.slots.alloc(count)

    def allocate(self, count):
        indices = self.alloc(count)
        if indices is None and self.evict is not None:
            self.evict(max(0, count - self.available_size()))
            indices = self.alloc(count)
        return indices

    def free(self, indices):
        if self.closed:
            raise RuntimeError('host resources are closed')
        return self.slots.free(indices)

    def available_size(self):
        return self.slots.available_size()

    def backup(self, device_pool, host_indices, device_indices):
        return self.pool.backup_from_device_all_layer(
            device_pool, host_indices, device_indices, 'kernel')

    def load_layer(self, device_pool, host_indices, device_indices, layer):
        return self.pool.load_to_device_per_layer(
            device_pool, host_indices, device_indices, layer, 'kernel')

    def close(self, runtime):
        if self.closed:
            return
        # Any exception retains the mapping and its owner. In particular an
        # unknown completion must not lead to destroy/unregister/reallocation.
        if not runtime.closed:
            runtime.drain()
            runtime.close()
        if not runtime.dma_closed:
            raise RuntimeError('host destruction requires the DMA close receipt')
        if self.owned:
            if self.available_size() != self.pool.logical_size:
                raise RuntimeError('standalone host slots are still leased')
            self.pool.destroy()
        self.closed = True


def host_resources(cache):
    resources = getattr(cache, 'granulekv_host_resources', None)
    if resources is None:
        group = getattr(cache, 'host_pool_group', None)
        if group is None:
            raise ValueError('GranuleKV requires explicit host resources')
        resources = HostResources(group, evict=getattr(cache, 'evict_host', None))
        cache.granulekv_host_resources = resources
    return resources


def standalone_host_resources(device_pool, args):
    from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost

    if getattr(device_pool, 'granulekv_daemon', None) is None:
        raise ValueError('standalone CPU KV must be allocated by GranuleKV owner')
    if args.hicache_size <= 0:
        raise ValueError('standalone host pool requires an explicit decimal-GB budget')
    pool = MHATokenToKVPoolHost(device_pool, 1, args.hicache_size, 16,
                              'layer_first', pool_label='granulekv')
    return HostResources(pool, pool=pool, owned=True)
