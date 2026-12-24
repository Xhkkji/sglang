"""Optional per-layer host residency. The engine owns the only native host pool."""

from collections import Counter, OrderedDict
from itertools import islice

from .sparse_residency import Transfer


class HistoryPool:
    """Allocate native slabs lazily. Each (layer, slot) is independently reusable."""

    def __init__(self, host, ledgers, tail_pages, page_bytes):
        self.host = host
        self.limit = host.available_size() // 16 - tail_pages
        if self.limit < 1 or tail_pages <= 0:
            raise ValueError("insufficient host budget for tail and history")
        self.tail_pages = tail_pages
        self.page_bytes = page_bytes
        self.slabs = []
        self.count = 0
        self.stats = Counter()
        self.layers = [LayerHistory(self, l) for l in ledgers]
        self.pending = None
        self.policy = "direct"
        self.max_reads = None
        self.revisit = None

    def configure(self, policy, max_reads=None):
        if policy not in ("direct", "lru", "joint", "retain", "demand"):
            raise ValueError("unknown bounded cache policy")
        self.policy = policy
        self.max_reads = max_reads

    def grow(self):
        n = min(self.limit - self.count, 64)
        if n <= 0:
            return False
        indices = self.host.alloc(16 * n)
        if indices is None:
            raise RuntimeError("history slabs lost their reserved capacity")
        self.slabs.append(indices)
        slots = (indices[::16] // 16).tolist()
        for layer in self.layers:
            layer.free.extend(slots)
        self.count += n
        self.stats["slab_pages"] = self.count
        return True

    def progress(self, wait=False):
        if self.pending is None:
            return True
        event, layer, tickets = self.pending
        if event is None:
            raise RuntimeError("unconfirmed history backup")
        if not wait and not event.query():
            return False
        if wait:
            event.synchronize()
        for ticket in tickets:
            layer.ledger.complete(ticket, success=True)
        self.stats["retained"] += len(tickets)
        self.pending = None
        return True

    def counters(self):
        if self.pending or self.stats["private"]:
            raise RuntimeError("unresolved bounded leases at idle")
        return dict(
            self.stats,
            host_ready=self.stats["host_used"],
            layer_bytes=self.page_bytes,
            historical_limit=self.limit * len(self.layers),
            host_free=self.limit * len(self.layers) - self.stats["host_used"],
            reserved_tail_pages=self.tail_pages,
            unused_live=sum(len(x.unused) for x in self.layers),
        )

    def snapshot(self):
        if self.pending:
            raise RuntimeError("unresolved history D2H at idle")
        used = ready = unique = 0
        for layer in self.layers:
            ledger = layer.ledger
            if ledger.tickets or ledger.reservations or ledger.fatal:
                raise RuntimeError("residency not quiescent")
            if layer.gpu_lru is not None:
                slots = {
                    key: page
                    for key, page in ledger.pages.items()
                    if page.gpu_slot is not None
                }
                if (
                    slots != dict(layer.gpu_lru)
                    or len(slots) + len(ledger.free) != ledger.capacity
                ):
                    raise RuntimeError("GPU index lost a physical slot")
            occupied = set()
            for key, p in ledger.pages.items():
                if key.private_owner is not None:
                    raise RuntimeError("private tail leaked")
                if p.host_slot is not None:
                    if (
                        p.host_slot in occupied
                        or ledger.host_slots[p.host_slot] != key
                        or key not in layer.lru
                        or not p.host_ready
                    ):
                        raise RuntimeError("invalid host publication")
                    occupied.add(p.host_slot)
                elif p.host_ready:
                    raise RuntimeError("missing host slot")
                ready += int(p.host_ready)
                unique += int(p.host_ready or p.gpu_ready)
            if (
                len(occupied) != len(ledger.host_slots)
                or len(occupied) != len(layer.lru)
                or len(occupied) + len(layer.free) != self.count
                or len(occupied.union(layer.free)) != self.count
            ):
                raise RuntimeError("host slot conservation")
            used += len(occupied)
        if used != self.stats["host_used"] or self.stats[
            "host_peak"
        ] > self.limit * len(self.layers):
            raise RuntimeError("invalid host peak")
        report = self.counters()
        report.update(
            unique=unique,
            host_ready=ready,
            gpu_ready=sum(x.ledger.capacity - len(x.ledger.free) for x in self.layers),
        )
        return report

    def release(self):
        if self.pending:
            raise RuntimeError("unconfirmed history D2H")
        for indices in self.slabs:
            self.host.free(indices)
        self.slabs.clear()


def safe(page):
    return (
        page.ssd_ready
        and not page.dirty
        and not page.pending
        and not page.readers
        and not page.reservations
    )


class LayerHistory:
    def __init__(self, pool, ledger):
        self.pool, self.ledger = pool, ledger
        self.stats = pool.stats
        self.free = []
        self.lru = OrderedDict()
        self.uses = {}
        self.lost_gpu = set()
        self.lost_cpu = set()
        self.unused = set()
        self.recent = OrderedDict()
        self.hot = OrderedDict()
        # Start maintaining the GPU index only on first capacity pressure.
        self.gpu_lru = None
        ledger.history = self

    def gpu_victims(self, protected, count):
        if self.gpu_lru is None:
            live = (
                (k, p) for k, p in self.ledger.pages.items() if p.gpu_slot is not None
            )
            self.gpu_lru = OrderedDict(sorted(live, key=lambda pair: pair[1].last_used))
        window = max(count, 32) if self.pool.policy in ("joint", "retain") else count
        candidates = []
        for key, p in self.gpu_lru.items():
            if (
                key in protected
                or p.pending
                or p.readers
                or p.reservations
                or p.dirty
                or not (p.host_ready or p.ssd_ready)
            ):
                continue
            candidates.append((key, p))
            if len(candidates) >= window:
                break
        self.reorder(candidates)
        return candidates

    def clip(self, strategy, layer, complement):
        """Apply capacity in descending priority before sorting by SSD address."""
        if len(complement) <= self.pool.limit:
            return complement
        strategy = getattr(strategy, "plan", strategy)
        chosen = set(complement)
        priority = (int(x) for x in strategy.rankings[layer] if x in chosen)
        picked = sorted(islice(priority, self.pool.limit))
        self.stats["clipped"] += len(chosen) - len(picked)
        return picked

    def victim(self):
        advisor = self.pool.revisit
        if advisor is not None:
            # Preserve safety and recency constraints. No eligible page in
            # the window falls through to the original full LRU scan.
            eligible = (
                k
                for k in islice(self.lru, 32)
                if self.ledger.pages[k].host_ready and safe(self.ledger.pages[k])
            )
            pick = min(
                eligible,
                key=lambda k: advisor.value(k, self.uses.get(k, 0)),
                default=None,
            )
            if pick is not None:
                self.stats["revisit_victims"] += 1
                return pick
        first = None
        prefer = self.pool.policy in ("joint", "retain")
        for pos, key in enumerate(self.lru):
            if first is not None and pos >= 32:
                return first
            page = self.ledger.pages[key]
            if not page.host_ready or not safe(page):
                continue
            if not prefer or page.gpu_ready:
                return key
            if first is None:
                first = key
        return first

    def bind(self, key, *, backup=False):
        l = self.ledger
        page = l.pages[key]
        if (
            not safe(page)
            or page.host_slot is not None
            or key.private_owner is not None
        ):
            raise RuntimeError("invalid history binding")
        if (
            not backup
            and self.pool.max_reads is not None
            and self.stats["cpu_prefetched"] >= self.pool.max_reads
        ):
            self.stats["traffic_skips"] += 1
            return False
        if not self.free and not self.pool.grow():
            # A probe is valid only inside this synchronous scheduler submission.
            take = getattr(self.pool.revisit, "take", None)
            old = take(self) if take else None
            if old is None:
                old = self.victim()
            if old is None:
                self.stats["no_victim"] += 1
                return False
            prev = l.pages[old]
            slot = prev.host_slot
            if l.host_slots.pop(slot) != old:
                raise RuntimeError("host slot alias")
            self.lru.pop(old)
            if old in self.unused:
                self.unused.remove(old)
                self.stats["unused_evicted"] += 1
            self.lost_cpu.add(old)
            self.stats["cpu_evictions"] += 1
            self.stats["cpu_duplicate_evictions"] += int(prev.gpu_ready)
            prev.host_slot, prev.host_ready = None, False
            l.epoch += 1
            prev.epoch = l.epoch
        else:
            slot = self.free.pop()
            self.stats["host_used"] += 1
            self.stats["host_peak"] = max(
                self.stats["host_peak"], self.stats["host_used"]
            )
        if slot in l.host_slots:
            raise RuntimeError("reuse of live CPU slot")
        l.epoch += 1
        page.host_slot, page.epoch = slot, l.epoch
        l.host_slots[slot] = key
        self.lru[key] = None
        self.hot.pop(key, None)
        if not backup:
            self.unused.add(key)
            self.stats["cpu_prefetched"] += 1
        return True

    def gpu_evicted(self, key):
        if self.gpu_lru is not None:
            del self.gpu_lru[key]
        if key.private_owner is None:
            self.hot.pop(key, None)
            self.recent.pop(key, None)
            self.lost_gpu.add(key)
            self.stats["gpu_evictions"] += 1
        else:
            self.stats["tail_evictions"] += 1

    def reorder(self, victims):
        if self.pool.policy in ("joint", "retain"):
            victims[:32] = sorted(victims[:32], key=lambda x: not x[1].host_ready)

    def demand(self, keys):
        """Called after any join, before actual GPU reservation. One SSD miss group per layer."""
        misses = set()
        for key in keys:
            if key.private_owner is not None:
                continue
            p = self.ledger.pages[key]
            count = self.uses.get(key, 0)
            self.uses[key] = count + 1
            if self.pool.policy == "retain" and count and not p.host_ready:
                self.hot[key] = None
                self.hot.move_to_end(key)
            if p.host_ready:
                self.lru.move_to_end(key)
                self.unused.discard(key)
            if p.gpu_ready:
                continue
            gpu = key in self.lost_gpu
            cpu = key in self.lost_cpu
            if gpu:
                self.lost_gpu.remove(key)
                self.stats["gpu_revisits"] += 1
            if p.host_ready:
                self.stats["host_after_gpu_eviction" if gpu else "host_first_fill"] += 1
                continue
            if cpu:
                self.lost_cpu.remove(key)
            reason = (
                "both"
                if gpu and cpu
                else "host"
                if cpu
                else "gpu"
                if gpu
                else "first"
                if not count
                else "other"
            )
            self.stats[reason + "_ssd_pages"] += 1
            self.stats["previously_selected" if count else "first_selection"] += 1
            misses.add(reason)
            if self.pool.policy == "demand":
                self.recent[key] = None
        if misses:
            reason = "mixed" if len(misses) > 1 else next(iter(misses))
            self.stats[reason + "_ssd_batches"] += 1

    def backup_candidates(self):
        """A sibling may still hold a read lease at the first finish_layer."""
        mode = self.pool.policy
        if mode not in ("demand", "retain") or not self.pool.progress():
            return ()
        if mode == "retain" and len(self.ledger.free) > 64:
            return ()
        queue = self.hot if mode == "retain" else self.recent
        result = []
        for key in list(islice(queue, 32 if mode == "retain" else 128)):
            p = self.ledger.pages[key]
            if not p.owners or p.host_ready or p.gpu_slot is None:
                queue.pop(key)
            elif p.gpu_ready and safe(p):
                result.append(key)
            else:
                self.stats["backup_deferred"] += 1
        return result

    def backup(self, executor, layer):
        """Queue at most one group after consumption. The tickets pin both endpoints."""
        ledger = self.ledger
        recent = self.backup_candidates()
        if not recent:
            return
        import torch

        stream = executor.transport.device_to_host_stream
        tickets = []
        k, v = executor.pool.get_kv_buffer(layer)
        with torch.cuda.stream(stream):
            for key in recent:
                p = ledger.pages[key]
                if not p.owners or not safe(p) or not p.gpu_ready or p.host_ready:
                    continue
                if not self.bind(key, backup=True):
                    break
                self.recent.pop(key, None)
                self.pool.pending = (None, self, tickets)
                t = ledger.begin_transfer(key, Transfer.D2H, dependency=self.pool)
                tickets.append(t)
                src = slice(t.gpu_slot * 16, t.gpu_slot * 16 + 16)
                dst = slice(t.host_slot * 16, t.host_slot * 16 + 16)
                executor.host.k_buffer[layer][dst].copy_(k[src], non_blocking=True)
                executor.host.v_buffer[layer][dst].copy_(v[src], non_blocking=True)
            if tickets:
                self.pool.pending = (executor._event(), self, tickets)
                self.stats["backup_submitted"] += len(tickets)
