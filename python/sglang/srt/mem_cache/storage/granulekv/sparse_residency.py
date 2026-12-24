"""Engine-owned per-layer sparse residency and completion state machine.

No CUDA/GranuleKV calls live here. The adapter supplies leased host slots and
reserved GPU slots, submits transfers, then acknowledges *terminal* events.
An exception/timeout is not proof of terminal DMA and must not call complete().
The scheduler thread serializes calls; this object is not shared with I/O workers.
"""

from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
import hashlib


@dataclass(frozen=True)
class Owner:
    request: str
    generation: int

    def __post_init__(self):
        if not self.request or self.generation < 0:
            raise ValueError("invalid request owner")


@dataclass(frozen=True)
class PageKey:
    namespace: str
    identity: str
    private_owner: Owner | None = None
    _hash: int = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not self.namespace or not self.identity:
            raise ValueError("page needs a model/policy namespace and exact identity")
        object.__setattr__(self, '_hash', hash((self.namespace, self.identity, self.private_owner)))

    def __hash__(self):
        return self._hash

    def __reduce__(self):
        # Python string hashes are process-local. Reconstruct the cache instead
        # of pickling a hash from another interpreter's randomized seed.
        return type(self), (self.namespace, self.identity, self.private_owner)

    @cached_property
    def storage_key(self) -> str:
        """Stable directory key; private ownership is deliberately not identity."""
        digest = hashlib.sha256(
            self.namespace.encode() + b"\0" + self.identity.encode()
        ).hexdigest()
        return f"granulekv-sparse-v1:{digest}"


class Transfer(str, Enum):
    SSD_GPU = "ssd_gpu"
    SSD_CPU = "ssd_cpu"
    H2D = "h2d"
    D2H = "d2h"
    CPU_SSD = "cpu_ssd"


@dataclass(frozen=True)
class Ticket:
    number: int
    key: PageKey
    epoch: int
    operation: Transfer | str
    gpu_slot: int | None
    host_slot: int | None
    ledger_identity: object
    valid_tokens: int | None = None
    # Scheduler-local identity of the owning speculative window, if any.
    dependency: object | None = None


@dataclass
class Page:
    host_slot: int | None
    epoch: int
    owners: set[Owner] = field(default_factory=set)
    gpu_slot: int | None = None
    gpu_ready: bool = False
    host_ready: bool = False
    ssd_ready: bool = False
    dirty: bool = False
    valid_tokens: int = 0
    pending: Ticket | None = None
    readers: set[int] = field(default_factory=set)
    last_used: int = 0
    reservations: set[int] = field(default_factory=set)


class CapacityError(RuntimeError):
    pass


class LayerResidency:
    def __init__(self, gpu_slots, page_size=16):
        slots = tuple(gpu_slots)
        if (
            not slots
            or len(set(slots)) != len(slots)
            or any(s < 0 for s in slots)
            or page_size <= 0
        ):
            raise ValueError("expected unique reserved GPU pages and positive page size")
        self.history = None
        self.page_size = page_size
        self.pages: dict[PageKey, Page] = {}
        # Reverse uniqueness index only; pages remains the ownership authority.
        self.host_slots: dict[int, PageKey] = {}
        self.free = list(reversed(slots))
        self.capacity = len(slots)
        self.clock = 0
        self.epoch = 0
        self.tickets: dict[int, Ticket] = {}
        self.fatal = False
        self.closed = False
        self.retired: set[Owner] = set()
        self.identity = object()
        self.reservations: dict[int, tuple[PageKey, ...]] = {}

    def _check(self):
        if self.fatal or self.closed:
            raise RuntimeError("sparse residency is failed or closed")

    def _touch(self, page):
        self.clock += 1
        page.last_used = self.clock

    def acquire(
        self, key: PageKey, owner: Owner, host_slot: int | None, *,
        host_ready=False, ssd_ready=False, valid_tokens=16
    ):
        self._check()
        if owner in self.retired or key.private_owner not in (None, owner):
            raise RuntimeError("stale owner or another request's private page")
        if host_slot is None and (not self.history or host_ready or key.private_owner is not None
                                  or not (ssd_ready or key in self.pages)):
            raise ValueError("only SSD-backed history may lack a host slot")
        if not 0 <= valid_tokens <= self.page_size or (host_slot is not None and host_slot < 0):
            raise ValueError("invalid host slot or page length")
        if key.private_owner is None and valid_tokens != self.page_size:
            raise ValueError("only complete immutable pages may be shared")
        if ssd_ready and valid_tokens != self.page_size:
            raise ValueError("SSD directory must not publish partial pages")
        page = self.pages.get(key)
        if page is None:
            if host_slot in self.host_slots:
                raise RuntimeError("host slot still leased by a different page")
            self.epoch += 1
            page = Page(
                host_slot, self.epoch, host_ready=host_ready,
                ssd_ready=ssd_ready, valid_tokens=valid_tokens
            )
            self.pages[key] = page
            if host_slot is not None:
                self.host_slots[host_slot] = key
        elif page.host_slot != host_slot or page.valid_tokens != valid_tokens:
            raise RuntimeError("shared page identity/host lease changed")
        # Re-acquisition cannot publish readiness while a transfer is pending.
        page.owners.add(owner)
        if not self.history or page.gpu_slot is None:
            self._touch(page)

    def _allocate_gpu(self, page, *, victims=None):
        if page.gpu_slot is not None:
            return
        victim = None
        if not self.free:
            if victims is None and self.history:
                victims=iter(self.history.gpu_victims((),1))
            if victims is None:
                candidates = [
                    p for p in self.pages.values()
                    if p.gpu_slot is not None and p.pending is None and not p.readers
                    and not p.reservations
                    and not p.dirty and (p.host_ready or p.ssd_ready)
                ]
                victim = min(candidates, key=lambda p: p.last_used, default=None)
            else:
                victim = next(victims, None)
                if self.history and victim is not None:
                    key, victim = victim
                    self.history.gpu_evicted(key)
            if victim is None:
                raise CapacityError("no GPU slot with completed consumption and backing")
            self.free.append(victim.gpu_slot)
            victim.gpu_slot, victim.gpu_ready = None, False
        page.gpu_slot = self.free.pop()
        # Optional diagnostic observers can count actual evictions without
        # independently rescanning the directory for every allocated page.
        return victim

    def reserve_working_set(self, keys) -> int:
        """Pin the whole actual set BEFORE restoring any of its pages.

        Sequential fills without this reservation can evict an earlier selected
        page before begin_consume(), or let speculative loads use its slot.
        Capacity failure is atomic and does not evict any page.
        """
        self._check()
        keys = tuple(keys)
        key_set = set(keys)
        if not keys or len(key_set) != len(keys):
            raise ValueError("working set must contain unique pages")
        if any(not self.pages[key].owners for key in keys):
            raise RuntimeError("working set needs live page owners")
        needed = sum(self.pages[key].gpu_slot is None for key in keys)
        candidates = None
        # Keep tuple order for allocation and publication, use hashing only for
        # membership. A hit/free-slot reservation needs no global victim scan.
        if needed > len(self.free):
            if self.history:
                victims = self.history.gpu_victims(key_set, needed-len(self.free))
            else:
                victims = [page for key, page in self.pages.items()
                           if key not in key_set and page.gpu_slot is not None
                           and not page.pending and not page.readers and not page.reservations
                           and not page.dirty and (page.host_ready or page.ssd_ready)]
            if needed > len(self.free) + len(victims):
                raise CapacityError("actual working set exceeds safely available slots")
            # This iterator is consumed only inside the synchronous reservation.
            candidates = iter(victims if self.history else sorted(victims, key=lambda p: p.last_used))
        self.clock += 1
        reservation = self.clock
        for key in keys:
            self.pages[key].reservations.add(reservation)
        self.reservations[reservation] = keys
        for key in keys:
            page = self.pages[key]
            self._allocate_gpu(page, victims=candidates)
            if self.history and self.history.gpu_lru is not None:
                self.history.gpu_lru.setdefault(key,page)
        return reservation

    def release_working_set(self, reservation: int):
        keys = self.reservations[reservation]
        if any(self.pages[key].pending or self.pages[key].readers for key in keys):
            raise RuntimeError("working set still has in-flight transfer or Attention")
        for key in keys:
            self.pages[key].reservations.remove(reservation)
        del self.reservations[reservation]

    def _ticket(self, key, operation, valid_tokens=None, *, dependency=None):
        page = self.pages[key]
        self._touch(page)
        if self.history and self.history.gpu_lru is not None and page.gpu_slot is not None:
            self.history.gpu_lru[key] = page
            self.history.gpu_lru.move_to_end(key)
        ticket = Ticket(
            self.clock, key, page.epoch, operation, page.gpu_slot, page.host_slot,
            self.identity, valid_tokens, dependency,
        )
        self.tickets[ticket.number] = ticket
        return ticket

    def source(self, key):
        self._check()
        page = self.pages[key]
        if page.pending is not None:
            return "wait"
        if page.gpu_ready:
            return "gpu"
        if page.host_ready:
            return "cpu"
        if page.ssd_ready:
            return "ssd"
        return "missing"

    def begin_transfer(
        self, key: PageKey, operation: Transfer, *, read_only_backup=False, dependency=None
    ) -> Ticket:
        self._check()
        operation = Transfer(operation)
        page = self.pages[key]
        if operation != Transfer.SSD_GPU and page.host_slot is None:
            raise RuntimeError("transfer needs a host lease")
        if read_only_backup and operation is not Transfer.D2H:
            raise ValueError('concurrent read-only backup requires D2H')
        if not page.owners or page.pending or (page.readers and not read_only_backup):
            raise RuntimeError("transfer requires a live owner and exclusive page access")
        if operation in (Transfer.SSD_GPU, Transfer.SSD_CPU) and not page.ssd_ready:
            raise RuntimeError("SSD read lacks a valid pinned backing page")
        if operation in (Transfer.H2D, Transfer.CPU_SSD) and not page.host_ready:
            raise RuntimeError("CPU source is not ready")
        if operation == Transfer.D2H and not page.gpu_ready:
            raise RuntimeError("GPU source is not ready")
        if operation == Transfer.CPU_SSD and page.valid_tokens != self.page_size:
            raise RuntimeError("only a completed page may be written to SSD")
        if operation in (Transfer.SSD_GPU, Transfer.H2D):
            if page.dirty:
                raise RuntimeError("cannot overwrite dirty GPU contents")
            self._allocate_gpu(page)
            page.gpu_ready = False
        if operation in (Transfer.SSD_CPU, Transfer.D2H):
            if operation == Transfer.SSD_CPU and page.dirty:
                raise RuntimeError("cannot replace current backing with old SSD data")
            page.host_ready = False
        ticket = self._ticket(key, operation, dependency=dependency)
        page.pending = ticket
        return ticket

    def begin_write(
        self, key: PageKey, owner: Owner, valid_tokens: int, *, token_count: int = 1
    ) -> Ticket:
        """Reserve one page's append span; an Extend may span several pages."""
        self._check()
        page = self.pages[key]
        if (
            owner not in page.owners or key.private_owner != owner
            or page.pending or page.readers
        ):
            raise RuntimeError("new K/V needs an exclusively owned private page")
        if (token_count <= 0 or valid_tokens != page.valid_tokens + token_count
                or valid_tokens > self.page_size):
            raise ValueError("append must advance exactly the supplied token count")
        if page.valid_tokens and not page.gpu_ready:
            raise RuntimeError("partial historical page must be restored before append")
        self._allocate_gpu(page)
        ticket = self._ticket(key, "append", valid_tokens)
        page.pending = ticket
        # Invalidate backing before dispatch; no stale copy can be published.
        page.host_ready = page.ssd_ready = page.gpu_ready = False
        page.dirty = True
        return ticket

    def begin_consume(self, keys) -> tuple[Ticket, ...]:
        """Atomically pin the actual set until the Attention completion event."""
        self._check()
        keys = tuple(keys)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate page in Attention read set")
        for key in keys:
            page = self.pages[key]
            if not page.owners or not page.gpu_ready or page.pending:
                raise RuntimeError("Attention attempted to consume unavailable K/V")
        result = []
        for key in keys:
            ticket = self._ticket(key, "consume")
            self.pages[key].readers.add(ticket.number)
            result.append(ticket)
        return tuple(result)

    def complete(self, ticket: Ticket, *, success: bool):
        """Acknowledge a terminal event once; failures stop future submissions."""
        if self.closed or self.tickets.get(ticket.number) != ticket:
            raise RuntimeError("stale or duplicate completion")
        page = self.pages[ticket.key]
        if (
            page.epoch != ticket.epoch or page.gpu_slot != ticket.gpu_slot
            or page.host_slot != ticket.host_slot
        ):
            raise RuntimeError("completion refers to a recycled slot/generation")
        if ticket.operation == "consume":
            page.readers.remove(ticket.number)
        else:
            if page.pending != ticket:
                raise RuntimeError("completion does not own the transfer")
            page.pending = None
            if success:
                if ticket.operation in (Transfer.SSD_GPU, Transfer.H2D, "append"):
                    page.gpu_ready = True
                if ticket.operation in (Transfer.SSD_CPU, Transfer.D2H):
                    page.host_ready = True
                if ticket.operation == Transfer.D2H:
                    page.dirty = False
                if ticket.operation == Transfer.CPU_SSD:
                    page.ssd_ready = True
                if ticket.operation == "append":
                    page.valid_tokens = ticket.valid_tokens
        self.tickets.pop(ticket.number)
        self.fatal |= not success

    def release_owner(self, owner: Owner):
        # Cancellation relinquishes logical ownership, never in-flight buffers.
        self.retired.add(owner)
        for page in self.pages.values():
            page.owners.discard(owner)

    def reclaim(self, key: PageKey):
        self._check()
        page = self.pages[key]
        if page.owners or page.pending or page.readers or page.dirty or page.reservations:
            raise RuntimeError("page still owned, dirty or in flight")
        if self.history and key.private_owner is None:
            raise RuntimeError("bounded history remains catalog-owned until reset")
        if page.gpu_slot is not None:
            if self.history and self.history.gpu_lru is not None:
                del self.history.gpu_lru[key]
            self.free.append(page.gpu_slot)
        del self.pages[key]
        if page.host_slot is not None:
            del self.host_slots[page.host_slot]

    def discard_cancelled_private(self, key: PageKey):
        """Discard a cancelled tail only after all compute/DMA tickets ended."""
        self._check()
        page = self.pages[key]
        if key.private_owner is None or key.private_owner not in self.retired:
            raise RuntimeError("only a cancelled private page can be discarded")
        if page.owners or page.pending or page.readers or page.reservations:
            raise RuntimeError("cancelled page still owned or in flight")
        page.dirty = False
        self.reclaim(key)

    def close(self, *, dma_closed: bool):
        """Caller must stop submissions and prove both DMA and compute quiescence."""
        if self.closed:
            return
        if not dma_closed or self.tickets or self.reservations:
            raise RuntimeError("cannot close while DMA/compute may use reserved storage")
        self.closed = True
        self.pages.clear()
        self.host_slots.clear()
        self.free.clear()
