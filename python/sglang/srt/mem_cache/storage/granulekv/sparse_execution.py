"""Synchronous Sparse execution over engine-owned real pool leases.

Selection is an input, not an allocation decision. Transport completion is
separate from publishing ledger readiness. A later Strata scheduler can order
transfers differently while preserving the same per-layer ownership rules.
No native radix node, request row or LayerDoneCounter is published here.
"""

from dataclasses import dataclass

import torch

from .sparse_attention import CompactAttention
from .sparse_io import SparseRead
from .sparse_request import LayerView, append_spans
from .sparse_residency import CapacityError, Owner, Transfer


@dataclass(frozen=True)
class LayerExecution:
    owner: Owner
    step: int
    layer: int
    view: LayerView
    output: torch.Tensor
    gpu_hits: int
    cpu_reads: int
    ssd_reads: int


@dataclass
class PreparedLayer:
    request: object
    step: int
    layer: int
    selection: object
    page_keys: dict
    query: torch.Tensor
    view: LayerView
    reservation: int
    writes: tuple
    gpu_hits: int
    cpu_reads: int
    ssd_reads: int
    consumes: tuple = ()
    consumed: bool = False
    finished: bool = False
    scale: float | None = None
    backups: tuple | None = None
    metadata_event: object = None


def acknowledge(ledger, tickets, wait):
    """A timeout/exception does not prove terminal DMA: retain every ticket."""
    tickets = tuple(tickets)
    if len(set(tickets)) != len(tickets):
        raise ValueError("duplicate completion ticket")
    wait()
    # Preflight the entire group before acknowledging any of its pages.
    if any(ledger.tickets.get(ticket.number) != ticket for ticket in tickets):
        raise RuntimeError("stale completion group")
    for ticket in tickets:
        ledger.complete(ticket, success=True)


class SynchronousSparseExecutor:
    def __init__(self, pool, host_pool, lease, runtime=None, *, source_policy=None):
        from sglang.srt.mem_cache.l2_transfer import L2TransferEngine

        if (host_pool.layout != 'layer_first' or host_pool.page_size != 16
                or len(lease.ledgers) != pool.layer_num):
            raise ValueError("sparse execution requires layer_first/page16/all layers")
        if runtime is not None and (runtime.pool is not pool or runtime.host_pool is not host_pool):
            raise ValueError("runtime registrations must match the leased pools")
        self.pool, self.host, self.lease, self.runtime = pool, host_pool, lease, runtime
        self.attention = CompactAttention(pool.k_buffer[0].device)
        self.transport = L2TransferEngine('kernel')
        self.source_policy = source_policy
        self.failed = False
        self.mixed_transport = None

    def _event(self):
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.pool.k_buffer[0].device))
        return event

    def submit_h2d(self, tickets):
        """Reuse native L2 streams/kernels; the caller owns readiness tickets."""
        from sglang.srt.mem_cache.l2_transfer import L2Transfer

        by_layer = {}
        for layer, ticket in tickets:
            by_layer.setdefault(layer, []).append(ticket)
        device = self.pool.k_buffer[0].device
        transfers = []
        for layer, group in by_layer.items():
            host_indices = torch.tensor([t.host_slot * 16 + i for t in group for i in range(16)],
                                        dtype=torch.int64, device=device)
            gpu_indices = torch.tensor([t.gpu_slot * 16 + i for t in group for i in range(16)],
                                       dtype=torch.int64, device=device)
            transfers.append(L2Transfer(self.host, self.pool, host_indices, gpu_indices,
                                        layer_mapper=lambda _, layer=layer: layer))
        return self.transport.submit_host_to_device(transfers, layer_num=1)

    def _restore(self, layer, ledger, keys, rid):
        if self.mixed_transport is not None:
            group = self.mixed_transport.submit([(layer, key) for key in keys], rid)
            self.mixed_transport.progress(group, wait=True)
            return group.gpu_hits, group.cpu_hits, len(group.io_tickets)

        cpu, ssd, hits = [], [], 0
        # Validate every source before mutating readiness.
        sources = [(key, self.source_policy(ledger, key) if self.source_policy
                    else ledger.source(key)) for key in keys]
        if any(source not in ('gpu', 'cpu', 'ssd') for _, source in sources):
            raise RuntimeError("historical Sparse page has no completed backing")
        if any(source == 'ssd' for _, source in sources) and self.runtime is None:
            raise RuntimeError("SSD restore requires the registered GranuleKV runtime")
        for key, source in sources:
            if source == 'gpu':
                hits += 1
            elif source == 'cpu':
                cpu.append(ledger.begin_transfer(key, Transfer.H2D))
            else:
                ssd.append(ledger.begin_transfer(key, Transfer.SSD_GPU))
        if cpu:
            completion = self.submit_h2d([(layer, ticket) for ticket in cpu])
            acknowledge(ledger, cpu, completion.finish_event.synchronize)
            if self.runtime is not None:
                self.runtime.stats['history_h2d_bytes'] += len(cpu) * self.runtime.gpu.layer_bytes[layer]
        if ssd:
            future = self.runtime.read_sparse_async(
                rid, [SparseRead(t.key.storage_key, layer, gpu_page=t.gpu_slot) for t in ssd],
                [self._event()])
            acknowledge(ledger, ssd, lambda: future.result(timeout=120))
        return hits, len(cpu), len(ssd)

    def prepare_layer(self, request, layer, selection, page_keys, query, new_k, new_v, *, rid):
        if self.failed or request.cancelled or self.lease.closed:
            raise RuntimeError("sparse executor/request is unavailable")
        if (request.query_tokens != selection.query_tokens
                or request.history_tokens != selection.history_tokens
                or layer in request.completed or not 0 <= layer < request.layers
                or request.layers != len(self.lease.ledgers)):
            raise ValueError("selection does not describe the active request step")
        if (query.shape[0] != selection.query_tokens or new_k.shape != new_v.shape
                or new_k.shape[0] != selection.query_tokens):
            raise ValueError("new Q/K/V do not cover the active query span")
        ledger = self.lease.ledgers[layer]
        keys = tuple(page_keys[p] for p in selection.attention)
        if any(request.owner not in ledger.pages[key].owners for key in keys):
            raise RuntimeError("request does not own its selected pages")
        reservation = ledger.reserve_working_set(keys)
        try:
            hits, cpu, ssd = self._restore(
                layer, ledger, [page_keys[p] for p in selection.history], rid)
            k_pool, v_pool = self.pool.get_kv_buffer(layer)
            writes = []
            for span in append_spans(request.history_tokens, request.query_tokens):
                ticket = ledger.begin_write(page_keys[span.page], request.owner,
                                            span.end, token_count=span.tokens)
                writes.append(ticket)
                start = span.page * 16 + span.start - request.history_tokens
                target = slice(ticket.gpu_slot * 16 + span.start, ticket.gpu_slot * 16 + span.end)
                k_pool[target].copy_(new_k[start:start + span.tokens])
                v_pool[target].copy_(new_v[start:start + span.tokens])
            acknowledge(ledger, writes, self._event().synchronize)
            view = LayerView.ready(selection, ledger, page_keys)
            # Keep the reservation while other requests prepare their views.
            # Consumption starts only after all prefetch/backing work is done.
            return PreparedLayer(request, request.step, layer, selection, page_keys,
                                 query, view, reservation, tuple(writes), hits, cpu, ssd)
        except BaseException:
            self.failed = True
            raise

    def begin_attention(self, prepared):
        if self.failed or prepared.consumes or prepared.finished:
            raise RuntimeError("invalid prepared Sparse consumption")
        ledger = self.lease.ledgers[prepared.layer]
        prepared.consumes = ledger.begin_consume(
            tuple(prepared.page_keys[p] for p in prepared.selection.attention))

    def complete_attention(self, prepared):
        if not prepared.consumes or prepared.consumed:
            raise RuntimeError("invalid Sparse Attention acknowledgement")
        acknowledge(self.lease.ledgers[prepared.layer], prepared.consumes, lambda: None)
        prepared.consumed = True

    def enqueue_backup(self, prepared, after_event):
        """D2H reads may coexist with Attention readers; retain both tickets.

        Reuse the native L2 copy stream, but copy only this layer's valid tail.
        The full-layer native backup API cannot represent this Sparse mapping.
        """
        ledger = self.lease.ledgers[prepared.layer]
        k_pool, v_pool = self.pool.get_kv_buffer(prepared.layer)
        stream = self.transport.device_to_host_stream
        backups = []
        prepared.backups = backups  # Retain partial submissions on any exception.
        with torch.cuda.stream(stream):
            stream.wait_event(after_event)
            for write in prepared.writes:
                ticket = ledger.begin_transfer(write.key, Transfer.D2H, read_only_backup=True)
                backups.append(ticket)
                valid = ledger.pages[write.key].valid_tokens
                src = slice(ticket.gpu_slot*16, ticket.gpu_slot*16+valid)
                dst = slice(ticket.host_slot*16, ticket.host_slot*16+valid)
                self.host.k_buffer[prepared.layer][dst].copy_(k_pool[src], non_blocking=True)
                self.host.v_buffer[prepared.layer][dst].copy_(v_pool[src], non_blocking=True)
            event = self._event()
        return event

    def finish_layer(self, prepared, output):
        if self.failed or not prepared.consumed or prepared.finished:
            raise RuntimeError("Sparse layer has no completed Attention")
        request, layer = prepared.request, prepared.layer
        ledger = self.lease.ledgers[layer]
        try:
            # All batch consumers must be acknowledged before releasing any
            # shared working set. New private pages gain CPU backing as before.
            k_pool, v_pool = self.pool.get_kv_buffer(layer)
            backups = [] if prepared.backups is None else prepared.backups
            for write in (prepared.writes if prepared.backups is None else ()):
                ticket = ledger.begin_transfer(write.key, Transfer.D2H)
                backups.append(ticket)
                valid = ledger.pages[write.key].valid_tokens
                src = slice(ticket.gpu_slot * 16, ticket.gpu_slot * 16 + valid)
                dst = slice(ticket.host_slot * 16, ticket.host_slot * 16 + valid)
                self.host.k_buffer[layer][dst].copy_(k_pool[src], non_blocking=True)
                self.host.v_buffer[layer][dst].copy_(v_pool[src], non_blocking=True)
            acknowledge(ledger, backups, self._event().synchronize if prepared.backups is None else lambda: None)
            ledger.release_working_set(prepared.reservation)
            if ledger.history:
                ledger.history.backup(self, layer)
            request.complete_layer(request.owner, prepared.step, layer)
            prepared.finished = True
            return LayerExecution(request.owner, prepared.step, layer, prepared.view, output,
                                  prepared.gpu_hits, prepared.cpu_reads, prepared.ssd_reads)
        except BaseException:
            self.failed = True
            raise

    def run_layer(self, request, layer, selection, page_keys, query, new_k, new_v, *, scale, rid):
        prepared = self.prepare_layer(request, layer, selection, page_keys, query, new_k, new_v, rid=rid)
        prepared.scale = scale
        try:
            self.begin_attention(prepared)
            result = self.attention.run(query, self.pool, layer, (prepared.view,), scale=scale)
            result.completion.synchronize()
            self.complete_attention(prepared)
            return self.finish_layer(prepared, result.output)
        except BaseException:
            self.failed = True
            raise

    def persist(self, page_keys):
        """Publish full pages only after every layer has a completed CPU copy."""
        if self.failed or self.runtime is None:
            raise RuntimeError("writeback requires a healthy GranuleKV runtime")
        keys = tuple(page_keys)
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("writeback requires distinct full pages")
        host_pages = []
        for key in keys:
            pages = [ledger.pages[key] for ledger in self.lease.ledgers]
            if (any(not p.host_ready or p.valid_tokens != 16 or p.pending or p.readers
                    or not p.owners for p in pages)
                    or len({p.host_slot for p in pages}) != 1):
                raise RuntimeError("writeback requires the same completed host page across all layers")
            host_pages.append(pages[0].host_slot)
        groups = [(ledger, [ledger.begin_transfer(key, Transfer.CPU_SSD) for key in keys])
                  for ledger in self.lease.ledgers]
        try:
            indices = torch.tensor([p * 16 + i for p in host_pages for i in range(16)])
            if not self.runtime.write_async([key.storage_key for key in keys], indices).result(timeout=120):
                raise CapacityError("SSD has no unleased space for Sparse writeback")
            for ledger, tickets in groups:
                acknowledge(ledger, tickets, lambda: None)
        except BaseException:
            self.failed = True
            raise
