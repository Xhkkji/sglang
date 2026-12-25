"""Request-scoped synchronous Sparse handoff and incremental KV lifecycle.

Does not own native request rows or tree locks: the engine adapter keeps them
until handoff succeeds, then releases them via native APIs. This session owns
only its explicit resource lease. A failed copy/I/O quarantines that lease.
"""
from collections import Counter, deque
from enum import Enum, auto

import torch

from .sparse_backend import SparseLayerPlan
from .sparse_execution import SynchronousSparseExecutor
from .sparse_policy import SparseSelector, page_envelopes
from .sparse_request import SparseRequestState


class Phase(Enum):
    RESERVED = auto()
    HANDOFF = auto()
    READY = auto()
    RUNNING = auto()
    FAILED = auto()
    CLOSED = auto()


def ssd_history_source(ledger, key):
    """Placement policy, not readiness mutation; partial pages retain CPU use."""
    source = ledger.source(key)
    page = ledger.pages[key]
    if source in ('cpu', 'ssd') and page.valid_tokens == ledger.page_size:
        if not page.ssd_ready:
            raise RuntimeError('complete Sparse history lacks committed SSD backing')
        return 'ssd'
    return source


class SparseSession:
    def __init__(self, resources, pool, host_pool, runtime, config, *, selector=None, prefetch_factory=None, placement=None):
        if runtime.store is not resources.manager.store:
            raise ValueError('Sparse session and resource lease use different SSD stores')
        admission = resources.manager.admission
        summary_bytes = pool.layer_num * 2 * pool.head_num * pool.head_dim * pool.k_buffer[0].element_size()
        local_heads = getattr(admission, "local_query_heads", admission.query_heads)
        query_bytes = (pool.layer_num * admission.max_query_tokens * local_heads
                       * pool.head_dim * pool.k_buffer[0].element_size()
                       if prefetch_factory is not None else 0)
        if (admission.summary_bytes_per_page < summary_bytes
                or admission.workspace_bytes_per_request < 128 * 1024**2 + query_bytes):
            raise ValueError('Sparse session requires reserved summary and Attention workspace memory')
        if config != admission.config or config.page_size != 16:
            raise ValueError('Sparse policy and admitted page geometry differ')
        self.resources = resources
        self.pool, self.host, self.runtime = pool, host_pool, runtime
        self.phase = Phase.RESERVED
        self.state = SparseRequestState(resources.owner, 0, pool.layer_num)
        self.selector = selector or SparseSelector(config)
        self.executor = SynchronousSparseExecutor(
            pool, host_pool, resources.gpu, runtime, source_policy=ssd_history_source)
        self.mixed_transport = None
        if placement is not None:
            from .sparse_mixed import MixedSparseTransport

            self.mixed_transport = MixedSparseTransport(
                self.state, resources.gpu, runtime, placement,
                self.executor.submit_h2d, self.executor._event)
            self.executor.mixed_transport = self.mixed_transport
        self.max_query_tokens = resources.manager.admission.max_query_tokens
        # Fixed allocation before handoff; no full-history K/V fetch for scoring.
        self.summaries = torch.empty(
            (pool.layer_num, len(resources.keys), 2, pool.head_num, pool.head_dim),
            dtype=pool.k_buffer[0].dtype, device=pool.k_buffer[0].device)
        self.summary_lengths = [0] * pool.layer_num
        self.persisted_pages = 0
        self.defer_tail_commit = False
        self.tail_tokens = None
        self.records = deque(maxlen=256)
        self.counters = Counter()
        self.previous_queries = (torch.empty(
            (pool.layer_num, admission.max_query_tokens, local_heads, pool.head_dim),
            dtype=pool.k_buffer[0].dtype, device=pool.k_buffer[0].device)
            if prefetch_factory is not None else None)
        self.prefetch = (prefetch_factory(self.state, resources.gpu, runtime, resources.keys,
                                         resources.rid, config, self.executor._event,
                                         prediction=self._predict_prefetch,
                                         **({"mixed_transport": self.mixed_transport}
                                            if self.mixed_transport is not None else {}))
                         if prefetch_factory is not None else None)

    def _predict_prefetch(self, layer, previous, immutable):
        if previous is None:
            if getattr(self.resources, 'shared', False):
                from .sparse_mix_policy import initial_prediction
                return initial_prediction(immutable,self.selector.config)
            return ()
        if previous.history_tokens // 16 == immutable:
            self.prefetch.stats['feedback_reuses'] += 1
            return self.prefetch.predictor.predict(previous, immutable)
        # Same fallback as old vLLM: new complete pages change candidate and
        # recent-window membership; score latest envelopes with previous Q.
        self.prefetch.stats['feedback_rescores'] += 1
        predicted = self.selector.select(
            self.previous_queries[layer, :previous.query_tokens],
            self.summaries[layer, :immutable], self.state.history_tokens)
        return tuple(p for p in predicted.history if p < immutable)

    def _acquire_pages(self, start, end):
        base = (len(self.resources.keys)-len(self.resources.private_indices)//16
                if getattr(self.resources.manager, "history", None) else 0)
        if start < base:
            raise RuntimeError("cannot overwrite shared history")
        for p in range(start, end):
            key = self.resources.keys[p]
            for ledger in self.resources.gpu.ledgers:
                ledger.acquire(key, self.state.owner,
                               int(self.resources.indices[(p-base)*16])//16, valid_tokens=0)

    def handoff(self, native_pool, native_indices):
        if self.phase is not Phase.RESERVED:
            raise RuntimeError('Sparse handoff is one-shot')
        count = len(native_indices)
        if count <= 0 or count > self.resources.max_tokens:
            raise ValueError('Prefill length exceeds reserved host backing')
        if (native_pool.layer_num != self.pool.layer_num
                or native_pool.head_num != self.pool.head_num
                or native_pool.head_dim != self.pool.head_dim):
            raise ValueError('Prefill and Sparse KV geometry differ')
        if (native_indices.ndim != 1 or native_indices.dtype not in (torch.int32, torch.int64)
                or bool((native_indices < 0).any())
                or bool((native_indices >= native_pool.k_buffer[0].shape[0]).any())
                or native_indices.unique().numel() != count):
            raise ValueError('Prefill indices must refer to distinct valid native KV slots')
        self.phase = Phase.HANDOFF
        try:
            dest = self.resources.indices[:count]
            for layer, ledger in enumerate(self.resources.gpu.ledgers):
                k, v = native_pool.get_kv_buffer(layer)
                # Native indices must remain leased by the caller until return.
                self.host.k_buffer[layer][dest] = k[native_indices.long()].cpu()
                self.host.v_buffer[layer][dest] = v[native_indices.long()].cpu()
                full = count // 16
                self.summaries[layer, :full].copy_(
                    page_envelopes(self.host.k_buffer[layer][dest[:full*16]]))
                self.summary_lengths[layer] = full
                for p in range((count+15)//16):
                    ledger.acquire(self.resources.keys[p], self.state.owner,
                                   int(self.resources.indices[p*16])//16,
                                   host_ready=True, valid_tokens=min(16, count-p*16))
            torch.cuda.current_stream(self.pool.k_buffer[0].device).synchronize()
            self.state.history_tokens = count
            self._persist_new_full_pages()
            self.phase = Phase.READY
        except BaseException:
            self.phase = Phase.FAILED
            raise

    def restore_prefix(self, record, history_tokens):
        if self.phase is not Phase.RESERVED or history_tokens % 16:
            raise RuntimeError('SSD restore requires a fresh page-aligned session')
        pages = history_tokens//16
        self.summaries[:, :pages].copy_(record.summaries[:, :pages])
        torch.cuda.current_stream(self.pool.k_buffer[0].device).synchronize()
        self.summary_lengths = [pages]*self.pool.layer_num
        self.persisted_pages = pages
        self.state.history_tokens = history_tokens
        self.phase = Phase.READY

    def _persist_new_full_pages(self, confirmed_tokens=None):
        end = self.state.history_tokens // 16
        if confirmed_tokens is not None:
            end = min(end, confirmed_tokens // 16)
        if end > self.persisted_pages:
            if self.tail_tokens is not None:
                for page in range(self.persisted_pages, end):
                    self.resources.manager.tail_writeback.persist(self, page)
            else:
                self.executor.persist([self.resources.keys[p]
                                       for p in range(self.persisted_pages, end)])
            self.persisted_pages = end

    def begin(self, query_tokens):
        if self.phase is not Phase.READY:
            raise RuntimeError('Sparse request is not ready for another step')
        end = self.state.history_tokens + query_tokens
        if not 0 < query_tokens <= self.max_query_tokens or end > self.resources.max_tokens:
            raise ValueError('Sparse query exceeds reserved request bounds')
        self._acquire_pages((self.state.history_tokens+15)//16, (end+15)//16)
        self.state.begin(query_tokens)
        self.phase = Phase.RUNNING
        try:
            if self.prefetch is not None:
                self.prefetch.begin()
        except BaseException:
            self.phase = Phase.FAILED
            raise

    def plan_layer(self, layer, query):
        if self.phase is not Phase.RUNNING:
            raise RuntimeError('Sparse plan has no active step')
        full = self.state.history_tokens // 16
        if self.summary_lengths[layer] != full:
            raise RuntimeError('Sparse layer summaries do not cover current history')
        return SparseLayerPlan(
            self.selector.select(query, self.summaries[layer, :full], self.state.history_tokens),
            self.resources.keys)

    def prepare_layer(self, request, layer, selection, keys, query, new_k, new_v, *, rid):
        if request is not self.state or self.phase is not Phase.RUNNING:
            raise RuntimeError('Sparse execution does not belong to this live session')
        try:
            if self.prefetch is not None:
                self.prefetch.before_layer(layer, selection)
            return self.executor.prepare_layer(request, layer, selection, keys, query, new_k, new_v,
                                               rid=self.resources.rid)
        except BaseException:
            self.phase = Phase.FAILED
            raise

    def enqueue_metadata(self, prepared):
        """Submit on the forward stream; the completion group owns its inputs."""
        layer, selection = prepared.layer, prepared.selection
        end_full = (selection.history_tokens + selection.query_tokens)//16
        for p in range(self.summary_lengths[layer], end_full):
            slot = self.resources.gpu.ledgers[layer].pages[prepared.page_keys[p]].gpu_slot
            self.summaries[layer, p].copy_(page_envelopes(
                self.pool.k_buffer[layer][slot*16:slot*16+16])[0])
        if self.previous_queries is not None:
            self.previous_queries[layer, :selection.query_tokens].copy_(prepared.query)
        prepared.metadata_event = self.executor._event()
        return prepared.metadata_event

    def finish_layer(self, prepared, output):
        request, layer = prepared.request, prepared.layer
        selection, keys, query = prepared.selection, prepared.page_keys, prepared.query
        before, count = selection.history_tokens, selection.query_tokens
        try:
            result = self.executor.finish_layer(prepared, output)
            end_full = (before + count)//16
            if prepared.metadata_event is None:
                self.enqueue_metadata(prepared).synchronize()
            self.summary_lengths[layer] = end_full
            self.records.append(dict(step=result.step, layer=layer, selected=len(selection.attention),
                                     gpu_hits=result.gpu_hits, cpu_reads=result.cpu_reads,
                                     ssd_reads=result.ssd_reads))
            self.counters.update(layer_steps=1, gpu_hits=result.gpu_hits,
                                 cpu_reads=result.cpu_reads, ssd_reads=result.ssd_reads)
            if self.prefetch is not None:
                self.prefetch.observe(layer, selection)
            if request.query_tokens is None:
                if self.prefetch is not None:
                    self.prefetch.finish_step()
                if not self.defer_tail_commit:
                    self._persist_new_full_pages()
                self.phase = Phase.READY
            return result
        except BaseException:
            self.phase = Phase.FAILED
            raise

    def run_layer(self, request, layer, selection, keys, query, new_k, new_v, *, scale, rid):
        prepared = self.prepare_layer(request, layer, selection, keys, query, new_k, new_v, rid=rid)
        prepared.scale = scale
        try:
            self.executor.begin_attention(prepared)
            result = self.executor.attention.run(query, self.pool, layer, (prepared.view,), scale=scale)
            result.completion.synchronize()
            self.executor.complete_attention(prepared)
            return self.finish_layer(prepared, result.output)
        except BaseException:
            self.phase = Phase.FAILED
            self.executor.failed = True
            raise

    def close(self, *, cancelled=False):
        if self.phase is Phase.CLOSED:
            return
        completions = getattr(self.resources.manager, 'layer_completions', None)
        if completions is not None:
            completions.progress(wait=True)
        if self.phase in (Phase.FAILED, Phase.HANDOFF):
            raise RuntimeError('Sparse failed handoff/I/O needs DMA-safe shutdown, not normal release')
        if self.phase is Phase.RUNNING and not cancelled:
            raise RuntimeError('Sparse step has not completed every layer')
        if self.prefetch is not None:
            if hasattr(self.prefetch, 'close'):
                self.prefetch.close()
            else:
                self.prefetch.drain()
        if self.mixed_transport is not None:
            self.mixed_transport.drain()
        ledgers = self.resources.gpu.ledgers
        if any(l.tickets or l.reservations for l in ledgers):
            raise RuntimeError('Sparse request still has in-flight work')
        self.runtime.drain()
        self.state.cancel()
        if getattr(self.resources, 'shared', False):
            self.resources.close()
            self.summaries = self.previous_queries = None
            self.executor.attention = None
            self.phase = Phase.CLOSED
            return
        for ledger in ledgers:
            ledger.release_owner(self.state.owner)
            for key in list(ledger.pages):
                ledger.discard_cancelled_private(key)
        self.resources.close()
        self.summaries = None
        self.previous_queries = None
        self.executor.attention = None
        self.phase = Phase.CLOSED
