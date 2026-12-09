"""Complete-tail SSD deduplication, owned by the Sparse engine.

Only live, fully written pages are candidates. Token identity includes every
input through the page's LAST token; hashes only shortlist exact comparisons.
GPU/host pages stay private. No Sparse page is inserted into native radix.
"""
from array import array
from collections import Counter
from dataclasses import dataclass
import hashlib
from itertools import islice
import json

import torch

from .sparse_residency import Transfer


class TailTokens:
    def __init__(self, prompt, history, context):
        self.prompt = tuple(prompt)
        self.tokens = list(self.prompt[:history])
        self.context = context
        self.pending = []
        self.captured = history
        self.hashed = 0
        self.digest = hashlib.sha256()

    def capture(self, inputs, history, count):
        # ForwardBatch inputs have already passed native future-map resolution.
        # Clone on the forward stream: do not retain a reusable sampling buffer.
        if history != self.captured or inputs.numel() != count:
            raise RuntimeError('tail token stream has a missing/repeated forward')
        self.pending.append(inputs.detach().clone())
        self.captured += count

    def identity(self, end):
        if end % 16 or end > self.captured or end < self.hashed:
            raise RuntimeError('tail identity needs a completed, ordered full page')
        if self.pending:
            values = torch.cat(self.pending).cpu().tolist()
            if any(type(v) is not int or v < 0 for v in values):
                raise RuntimeError('tail token identity contains unresolved token IDs')
            start = len(self.tokens)
            expected = self.prompt[start:min(start+len(values), len(self.prompt))]
            if tuple(values[:len(expected)]) != expected:
                raise RuntimeError('restored Extend tokens differ from the original prompt')
            self.tokens.extend(values)
            self.pending.clear()
        if end > len(self.tokens):
            raise RuntimeError('tail token identity is incomplete')
        self.digest.update(array('q', self.tokens[self.hashed:end]).tobytes())
        self.hashed = end
        return self.context, end, self.digest.digest()

    def equal_through(self, other, end):
        return (self.context == other.context and min(len(self.tokens), len(other.tokens)) >= end
                and all(a == b for a,b in zip(islice(self.tokens,end), islice(other.tokens,end))))


def full_host_page(session, key):
    pages = [ledger.pages[key] for ledger in session.resources.gpu.ledgers]
    if (any(not p.host_ready or p.valid_tokens != 16 or p.pending or p.readers
            or not p.owners or p.dirty for p in pages)
            or len({p.host_slot for p in pages}) != 1):
        raise RuntimeError('tail dedup needs a full completed host page in every layer')
    return pages[0].host_slot


def equal_payload(session, key, other, other_key):
    a, b = full_host_page(session,key)*16, full_host_page(other,other_key)*16
    for layer in range(session.pool.layer_num):
        for buffers in (session.host.k_buffer, session.host.v_buffer):
            # Exact bits, including signed zeros/NaNs; no floating tolerance.
            if not torch.equal(buffers[layer][a:a+16].view(torch.uint8),
                               buffers[layer][b:b+16].view(torch.uint8)):
                return False
    return True


@dataclass
class Candidate:
    session: object
    private_key: object
    canonical: str


class TailWriteback:
    def __init__(self, manager):
        self.manager = manager
        self.candidates = {}
        self.by_owner = {}
        self.serial = 0
        self.stats = Counter()

    def persist(self, session, page):
        end = (page+1)*16
        tokens = session.tail_tokens
        identity = tokens.identity(end)
        key = session.resources.keys[page]
        full_host_page(session,key)
        self.stats['full_pages_checked'] += 1
        for candidate in self.candidates.get(identity, ()):
            other = candidate.session
            if not tokens.equal_through(other.tail_tokens,end):
                self.stats['prefix_mismatches'] += 1
                continue
            if not equal_payload(session,key,other,candidate.private_key):
                self.stats['kv_mismatches'] += 1
                continue
            self.manager.store.alias_claim(session.resources.rid,key.storage_key,candidate.canonical)
            for ledger in session.resources.gpu.ledgers:
                ticket = ledger.begin_transfer(key,Transfer.CPU_SSD)
                ledger.complete(ticket,success=True)
            self.stats['deduplicated_pages'] += 1
            self._add(identity,session,key,candidate.canonical)
            return
        # Existing synchronous persist returns only after every layer's SSD
        # write is committed. Never publish a candidate on submit/failure.
        session.executor.persist([key])
        self.serial += 1
        canonical = 'granulekv-tail:' + json.dumps([session.resources.rid,self.serial])
        self.manager.store.promote_claim(session.resources.rid,key.storage_key,canonical)
        self._add(identity,session,key,canonical)
        self.stats['written_pages'] += 1

    def _add(self, identity, session, key, canonical):
        candidate = Candidate(session,key,canonical)
        self.candidates.setdefault(identity,[]).append(candidate)
        self.by_owner.setdefault(session.resources.rid,[]).append((identity,candidate))

    def retire(self, rid):
        # Remove comparison sources before their private host buffers are freed.
        for identity,candidate in self.by_owner.pop(rid,()):
            values = self.candidates[identity]
            values.remove(candidate)
            if not values:
                del self.candidates[identity]
