"""Private Sparse capacity leases over the existing SSD slot directory.

A lease holds physical slots even before any page is written. Commit publishes
readiness and the request pin under the same lock. Native BlockStore semantics
are unchanged; this subclass is only installed by the Sparse test composition.
"""
from .store import BlockStore, Entry


class SparseBlockStore(BlockStore):
    def __init__(self, capacity):
        super().__init__(capacity)
        self.claims = {}
        self.claimed_keys = {}
        # A request's private logical key may reference a canonical, verified
        # SSD page. Canonical storage lives until the final request retires.
        self.shared_aliases = {}

    def claim_shared(self, rid, shared, private):
        """Pin committed immutable pages and reserve only private growth."""
        shared, private = tuple(shared), tuple(private)
        with self.lock:
            if any(k not in self.entries or not self.entries[k].valid for k in shared):
                raise RuntimeError('shared prefix is not committed')
            if not self.claim(rid, private):
                return False
            for key in shared:
                self.entries[key].pins += 1
                self.leases[rid][key] = self.entries[key].slot
            return True

    def retire_shared(self, rid):
        with self.lock:
            slots = self.claims[rid]
            if any(k in self.entries and (not self.entries[k].valid
                   or self.entries[k].pins != 1) for k in slots):
                raise RuntimeError('Sparse SSD slots have pending writes or external readers')
            aliases = self.shared_aliases.get(rid, {})
            shared = [k for k in self.leases[rid] if k not in slots and k not in aliases]
            for key in shared:
                self.entries[key].pins -= 1
                del self.leases[rid][key]
            for private, canonical in self.shared_aliases.pop(rid, {}).items():
                entry = self.entries[canonical]
                entry.pins -= 1
                del self.leases[rid][private]
                if entry.pins == 0:
                    self.free.append(self.entries.pop(canonical).slot)
            self.retire(rid, quiescent=True)

    def alias_claim(self, rid, private_key, canonical_key):
        """Turn a reserved private slot into a ref to an existing verified KV page."""
        with self.lock:
            if canonical_key not in self.entries or not self.entries[canonical_key].valid:
                raise RuntimeError('canonical SSD page is not committed')
            if private_key not in self.claims.get(rid, {}):
                raise RuntimeError('private SSD slot is not reserved by this request')
            if private_key in self.entries:
                raise RuntimeError('cannot alias a private page after it was written')
            slot = self.claims[rid].pop(private_key)
            del self.claimed_keys[private_key]
            self.free.append(slot)
            self.entries[canonical_key].pins += 1
            self.leases[rid][private_key] = self.entries[canonical_key].slot
            self.shared_aliases.setdefault(rid, {})[private_key] = canonical_key

    def promote_claim(self, rid, private_key, canonical_key):
        """Publish a just-written private page under its verified token identity."""
        with self.lock:
            if canonical_key in self.entries:
                raise RuntimeError('canonical SSD key already exists')
            if private_key not in self.claims.get(rid, {}):
                raise RuntimeError('private SSD slot is not reserved by this request')
            entry = self.entries.get(private_key)
            if entry is None or not entry.valid or entry.pins != 1:
                raise RuntimeError('private SSD write is not committed and exclusively leased')
            del self.entries[private_key]
            slot = self.claims[rid].pop(private_key)
            del self.claimed_keys[private_key]
            # Keep the request's storage key as a lease alias for in-flight
            # reads; the canonical key owns storage until the last alias retires.
            entry.pins = 1
            self.entries[canonical_key] = entry
            self.leases[rid][private_key] = slot
            self.shared_aliases.setdefault(rid, {})[private_key] = canonical_key

    def claim(self, rid, keys):
        keys = tuple(keys)
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Sparse capacity claim requires distinct private page keys")
        if len(keys) > self.capacity:
            raise ValueError("Sparse request exceeds SSD capacity")
        with self.lock:
            if rid in self.claims or rid in self.leases:
                raise RuntimeError("Sparse SSD generation already claimed")
            if any(k in self.claimed_keys or k in self.entries for k in keys):
                raise RuntimeError("Sparse private storage identity reused")
            victims = [k for k, e in self.entries.items() if e.valid and e.pins == 0 and e.slot not in self.excluded]
            if len(keys) > len(self.free) + len(victims):
                return False
            for key in victims[:max(0, len(keys) - len(self.free))]:
                self.free.append(self.entries.pop(key).slot)
            slots = {key: self.free.pop() for key in keys}
            self.claims[rid] = slots
            self.claimed_keys.update((key, rid) for key in keys)
            self.leases[rid] = {}
            return True

    def reserve(self, keys):
        keys = list(dict.fromkeys(keys))
        with self.lock:
            if any(key in aliases for aliases in self.shared_aliases.values() for key in keys):
                raise RuntimeError('immutable aliased tail cannot be overwritten')
            owners = {self.claimed_keys.get(k) for k in keys}
            if owners == {None} or not keys:
                return super().reserve(keys)
            if len(owners) != 1 or None in owners:
                raise RuntimeError("write crosses Sparse SSD ownership domains")
            rid = owners.pop()
            if any(k in self.entries and not self.entries[k].valid for k in keys):
                return None
            reservation = {}
            for key in keys:
                if key not in self.entries:
                    slot = self.claims[rid][key]
                    self.entries[key] = Entry(slot, pins=1)
                    reservation[key] = slot
            return reservation

    def commit(self, reservation, success):
        with self.lock:
            super().commit(reservation, success)
            for key, slot in reservation.items():
                rid = self.claimed_keys.get(key)
                if rid is None:
                    continue
                if success:
                    self.entries[key].pins += 1
                    self.leases[rid][key] = slot
                else:
                    # The physical slot remains owned by the admission claim.
                    self.free.remove(slot)

    def lookup(self, rid, keys):
        with self.lock:
            if rid in self.claims:
                raise RuntimeError("Sparse references are published by commit, not prefix lookup")
            return super().lookup(rid, keys)

    def release(self, rid):
        with self.lock:
            if rid in self.claims:
                raise RuntimeError("Sparse capacity requires explicit quiescent retirement")
            return super().release(rid)

    def retire(self, rid, *, quiescent):
        with self.lock:
            if self.shared_aliases.get(rid):
                raise RuntimeError('aliased tail requires shared retirement')
            if not quiescent:
                raise RuntimeError("cannot release Sparse SSD slots before I/O quiescence")
            slots = self.claims[rid]
            if any(k in self.entries and (not self.entries[k].valid
                   or self.entries[k].pins != 1) for k in slots):
                raise RuntimeError("Sparse SSD slots have pending writes or external readers")
            self.leases.pop(rid)
            for key, slot in slots.items():
                self.entries.pop(key, None)
                del self.claimed_keys[key]
                self.free.append(slot)
            del self.claims[rid]

    def reset(self):
        with self.lock:
            if self.claims:
                raise RuntimeError("cannot reset live Sparse SSD capacity")
            super().reset()
            self.shared_aliases.clear()
