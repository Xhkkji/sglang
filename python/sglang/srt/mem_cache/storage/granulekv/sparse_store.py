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
            private = self.claims[rid]
            shared = [key for key in self.leases[rid] if key not in private]
            for key in shared:
                self.entries[key].pins -= 1
                del self.leases[rid][key]
            self.retire(rid, quiescent=True)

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
