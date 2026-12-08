"""Session-local SSD slot directory, excluding explicitly reserved corpus bytes.

KV policy stays outside the I/O library; persistent import restores validated
entries separately. Reset never makes excluded slots writable.
"""

from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock


@dataclass
class Entry:
    slot: int
    valid: bool = False
    pins: int = 0


class BlockStore:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("SSD region cannot hold one complete KV page")
        self.capacity = capacity
        self.excluded = set()
        self.entries = OrderedDict()
        self.free = list(range(capacity - 1, -1, -1))
        self.leases = {}
        self.lock = RLock()

    def exclude(self, slots):
        with self.lock:
            if self.entries or self.leases:
                raise RuntimeError("exclude reserved SSD slots before any allocation")
            slots=set(slots)
            if any(s<0 or s>=self.capacity for s in slots):
                raise ValueError("reserved slot outside directory")
            self.excluded=slots
            self.free=[s for s in self.free if s not in slots]

    def reserve(self, keys):
        """Atomically reserve missing pages; pending duplicates decline admission."""
        keys = list(dict.fromkeys(keys))
        with self.lock:
            if any(k in self.entries and not self.entries[k].valid for k in keys):
                return None
            missing = [k for k in keys if k not in self.entries]
            victims = [
                k
                for k, e in self.entries.items()
                if k not in keys and e.valid and e.pins == 0 and e.slot not in self.excluded
            ]
            if len(missing) > len(self.free) + len(victims):
                return None
            for key in victims[: max(0, len(missing) - len(self.free))]:
                self.free.append(self.entries.pop(key).slot)
            result = {}
            for key in missing:
                entry = Entry(self.free.pop(), pins=1)
                self.entries[key] = entry
                result[key] = entry.slot
            return result

    def commit(self, reservation, success):
        with self.lock:
            for key, slot in reservation.items():
                entry = self.entries[key]
                if entry.slot != slot or entry.valid or entry.pins != 1:
                    raise RuntimeError("SSD reservation identity changed")
            for key in reservation:
                entry = self.entries[key]
                if success:
                    entry.valid = True
                    entry.pins = 0
                else:
                    self.free.append(self.entries.pop(key).slot)

    def lookup(self, rid, keys):
        """Pin a restorable contiguous prefix until consumed/released by this rid."""
        with self.lock:
            self.release(rid)
            found = {}
            for key in keys:
                entry = self.entries.get(key)
                if entry is None or not entry.valid:
                    break
                if key not in found:
                    entry.pins += 1
                found[key] = entry.slot
                self.entries.move_to_end(key)
            self.leases[rid] = found
            # Caller keys represent successive prefix hashes, normally all unique.
            return list(range(1, len(found) + 1))

    def locations(self, rid, keys):
        with self.lock:
            lease = self.leases.get(rid, {})
            if any(k not in lease for k in keys):
                raise RuntimeError("Load lacks a pinned SSD lookup lease")
            return [lease[k] for k in keys]

    def release(self, rid):
        with self.lock:
            for key in self.leases.pop(rid, {}):
                self.entries[key].pins -= 1

    def reset(self):
        with self.lock:
            if any(e.pins for e in self.entries.values()):
                raise RuntimeError("Cannot reset SSD directory with live leases")
            self.entries.clear()
            self.free = [s for s in range(self.capacity - 1, -1, -1) if s not in self.excluded]
