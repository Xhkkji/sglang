"""Checked SSD banks for the frozen LooGLE workload. Caller holds the device lock."""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import torch

from .persistent_prefix import atomic_json, sha256_file, weight_identity
from .sparse_prefix import CommittedPrefix
from .store import Entry


def require(ok, message):
    if not ok:
        raise ValueError("LooGLE corpus: " + message)


def load(path):
    return json.loads(path.read_text())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Corpus:
    bank: Path
    layout: dict
    layers: int
    dtype: torch.dtype

    @property
    def index(self):
        return self.bank / "index.json"

    def check_index(self, state, generation=None):
        record = load(self.index)
        require(
            record["layout"] == self.layout and record["state"] == state,
            "wrong generation state or SSD geometry",
        )
        if generation is not None:
            require(record["generation"] == generation, "stale builder")
        return record

    def validate_prefixes(self, rows):

        require(
            len(rows) == 12 and len({x["document"] for x in rows}) == 12, "documents"
        )
        require(
            sum(len(x["ids"]) // 16 for x in rows)
            <= self.layout["end"] - self.layout["first"],
            "capacity",
        )
        for i, row in enumerate(rows):
            ids = row["ids"]
            require(
                row["group"] == "ABC"[i // 4]
                and 0 < len(ids) <= 32768
                and len(ids) % 16 == 0
                and all(type(t) is int and t >= 0 for t in ids)
                and row["sha256"] == fingerprint(ids),
                "token identity or group",
            )

    def begin(self, generation, folder):
        """Called only by the exclusive owner of an explicit new build."""
        rows = load(folder / "prefixes.json")
        self.validate_prefixes(rows)
        self.bank.mkdir(mode=0o700, exist_ok=False)
        atomic_json(self.bank / "prefixes.json", rows)
        atomic_json(
            self.index,
            dict(
                layout=self.layout,
                state="BUILDING",
                generation=generation,
                bundle=sha256_file(folder / "bundle.json"),
                prefixes=sha256_file(self.bank / "prefixes.json"),
                weights=load(folder / "weights.json"),
            ),
        )

    def bank_rows(self, index):
        require(
            sha256_file(self.bank / "prefixes.json") == index["prefixes"],
            "modified tokens",
        )
        rows = load(self.bank / "prefixes.json")
        self.validate_prefixes(rows)
        return rows

    def preflight(self, folder, building):
        rows = load(folder / "prefixes.json")
        self.validate_prefixes(rows)
        if building:
            require(not self.bank.exists(), "existing corpus, never rebuild implicitly")
            weights = weight_identity(self.layout["model"])
            atomic_json(folder / "weights.json", weights)
        else:
            index = self.check_index("READY")
            require(
                index["weights"] == weight_identity(self.layout["model"]),
                "weight fingerprint",
            )
            require(
                sha256_file(folder / "bundle.json") == index["bundle"]
                and rows == self.bank_rows(index),
                "different workload",
            )
            for rank in range(self.layout["tp"]):
                self.read_manifest(index, rank)

    def manifest_path(self, rank):
        return self.bank / f"rank-{rank}.json"

    def read_manifest(self, index, rank):
        path = self.manifest_path(rank)
        require(index["manifests"][rank] == sha256_file(path), "rank manifest checksum")
        info = load(path)
        require(
            info["rank"] == rank
            and info["generation"] == index["generation"]
            and len(info["documents"]) == 12,
            "rank or generation",
        )
        return info

    def check_mapping(self, keys, slots, mapping, reverse):

        for key, slot in zip(keys, slots, strict=True):
            require(
                type(slot) is int
                and self.layout["first"] <= slot < self.layout["end"]
                and mapping.setdefault(key, slot) == slot
                and reverse.setdefault(slot, key) == key,
                "conflicting slot identity",
            )

    def export(self, catalog, rank, generation):
        index = self.check_index("BUILDING", generation)
        rows = self.bank_rows(index)
        store = catalog.runtime.store
        require(len(catalog.records) == len(rows), "missing populated records")
        docs, mapping, reverse = [], {}, {}
        for i, row in enumerate(rows):
            identity = tuple(k.storage_key for k in catalog.keys(row["ids"]))
            record = catalog.records[identity]
            slots = store.locations(record.lease, identity)
            self.check_mapping(identity, slots, mapping, reverse)
            path = self.bank / f"{rank}-{i}.pt"
            with path.open("xb") as stream:
                torch.save(record.summaries.cpu(), stream)
                stream.flush()
                os.fsync(stream.fileno())
            docs.append(
                dict(
                    keys=list(identity),
                    slots=slots,
                    document=row["document"],
                    payload=list(record.payload_sha256),
                    summary=sha256_file(path),
                )
            )
        atomic_json(
            self.manifest_path(rank),
            dict(
                rank=rank,
                generation=generation,
                namespace=catalog.namespace,
                documents=docs,
            ),
        )
        return sha256_file(self.manifest_path(rank))

    def publish(self, generation, checksums):
        """Publish only after verification and all DMA close receipts."""
        index = self.check_index("BUILDING", generation)
        index["manifests"] = checksums
        rows = self.bank_rows(index)
        require(len(checksums) == self.layout["tp"], "rank count")
        for rank in range(self.layout["tp"]):
            info = self.read_manifest(index, rank)
            require(
                [d["document"] for d in info["documents"]]
                == [x["document"] for x in rows],
                "different rank documents",
            )
        index["state"] = "READY"
        atomic_json(self.index, index)

    def restore(self, catalog, rank):
        """Reconstruct canonical entries once. Each document pins its own reference."""
        index = self.check_index("READY")
        rows = self.bank_rows(index)
        info = self.read_manifest(index, rank)
        require(info["namespace"] == catalog.namespace, "model/config mismatch")
        store = catalog.runtime.store
        require(
            not store.entries and not store.leases and not catalog.records,
            "import requires an empty directory",
        )
        mapping, reverse, prepared = {}, {}, []
        for i, (row, doc) in enumerate(zip(rows, info["documents"], strict=True)):
            keys = catalog.keys(row["ids"])
            identity = tuple(k.storage_key for k in keys)
            require(
                row["document"] == doc["document"]
                and list(identity) == doc["keys"]
                and len(doc["payload"]) == self.layers,
                "prefix identity",
            )
            self.check_mapping(identity, doc["slots"], mapping, reverse)
            path = self.bank / f"{rank}-{i}.pt"
            require(sha256_file(path) == doc["summary"], "summary checksum")
            summary = torch.load(path, map_location="cpu", weights_only=True)
            require(
                summary.shape == (self.layers, len(keys), 2, 4, 128)
                and summary.dtype == self.dtype,
                "summary layout",
            )
            record = CommittedPrefix(
                keys,
                len(row["ids"]),
                summary,
                tuple(doc["payload"]),
                f"corpus:{index['generation']}:{i}",
            )
            prepared.append((row, identity, record))
        with store.lock:
            require(set(reverse) <= store.excluded, "unprotected corpus slots")
            for key, slot in mapping.items():
                store.entries[key] = Entry(slot, valid=True)
            for row, identity, record in prepared:
                require(
                    len(store.lookup(record.lease, identity)) == len(identity),
                    "partial pin",
                )
                catalog.records[identity] = record
        return prepared
