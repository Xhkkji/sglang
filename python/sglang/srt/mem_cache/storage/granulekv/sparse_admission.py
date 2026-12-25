"""GranuleKV-owned resource admission; does not implement scheduler ordering.

The SGLang adapter may ask whether a request can enter the Sparse execution
path. A ``None`` result means retain it in the existing wait queue. These
reservations are independent of native prefill chunking, prefix matching and
batch priority. They describe resources required by the Sparse lifecycle.
"""

from dataclasses import dataclass

from .sparse_policy import SparseConfig


class RequestExceedsSparseCapacity(ValueError):
    """One request cannot fit even when no other Sparse request is active."""


@dataclass(frozen=True)
class SparseAdmission:
    request_id: str
    generation: int
    host_pages: int
    gpu_pages: int
    auxiliary_bytes: int = 0


class SparseAdmissionController:
    def __init__(self, *, host_page_capacity: int, gpu_page_capacity: int,
                 config: SparseConfig, query_heads: int, max_query_tokens: int,
                 auxiliary_capacity_bytes: int = 0, summary_bytes_per_page: int = 0,
                 workspace_bytes_per_request: int = 0):
        if min(host_page_capacity, gpu_page_capacity, query_heads, max_query_tokens) <= 0:
            raise ValueError("Sparse admission capacities and geometry must be positive")
        if min(auxiliary_capacity_bytes, summary_bytes_per_page, workspace_bytes_per_request) < 0:
            raise ValueError("Sparse auxiliary memory bounds must be nonnegative")
        self.auxiliary_capacity = auxiliary_capacity_bytes
        self.summary_bytes_per_page = summary_bytes_per_page
        self.workspace_bytes_per_request = workspace_bytes_per_request
        self.auxiliary_reserved = 0
        self.host_capacity = host_page_capacity
        self.gpu_capacity = gpu_page_capacity
        self.config = config
        self.query_heads = query_heads
        self.max_query_tokens = max_query_tokens
        self.active: dict[str, SparseAdmission] = {}
        self.bounded_tail = 0  # Enabled only by a verified SSD restore experiment.
        self.host_reserved = 0
        self.gpu_reserved = 0

    def requirements(self, *, prompt_tokens: int, max_output_tokens: int, ssd_history=0):
        if min(prompt_tokens, max_output_tokens) <= 0:
            raise ValueError("Sparse request needs a nonempty prompt and output budget")
        host_pages = (prompt_tokens + max_output_tokens + self.config.page_size - 1) // self.config.page_size
        # Budget is per query head and the final attention page set is their
        # union. Reserve the safe upper bound before accepting the request.
        gpu_pages = self.config.working_set_bound(
            self.query_heads, self.max_query_tokens
        )
        if ssd_history and (not self.bounded_tail
                            or not 0 <= ssd_history < host_pages
                            or ssd_history * self.config.page_size >= prompt_tokens):
            raise RequestExceedsSparseCapacity("invalid sparse SSD history")
        if host_pages - ssd_history > self.host_capacity or gpu_pages > self.gpu_capacity:
            raise RequestExceedsSparseCapacity(
                f"request requires host/gpu pages {host_pages}/{gpu_pages}; "
                f"per-request capacity is {self.host_capacity}/{self.gpu_capacity}"
            )
        if self.auxiliary_bytes(host_pages) > self.auxiliary_capacity:
            raise RequestExceedsSparseCapacity("request exceeds Sparse summary/workspace capacity")
        return host_pages, gpu_pages

    def auxiliary_bytes(self, pages):
        return pages * self.summary_bytes_per_page + self.workspace_bytes_per_request

    def try_admit(self, request_id: str, generation: int, *, prompt_tokens: int,
                  max_output_tokens: int) -> SparseAdmission | None:
        if not request_id or generation < 0:
            raise ValueError("invalid Sparse request identity")
        existing = self.active.get(request_id)
        if existing is not None:
            if existing.generation != generation:
                raise RuntimeError("request id reused before old Sparse generation retired")
            return existing
        host_pages, gpu_pages = self.requirements(
            prompt_tokens=prompt_tokens, max_output_tokens=max_output_tokens
        )
        if (self.host_reserved + host_pages > self.host_capacity
                or self.gpu_reserved + gpu_pages > self.gpu_capacity
                or self.auxiliary_reserved + self.auxiliary_bytes(host_pages) > self.auxiliary_capacity):
            return None
        reservation = SparseAdmission(request_id, generation, host_pages, gpu_pages,
                                      self.auxiliary_bytes(host_pages))
        self.active[request_id] = reservation
        self.auxiliary_reserved += reservation.auxiliary_bytes
        self.host_reserved += host_pages
        self.gpu_reserved += gpu_pages
        return reservation

    def release(self, request_id: str, generation: int) -> SparseAdmission:
        reservation = self.active.get(request_id)
        if reservation is None or reservation.generation != generation:
            raise RuntimeError("release has no matching live Sparse generation")
        del self.active[request_id]
        self.auxiliary_reserved -= reservation.auxiliary_bytes
        self.host_reserved -= reservation.host_pages
        self.gpu_reserved -= reservation.gpu_pages
        return reservation

    def allows_retraction(self, request_id: str, generation: int) -> bool:
        reservation = self.active.get(request_id)
        if reservation is None:
            return True
        if reservation.generation != generation:
            raise RuntimeError("retraction refers to a stale Sparse generation")
        return False
