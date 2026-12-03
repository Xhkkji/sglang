"""Per-request eager Sparse contract, composed by the batch dispatcher.

The engine supplies a step and a layer plan. Policy/metadata, pool ownership
and I/O stay outside the backend. No native req_to_token or out_cache_loc is
read, initialized or written here. Strata may later schedule the same plans.
"""

from dataclasses import dataclass

from sglang.srt.layers.attention.base_attn_backend import AttentionBackend


@dataclass(frozen=True)
class SparseLayerPlan:
    selection: object
    page_keys: dict


class GranuleKVSparseBackend(AttentionBackend):
    def __init__(self, executor, request, plan_layer):
        self.executor = executor
        self.request = request
        self.plan_layer = plan_layer
        self.token_to_kv_pool = executor.pool
        self.req_to_token_pool = None
        self.prepared = None
        self.last_execution = None

    def init_forward_metadata(self, forward_batch):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        self.prepared = None
        mode = forward_batch.forward_mode
        if (forward_batch.batch_size != 1 or self.request.cancelled
                or self.request.query_tokens is None
                or mode not in (ForwardMode.DECODE, ForwardMode.EXTEND)):
            raise ValueError("Sparse prototype requires one active eager Extend/Decode request")
        if mode.is_decode() and self.request.query_tokens != 1:
            raise ValueError("Decode requires one query token")
        self.prepared = (forward_batch, self.request.owner, self.request.step)

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        raise NotImplementedError("Sparse prototype requires eager metadata initialization")

    def layer_inputs(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        from sglang.srt.layers.radix_attention import AttentionType

        if (self.prepared is None or self.prepared[0] is not forward_batch
                or self.prepared[1:] != (self.request.owner, self.request.step)
                or self.request.query_tokens is None or self.request.cancelled):
            raise RuntimeError("Sparse forward has no matching prepared request step")
        if (kwargs or not save_kv_cache or k is None or v is None
                or layer.is_cross_attention or layer.sliding_window_size != -1
                or layer.logit_cap != 0 or layer.pos_encoding_mode != "NONE"
                or layer.attn_type != AttentionType.DECODER or layer.use_irope
                or layer.k_scale is not None or layer.v_scale is not None
                or layer.qk_head_dim != layer.v_head_dim
                or layer.tp_k_head_num != layer.tp_v_head_num):
            raise ValueError("Sparse prototype only supports ordinary unscaled GQA with pre-applied RoPE")
        if (not 0 <= layer.layer_id < self.request.layers
                or layer.layer_id in self.request.completed):
            raise RuntimeError("Sparse layer is invalid or already completed")
        count = self.request.query_tokens
        query = q.reshape(count, layer.tp_q_head_num, layer.qk_head_dim)
        new_k = k.reshape(count, layer.tp_k_head_num, layer.qk_head_dim)
        new_v = v.reshape(count, layer.tp_v_head_num, layer.v_head_dim)
        plan = self.plan_layer(layer.layer_id, query)
        return plan, query, new_k, new_v

    def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        plan, query, new_k, new_v = self.layer_inputs(
            q, k, v, layer, forward_batch, save_kv_cache=save_kv_cache, **kwargs)
        count = len(query)
        result = self.executor.run_layer(
            self.request, layer.layer_id, plan.selection, plan.page_keys,
            query, new_k, new_v, scale=layer.scaling, rid=self.request.owner.request,
        )
        self.last_execution = result
        return result.output.reshape(count, layer.tp_q_head_num * layer.v_head_dim)
