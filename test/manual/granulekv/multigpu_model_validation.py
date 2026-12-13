"""Bounded diagnostics only; never enabled by the product factory."""
def install():
    verify_vectors()
    import torch
    from multigpu_numeric_reference import logical_reference, high_precision_metrics, native_reference
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession

    original = SparseSession.finish_layer
    def checked(self, prepared, output):
        result = original(self, prepared, output)
        # First/middle/last layers at restore and first Decode only.
        # This is a correctness run, never a performance benchmark.
        if prepared.layer not in (0, self.state.layers//2, self.state.layers-1) or self.state.step not in (1, 2):
            return result
        view = result.view
        k, v = self.pool.get_kv_buffer(prepared.layer)
        indices = [p*16+i for p in view.physical_pages for i in range(16)]
        count = (len(view.physical_pages)-1)*16+view.last_page_len
        selection = prepared.selection
        positions = torch.tensor([p*16+i for p in selection.attention for i in range(16)][:count], device=k.device)
        qpositions = torch.arange(selection.history_tokens,
            selection.history_tokens+selection.query_tokens,device=k.device)
        logical_k, logical_v = k[indices[:count]], v[indices[:count]]
        expected = logical_reference(prepared.query, logical_k, logical_v,
                                     positions, qpositions, prepared.scale)
        if not torch.equal(result.output, expected):
            import os
            from pathlib import Path
            rank=self.resources.manager.tp_context.rank
            torch.save(dict(query=prepared.query.detach().cpu(),
                k=k[indices[:count]].cpu(),v=v[indices[:count]].cpu(),
                actual=result.output.detach().cpu(),expected=expected.cpu(),
                positions=positions.cpu(),qpositions=qpositions.cpu(),scale=prepared.scale,
                step=self.state.step,layer=prepared.layer),
                Path(os.environ['GRANULEKV_TP_GATE_RUN'])/f'numeric-rank-{rank}.pt')
        torch.testing.assert_close(result.output,expected,atol=0,rtol=0)
        native = native_reference(prepared.query, logical_k, logical_v, prepared.scale)
        try:
            metrics = high_precision_metrics(result.output, prepared.query, logical_k, logical_v,
                                             positions, qpositions, prepared.scale, native_output=native)
        except AssertionError:
            import os
            from pathlib import Path
            rank = self.resources.manager.tp_context.rank
            torch.save(dict(query=prepared.query.cpu(), k=logical_k.cpu(), v=logical_v.cpu(),
                actual=result.output.cpu(), native=native.cpu(), positions=positions.cpu(),
                qpositions=qpositions.cpu(), scale=prepared.scale, step=self.state.step, layer=prepared.layer),
                Path(os.environ['GRANULEKV_TP_GATE_RUN']) / f'fp64-failure-rank-{rank}.pt')
            raise
        import json, os
        from pathlib import Path
        rank = self.resources.manager.tp_context.rank
        with (Path(os.environ['GRANULEKV_TP_GATE_RUN']) / f'numeric-metrics-rank-{rank}.jsonl').open('a') as report:
            report.write(json.dumps(dict(layer=prepared.layer, step=self.state.step,
                query_tokens=len(prepared.query), kv_tokens=count,
                criterion='logical_ragged_same_partition_bit_identity_and_fp64_bf16_roundoff_bound',
                **metrics)) + '\n')
        self.counters['oracle_native_bf16_layers'] += 1
        return result
    SparseSession.finish_layer = checked


def lifecycle(engine, control, ids, count):
    control('cold')
    before = control('status')
    prompt = ids[:count]
    different = prompt[:-1] + [(prompt[-1]+1)%151000]
    if count > 32768:
        try:
            engine.generate(input_ids=different,
                sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True))
        except ValueError as exc:
            assert 'matching SSD prefix' in str(exc)
            generated = dict(rejected=str(exc))
        else:
            raise AssertionError('unsafe DCA fork was restored')
    else:
        generated = engine.generate(input_ids=[prompt,different],
            sampling_params=dict(temperature=0,max_new_tokens=32,ignore_eos=True))
    after = control('status')
    for a,b in zip(before['ranks'],after['ranks']):
        if count > 32768:
            assert a['io'] == b['io'] and a['gpu_free'] == b['gpu_free'] and a['host_free'] == b['host_free']
            continue
        assert b['stats']['released']-a['stats']['released']==2
        assert b['tail_writeback'].get('deduplicated_pages',0)==a['tail_writeback'].get('deduplicated_pages',0)
        assert b['stats'].get('oracle_native_bf16_layers',0)>a['stats'].get('oracle_native_bf16_layers',0)
    if after['overlap']:
        control('cold')
        start = control('status')
        pair = engine.generate(input_ids=[prompt, prompt], sampling_params=[
            dict(temperature=0, max_new_tokens=n, ignore_eos=True) for n in (16, 17)])
        assert [len(r['output_ids']) for r in pair] == [16, 17]
        assert pair[0]['output_ids'] == pair[1]['output_ids'][:16]
        for a, b in zip(start['ranks'], control('status')['ranks']):
            assert b['stats']['released'] - a['stats']['released'] == 2
            # Both requests recompute the final prompt page. Only the longer
            # request has 16 confirmed Decode inputs, despite lookahead.
            assert b['tail_writeback']['full_pages_checked'] - a['tail_writeback']['full_pages_checked'] == 3
    # Use SGLang's original streaming request cancellation. No process signals.
    control('cold')
    cancelled=[]
    stream=engine.generate(input_ids=prompt,rid='tp2-cancel-check',stream=True,
        sampling_params=dict(temperature=0,max_new_tokens=128,ignore_eos=True))
    for item in stream:
        cancelled.append(item)
        if len(cancelled)==1:
            engine.tokenizer_manager.abort_request('tp2-cancel-check')
    cancel_status=control('status')
    assert cancelled and cancelled[-1]['meta_info']['completion_tokens']<128
    cold=control('cold')
    assert all(r['gpu_free']==r['gpu_size'] and r['host_free']==r['host_size'] for r in cold['ranks'])
    # A missing long suffix must reject before any lease/SSD submission.
    before=control('status')
    try:
        engine.generate(input_ids=prompt+[41]*1056,
            sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True))
    except ValueError as error:
        # SGLang exposes status400 through Engine.generate as ValueError.
        assert ('matching SSD prefix' if count > 32768 else '1024-token Extend') in str(error)
        rejected = dict(type='abort', message=str(error))
    else:
        raise AssertionError('oversized restore suffix was accepted')
    after_reject=control('status')
    for a,b in zip(before['ranks'],after_reject['ranks']):
        assert a['io']==b['io'] and a['gpu_free']==b['gpu_free'] and a['host_free']==b['host_free']
    return dict(status='PASS',different_final_token=generated,before=before,
                after_different=after,cancelled=cancelled[-1],cancel_status=cancel_status,
                released=cold,rejected=rejected,after_reject=after_reject)


def verify_vectors():
    """Diagnostic only. Expand every multi-segment request against legacy layout."""
    import numpy as np
    from sglang.srt.mem_cache.storage.granulekv.multigpu import readv
    from sglang.srt.mem_cache.storage.granulekv.sparse_io import read_descriptors

    original = readv.plan

    def checked(gpu, host, reads, slots, base, capacity, limit):
        result = original(gpu, host, reads, slots, base, capacity, limit)
        legacy = read_descriptors(gpu, host, reads, slots, base)
        v = result.vector
        expected = sorted(zip(legacy["ssd_byte_offsets"], legacy["region_ids"],
                              legacy["region_offsets"], legacy["lengths"], strict=True))
        actual = sorted(zip(v.expand(), v.ids, v.offsets,
                            np.full(len(v.ids), 16384), strict=True))
        if actual != expected:
            raise AssertionError("vector and logical KV destinations disagree")
        return result

    readv.plan = checked


def install_demand_probe():
    """Only in the explicit diagnostic harness, omit page 0 from the first window.

    Page 0 always participates in Attention. Neither destination is prefetched,
    so the normal demand path must acquire and complete the four missing pairs.
    """
    import os
    from dataclasses import replace
    from pathlib import Path
    from sglang.srt.mem_cache.storage.granulekv import sparse_mix_policy
    from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime

    marker = Path(os.environ["GRANULEKV_TP_GATE_RUN"]) / "omit-first-page"
    original = sparse_mix_policy.plan_window
    read = GranuleKVRuntime.read_sparse_async

    def omit(*args, **kwargs):
        plan = original(*args, **kwargs)
        if plan.start == 0 and marker.exists():
            return replace(plan, gpu_pages=tuple(p for p in plan.gpu_pages if p != 0),
                           cpu_pages=tuple(p for p in plan.cpu_pages if p != 0))
        return plan

    def observe(self, rid, reads, ready, *, speculative=False):
        if not speculative:
            self.stats["diagnostic_demand_pages"] = (
                self.stats.get("diagnostic_demand_pages", 0) + len(reads))
        return read(self, rid, reads, ready, speculative=speculative)

    sparse_mix_policy.plan_window = omit
    GranuleKVRuntime.read_sparse_async = observe


def demand_probe(engine, control, ids, directory, reference):
    before = control("cold")
    marker = directory / "omit-first-page"
    marker.touch(exist_ok=False)
    try:
        actual = engine.generate(input_ids=ids,
            sampling_params=dict(temperature=0, max_new_tokens=len(reference), ignore_eos=True))
        after = control("status")
    finally:
        marker.unlink()
    assert actual["output_ids"] == reference
    for a,b in zip(before["ranks"], after["ranks"], strict=True):
        io = {k:v-a["io"].get(k,0) for k,v in b["io"].items()}
        assert io["diagnostic_demand_pages"] == 4
        assert io["readv_segments"] == (len(ids)//16-1)*48*2
        assert b["stats"]["released"] - a["stats"]["released"] == 1
    return dict(missing_pages=4, outputs=actual["output_ids"], after=after)
