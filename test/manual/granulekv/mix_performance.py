"""Frozen-input service timing, separate from the production Mix policy.

Engine streams are cumulative (incremental_streaming_output=False). Timing
includes the idle-only scheduler status RPC, which drains writes and transfers.
"""
import json
import signal
import time


HOST_PAGES = 8200
BYTES_PER_TOKEN = 57344  # Qwen2.5-7B, 28 layers, FP16 KV
# Native HiCache rounds floor(tokens / page16) + 1; choose the interval midpoint.
HOST_GB = (HOST_PAGES * 16 - 8) * BYTES_PER_TOKEN / 1e9


def measure(engine, control, ids, batch, output_tokens, *, clock=time.perf_counter, prompts=None):
    """No policy changes; collect streamed outputs and then wait for real drain."""
    requests = [ids] * batch if prompts is None else prompts
    assert len(requests) == batch
    outputs = [None] * batch
    lengths = [0] * batch
    ttft = [None] * batch
    finished = [None] * batch
    timestamps = [[] for _ in range(batch)]
    start = last_progress = clock()

    def watchdog(signum, frame):
        now = clock()
        remaining = min(1800 - (now - start), 120 - (now - last_progress))
        if remaining <= 0:
            raise TimeoutError('Mix service exceeded 1800s total or 120s without output progress')
        signal.setitimer(signal.ITIMER_REAL, remaining)

    old_alarm = signal.signal(signal.SIGALRM, watchdog)
    signal.setitimer(signal.ITIMER_REAL, 120)
    try:
        for item in engine.generate(input_ids=requests[0] if batch == 1 else requests,
                sampling_params=dict(temperature=0, max_new_tokens=output_tokens, ignore_eos=True),
                stream=True):
            index = item.get('index', 0)
            if not 0 <= index < batch:
                raise RuntimeError('unexpected stream request index')
            tokens = item['output_ids']
            if len(tokens) < lengths[index]:
                raise RuntimeError('expected cumulative streaming output')
            now = clock()
            if len(tokens) > lengths[index]:
                last_progress = now
                ttft[index] = ttft[index] if ttft[index] is not None else now - start
                timestamps[index].append([now - start, len(tokens)])
                lengths[index] = len(tokens)
            # Copy cumulative tokens: intermediate Engine buffers may be reused.
            outputs[index] = dict(item, output_ids=list(tokens))
            if item['meta_info'].get('finish_reason') is not None:
                finished[index] = now - start
        report = control('status')
        end = clock()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_alarm)
    assert all(v is not None for v in finished), 'missing final streamed response'
    assert lengths == [output_tokens] * batch, (
        f'actual output lengths {lengths}, expected {output_tokens}; '
        f'finish reasons {[v["meta_info"].get("finish_reason") for v in outputs]}')
    assert all(v['meta_info']['completion_tokens'] == output_tokens for v in outputs)
    return dict(batch=batch, outputs=outputs, report=report,
        service_with_drain_seconds=end-start, ttft_seconds=ttft,
        output_finished_seconds=finished, token_timestamps_seconds=timestamps,
        after_last_output_seconds=end-start-max(finished),
        output_tokens_per_second=sum(lengths)/(end-start))


def validate_sample(sample, before, *, batch, output_tokens, cache,
                    host_pages=HOST_PAGES, gpu_pages=2135):
    after = sample['report']
    delta = {name: value - before['stats'].get(name, 0)
             for name, value in after['stats'].items()}
    steps = output_tokens + int(after.get('overlap', False))
    assert delta.get('discarded_lookahead_request_steps', 0) == (steps-output_tokens)*batch
    assert delta.get('attention_batch_calls') == steps * 28
    assert delta.get('attention_batch_requests') == steps * 28 * batch
    assert delta.get('attention_multi_request_calls', 0) == (steps*28 if batch > 1 else 0)
    assert delta.get('released') == batch
    assert after['sparse_reserved_gpu_tokens'] == gpu_pages * 16
    assert after['host_size'] == host_pages * 16
    assert not any(delta.get(k, 0) for k in ('oracle_attention_layers', 'oracle_ssd_pages'))
    if cache in ('hot', 'retained'):
        assert all(delta.get(k, 0) == 0 for k in ('mixed_ssd_gpu_pages', 'mixed_ssd_cpu_pages'))
        if cache == 'hot':
            assert delta.get('mixed_h2d_pages', 0) > 0
    else:
        assert before['host_free'] == before['host_size']
        assert before['gpu_free'] == before['gpu_size']
        assert delta.get('mixed_ssd_gpu_pages', 0) > 0
        assert delta.get('mixed_ssd_cpu_pages', 0) > 0
    sample.update(cache=cache, stats_delta=delta, initial=before)


def run(engine, control, ids, directory, *, batches=(1, 2), output_tokens=512,
        host_pages=HOST_PAGES, gpu_pages=2135):
    assert len(ids) in (32768, 65536, 131072)
    records = []
    path = directory / 'performance-progress.json'
    def save(status, **extra):
        path.write_text(json.dumps(dict(status=status, samples=records, **extra), indent=2)+'\n')

    method = dict(boundary='submission through streamed outputs, writeback and idle/drain RPC',
        repeats=1, profiler=False, numeric_oracle=False, strict_memory_checks=True,
        cold='clear GPU and CPU; retain committed SSD prefix',
        hot='preceding same-count full512 cold sample is warmup; retain CPU; clear GPU',
        warmup='untimed B2 output2 before all samples; cold reset before each cold sample',
        host_pages=host_pages, gpu_pages_per_layer=gpu_pages,
        output_tokens=output_tokens, service_timeout_seconds=1800, no_progress_seconds=120,
        stream='Engine cumulative, interval1; includes frontend overhead, not HTTP/network',
        comparison='single-run A40 system measurement; not a cross-GPU algorithm speedup')
    try:
        control('cold')
        warmup = measure(engine, control, ids, 2, 2)
        assert warmup['report']['host_size'] == host_pages * 16
        reference = None
        for batch in batches:
            for cache in ('cold', 'hot'):
                before = control(cache)
                save('RUNNING', current=dict(batch=batch, cache=cache))
                sample = measure(engine, control, ids, batch, output_tokens)
                records.append(sample)
                validate_sample(sample, before, batch=batch, output_tokens=output_tokens, cache=cache,
                                host_pages=host_pages, gpu_pages=gpu_pages)
                actual = [item['output_ids'] for item in sample['outputs']]
                if reference is None:
                    reference = actual[0]
                assert all(tokens == reference for tokens in actual), 'B1/B2 cold/hot full512 mismatch'
                save('SAMPLE_PASS')
        save('TIMING_PASS_PENDING_CLOSE')
        return dict(method=method, samples=records)
    except BaseException as error:
        save('FAIL', error=repr(error))
        raise
