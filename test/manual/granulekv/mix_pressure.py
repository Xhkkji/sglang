"""Real-document B1/B2 capacity pressure; diagnostic, never performance data."""
import hashlib
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
PERFORMANCE = runpy.run_path(str(HERE/'mix_performance.py'))
MEASURE = PERFORMANCE['measure']
PRESSURE = runpy.run_path(str(HERE/'sparse_pressure_validation.py'))
SECOND_HASH = '17fd9c227d0ea87a5c5723baa82560675f6f268eeb026596eef770dcd8bfe708'


def input_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def validate_case(sample, before, batch, output, validate):
    report = sample['report']
    delta = {k: v-before['stats'].get(k, 0) for k, v in report['stats'].items()}
    steps = output + int(report.get('overlap', False))
    assert delta.get('discarded_lookahead_request_steps', 0) == (steps-output)*batch
    assert delta.get('attention_batch_calls') == steps*28
    assert delta.get('attention_batch_requests') == steps*28*batch
    assert delta.get('attention_multi_request_calls', 0) == (steps*28 if batch == 2 else 0)
    assert delta.get('released') == batch
    assert report['sparse_reserved_gpu_tokens'] == (965 if batch == 1 else 1930)*16
    assert report['host_size'] == PERFORMANCE['HOST_PAGES']*16
    if validate:
        assert delta.get('oracle_attention_layers') == steps*28*batch
        assert delta.get('oracle_ssd_pages', 0) > 0
    else:
        assert not any(delta.get(k, 0) for k in ('oracle_attention_layers', 'oracle_ssd_pages'))
    if sample['cache'] == 'hot':
        assert all(delta.get(k, 0) == 0 for k in ('mixed_ssd_gpu_pages', 'mixed_ssd_cpu_pages'))
        assert delta.get('mixed_h2d_pages', 0) > 0
    else:
        assert before['gpu_free'] == before['gpu_size']
        assert before['host_free'] == before['host_size']
        assert delta.get('mixed_ssd_gpu_pages', 0) > 0
        assert delta.get('mixed_ssd_cpu_pages', 0) > 0
    sample['stats_delta'] = delta


def run(engine, control, ids, rows, directory, output, validate):
    second = next(r['input_ids'] for r in rows if r.get('token_sha256') == SECOND_HASH)
    assert len(second) == len(ids) == 32768 and input_digest(second) == SECOND_HASH
    assert second[:16] != ids[:16], 'B2 pressure needs distinct historical identities'
    prompts = [ids, second]
    result = dict(status='RUNNING', performance_eligible=False, samples=[],
        input_sha256=list(map(input_digest, prompts)), output_tokens=output,
        method='real SSD; B1 965 pages, distinct-document B2 1930 pages; unchanged admission/selector')
    def save():
        (directory/'pressure-progress.json').write_text(json.dumps(result, indent=2)+'\n')
    try:
        # First body was already populated/verified by the common runner.
        # Clear native KV without dropping its committed SSD catalog, then add
        # a genuinely different existing body, not repeated/synthetic token IDs.
        control('cold')
        control('populate')
        engine.generate(input_ids=second, sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True))
        populated = control('status')
        assert populated['sparse_reserved_gpu_tokens'] == 0
        assert populated['catalog']['prefixes'] == 2
        assert populated['catalog']['retained_kv_payload_bytes'] == 0
        control('cold')
        verified = control('verify')
        assert verified['catalog']['prefixes'] == 2 and verified['verified_pages'] == 4096
        result['verified'] = verified
        references = []
        for batch, indices in ((1, [0]), (1, [1]), (2, [0, 1])):
            for cache in ('cold', 'hot'):
                before = control('pressure_b1' if batch == 1 else 'pressure_b2') if cache == 'cold' else control('hot')
                result['current'] = dict(batch=batch, prompts=indices, cache=cache)
                save()
                selected = [prompts[i] for i in indices]
                class Inputs:
                    def generate(self, **kwargs):
                        kwargs['input_ids'] = selected[0] if batch == 1 else selected
                        return engine.generate(**kwargs)
                sample = MEASURE(Inputs(), control, ids, batch, output)
                sample.update(cache=cache, prompts=indices, diagnostic=True, performance_eligible=False)
                result['samples'].append(sample)
                validate_case(sample, before, batch, output, validate)
                actual = [v['output_ids'] for v in sample['outputs']]
                if batch == 1 and cache == 'cold':
                    references.append(actual[0])
                assert actual == [references[i] for i in indices], 'pressure cold/hot B1/B2 output mismatch'
                if 0 in indices:
                    accepted = json.loads((directory.parent/
                        'mix_formal_32k_512_20261204/result.json').read_text())
                    baseline = accepted['cases'][0]['performance']['samples'][0]['outputs'][0]['output_ids']
                    assert actual[indices.index(0)] == baseline[:output], 'pressure differs from accepted 2135-page output'
                # Persist numerical/lifecycle results even if coverage is weak;
                # evaluate every workload before choosing the next diagnostic.
                save()
        for sample in result['samples']:
            PRESSURE['require_coverage'](sample['report']['pressure'], output)
        result['status'] = 'PASS_PENDING_CLOSE'
        save()
        return result
    except BaseException as error:
        result.update(status='FAIL', error=repr(error))
        save()
        raise
