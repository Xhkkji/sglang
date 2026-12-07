"""Real Engine request lifecycle checks, after a committed SSD populate."""
import json


def run(engine, control, ids, directory, second_ids):
    prompts = [ids, ids[:-1], ids+[ids[-1]], ids[:-2]]
    lengths = [17, 18, 19, 20]
    reference = []
    for prompt, length in zip(prompts, lengths):
        control('cold')
        out = engine.generate(input_ids=prompt, sampling_params=dict(
            temperature=0, max_new_tokens=length, ignore_eos=True))
        reference.append(out['output_ids'])
        control('status')
    control('cold')
    before = control('status')
    outputs = engine.generate(input_ids=prompts, sampling_params=[dict(
        temperature=0, max_new_tokens=n, ignore_eos=True) for n in lengths])
    report = control('status')
    assert [o['output_ids'] for o in outputs] == reference
    assert report['stats']['released']-before['stats']['released'] == 4
    assert report['stats'].get('attention_batch_size_4',0)-before['stats'].get('attention_batch_size_4',0) > 0

    control('cold')
    before_cancel = control('status')
    final = {}
    cancelled = False
    for item in engine.generate(input_ids=[ids,ids[:-1]],
            rid=['mix-cancel-owner','mix-surviving-owner'],
            sampling_params=[dict(temperature=0,max_new_tokens=24,ignore_eos=True),
                             dict(temperature=0,max_new_tokens=18,ignore_eos=True)],stream=True):
        index = item.get('index',0)
        if index == 0 and len(item['output_ids']) >= 2 and not cancelled:
            engine.tokenizer_manager.abort_request('mix-cancel-owner')
            cancelled = True
        if item['meta_info'].get('finish_reason') is not None:
            final[index] = item
    after_cancel = control('status')
    assert cancelled and final[0]['meta_info']['finish_reason']['type'] == 'abort'
    assert final[1]['output_ids'] == reference[1]
    assert after_cancel['stats']['released']-before_cancel['stats']['released'] == 2
    assert after_cancel['layer_completion']['pending'] == 0
    # A fresh restore after cancellation must still find the shared SSD history.
    control('cold')
    fresh = engine.generate(input_ids=ids[:-1],sampling_params=dict(
        temperature=0,max_new_tokens=18,ignore_eos=True))
    assert fresh['output_ids'] == reference[1]
    # Two different immutable histories, each shared by two concurrent owners.
    control('cold')
    control('populate')
    engine.generate(input_ids=second_ids, sampling_params=dict(
        temperature=0,max_new_tokens=1,ignore_eos=True))
    assert control('status')['catalog']['prefixes'] == 2
    control('cold')
    second = engine.generate(input_ids=second_ids,sampling_params=dict(
        temperature=0,max_new_tokens=17,ignore_eos=True))
    control('status')
    control('cold')
    before_distinct = control('status')
    distinct = engine.generate(input_ids=[ids,second_ids,ids,second_ids],sampling_params=dict(
        temperature=0,max_new_tokens=17,ignore_eos=True))
    after_distinct = control('status')
    assert [o['output_ids'] for o in distinct] == [reference[0],second['output_ids']]*2
    assert after_distinct['stats']['released']-before_distinct['stats']['released'] == 4
    assert after_distinct['stats']['attention_batch_size_4']-before_distinct['stats'].get('attention_batch_size_4',0) > 0
    result = dict(status='PASS_PENDING_CLOSE',ragged_outputs=outputs,
                  ragged_report=report,cancel_outputs=final,cancel_report=after_cancel,
                  distinct_outputs=distinct,distinct_report=after_distinct,
                  final_report=control('status'))
    (directory/'lifecycle.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
