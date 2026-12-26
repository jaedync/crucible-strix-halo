"""Token-array transport for paired Crucible and two-step OpenAI completions."""
import math

if __package__:
    from . import client
else:
    import client


def probe(api):
    # Keep the probe disjoint from every measured prefix.
    ids = [12345, 23456, 34567]
    reply = api.post('completions', {'prompt': ids, 'temperature': 0, 'max_tokens': 1})
    count = reply['usage']['prompt_tokens']
    if type(count) is not int or count not in (len(ids), len(ids) + 1):
        raise ValueError('Unexpected BOS probe token count')
    return count == len(ids) + 1


def check_dist(dist, width=None):
    if width is None:
        valid = 10 <= len(dist) <= 20
    else:
        valid = type(width) is int and 1 <= width <= 200 and len(dist) == width
    if not valid or any(type(v) not in (float, int) or not math.isfinite(v) or v > 0 for v in dist.values()):
        raise ValueError('Check the requested width and finite log probabilities')
    if sum(map(math.exp, dist.values())) > 1.0001:
        raise ValueError('Top probability mass exceeds one')


def token_id(value):
    if type(value) is not int or not 0 <= value < 262144:
        raise ValueError('Expected a Tekken token ID')
    return value


def distribution(entries, vocab, width=None):
    raw = {token_id(e['token_id']): e['logprob'] for e in entries}
    if len(raw) != len(entries):
        raise ValueError('Duplicate token ID')
    check_dist(raw, width)
    if vocab is None:
        return {str(i): v for i, v in raw.items()}
    # Historical v2 files use the largest value for each decoded string.
    dist = {}
    for i, value in raw.items():
        word = vocab[i]
        dist[word] = max(value, dist.get(word, value))
    check_dist(dist)
    return dist


def request(api, ids, vocab, expected_cached, *, auto=False, width=20):
    reply = api.post('completions', {'prompt': ids[int(auto):], 'temperature': 0, 'max_tokens': 1,
                                     'spec': 0, 'logprobs': True, 'top_logprobs': width})
    usage = reply['usage']
    cached = client.cached(usage)
    if vocab is None and (type(usage['prompt_tokens']) is not int or type(usage.get('completion_tokens')) is not int
                          or usage['completion_tokens'] != 1):
        raise ValueError('Expected integer usage and one generated token')
    if usage['prompt_tokens'] != len(ids) or type(cached) is not int or cached != expected_cached:
        raise ValueError('Cache mismatch. Use one stream, a fresh cache and the documented cache size')
    step, = reply['choices'][0]['logprobs']['content']
    return token_id(step['token_id']), distribution(step['top_logprobs'], vocab, width if vocab is None else None)


def reverse_vocab(vocab):
    result = {}
    for i, word in vocab.items():
        result[word] = None if word in result else i
    return result


def lookup(word, reverse):
    if word.startswith('token_id:') and word[9:].isdigit():
        return token_id(int(word[9:]))
    return token_id(reverse.get(word))


def resolve(entry, reverse):
    for key in ('token_id', 'id'):
        if entry.get(key) is not None:
            return token_id(entry[key])
    return lookup(entry['token'], reverse)


def rival_pair(api, ids, reverse, *, auto, width):
    # A single two-token completion avoids assuming a rival supports cache replay.
    reply = api.post('completions', {'prompt': ids[int(auto):], 'temperature': 0, 'max_tokens': 2,
                                     'logprobs': width, 'cache_prompt': False})
    usage = reply['usage']
    cached = client.cached(usage)
    if cached is None:
        cached = reply.get('timings', {}).get('cache_n')
    if (type(usage['prompt_tokens']) is not int or usage['prompt_tokens'] != len(ids)
            or type(cached) is not int or cached != 0 or type(usage['completion_tokens']) is not int
            or usage['completion_tokens'] != 2):
        raise ValueError('Expected a cold, BOS-aligned two-token completion')
    lp = reply['choices'][0]['logprobs']
    if lp.get('content'):
        first, second = lp['content']
        y0 = resolve(first, reverse)
        steps = [step['top_logprobs'] for step in (first, second)]
    else:
        first, second = lp['top_logprobs']
        y0 = lookup(lp['tokens'][0], reverse)
        steps = [[{'token': k, 'logprob': v} for k, v in d.items()] for d in (first, second)]
    tables = [distribution([{'token_id': resolve(e, reverse), 'logprob': e['logprob']} for e in step],
                           None, width) for step in steps]
    return y0, *tables
