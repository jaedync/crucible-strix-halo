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


def wire_prompt(ids, auto):
    if not auto:
        return ids
    if not ids or type(ids[0]) is not int or ids[0] != 1:
        raise ValueError('Expected a leading BOS before automatic insertion')
    return ids[1:]


def logprobs(reply):
    lp = reply['choices'][0]['logprobs']
    if not isinstance(lp, dict) or not ('content' in lp or 'top_logprobs' in lp):
        raise ValueError('Expected a logprobs object')
    return lp


def request(api, ids, vocab, expected_cached, *, auto=False, width=20):
    prompt = wire_prompt(ids, auto)
    reply = api.post('completions', {'prompt': prompt, 'temperature': 0, 'max_tokens': 1,
                                     'spec': 0, 'logprobs': True, 'top_logprobs': width})
    usage = reply['usage']
    cached = client.cached(usage)
    if vocab is None and (type(usage['prompt_tokens']) is not int or type(usage.get('completion_tokens')) is not int
                          or usage['completion_tokens'] != 1):
        raise ValueError('Expected integer usage and one generated token')
    if usage['prompt_tokens'] != len(ids) or type(cached) is not int or cached != expected_cached:
        raise ValueError('Cache mismatch. Use one stream, a fresh cache and the documented cache size')
    step, = logprobs(reply)['content']
    return token_id(step['token_id']), distribution(step['top_logprobs'], vocab, width if vocab is None else None)


def reverse_vocab(vocab):
    result = {}
    for i, word in vocab.items():
        result[word] = None if word in result else i
    return result


def lookup(word, reverse):
    if not isinstance(word, str) or not word:
        raise ValueError('Expected a token string')
    if word.startswith('token_id:') and word[9:].isdigit():
        return token_id(int(word[9:]))
    return token_id(reverse.get(word))


def resolve(entry, reverse):
    if not isinstance(entry, dict) or not entry.keys() & {'token_id', 'id', 'token'}:
        raise ValueError('Expected a token object')
    for key in ('token_id', 'id'):
        if entry.get(key) is not None:
            return token_id(entry[key])
    return lookup(entry['token'], reverse)


def rival_pair(api, ids, reverse, *, auto, width):
    # A single two-token completion avoids assuming a rival supports cache replay.
    prompt = wire_prompt(ids, auto)
    reply = api.post('completions', {'prompt': prompt, 'temperature': 0, 'max_tokens': 2,
                                     'logprobs': width, 'cache_prompt': False})
    usage = reply['usage']
    cached = client.cached(usage)
    timings = reply.get('timings')
    if cached is None and isinstance(timings, dict):
        cached = timings.get('cache_n')
    if (type(usage['prompt_tokens']) is not int or usage['prompt_tokens'] != len(ids)
            or type(cached) is not int or cached != 0 or type(usage['completion_tokens']) is not int
            or usage['completion_tokens'] != 2):
        raise ValueError('Expected a cold, BOS-aligned two-token completion')
    lp = logprobs(reply)
    if lp.get('content'):
        first, second = lp['content']
        if not all(isinstance(step, dict) for step in (first, second)):
            raise ValueError('Expected two token objects')
        y0 = resolve(first, reverse)
        steps = [step['top_logprobs'] for step in (first, second)]
    else:
        first, second = lp['top_logprobs']
        if not all(isinstance(d, dict) for d in (first, second)):
            raise ValueError('Expected two top_logprobs objects')
        y0 = lookup(lp['tokens'][0], reverse)
        steps = [[{'token': k, 'logprob': v} for k, v in d.items()] for d in (first, second)]
    tables = [distribution([{'token_id': resolve(e, reverse), 'logprob': e['logprob']} for e in step],
                           None, width) for step in steps]
    return y0, *tables
