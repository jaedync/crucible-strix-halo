# /// script
# dependencies = ["tokenizers==0.23.3", "tiktoken==0.14.0"]
# ///
"""Create disjoint synthetic calibration and evaluation prompts for both C ABI drivers."""
import base64
import json
from pathlib import Path

from tokenizers import Tokenizer
import tiktoken


CALIBRATION = [
    'Implement an LRU cache in Python. Include four example calls and a test.',
    'Describe an eclipse from the perspective of a sailor on a small boat.',
    'Return a JSON array of twelve fictional weather stations with hourly temperatures.',
    'Explain the chain rule. Give three examples with mixed products and powers.',
    'Schreibe eine Anleitung für einen Papierflieger mit zehn Schritten.',
    'Write SQL for a small library catalog. Include joins and sample inserts.',
    '请用中文写一篇关于秋天的故事。',
    'List the first 30 triangular numbers. Show how to compute each one.',
    'Write a dialogue in which a bicycle mechanic explains a flat tire.',
    'Give a list of camping supplies with categories, weights and quantities.',
    'Write a Rust parser for CSV records with quoted fields and escapes.',
    'Напиши рассказ о лодке в озере и о ветре.',
]
EVALUATION = [
    'Write a complete Python implementation of heap sort, then explain its complexity.',
    'What are the main differences between a lake and a river? Give six examples.',
    'Prove the sum of the first n odd integers is n squared by induction.',
    'Return JSON for a train timetable with ten routes, stations and arrival times.',
    '日本語で、冬の朝に森を歩く物語を書いてください。',
    'Объясни, как устроена радуга. Приведи примеры.',
]


def main():
    q = Tokenizer.from_file('tokenizer.json')
    t = json.loads(Path('tekken.json').read_text())
    offset = t['config']['default_num_special_tokens']
    ranks = {base64.b64decode(i['token_bytes']): i['rank'] for i in t['vocab']}
    nano = tiktoken.Encoding('tekken', pat_str=t['config']['pattern'], mergeable_ranks=ranks, special_tokens={})
    # Tekken v15 low-effort system prefix from tests/nemochonk/test_rollback.cc.
    system = [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3]
    for name, prompts in [('cal', CALIBRATION), ('eval', EVALUATION)]:
        with Path('nano.' + name).open('w') as m, Path('exl3.' + name).open('w') as e:
            for prompt in prompts:
                ids = [i + offset for i in nano.encode_ordinary(prompt)]
                print(*system, *ids, 4, file=m)
                print(248045, 846, 198, *q.encode(prompt, add_special_tokens=False).ids, 248046, 198,
                      248045, 74455, 198, 248068, 271, 248069, 271, file=e)


if __name__ == '__main__':
    main()
