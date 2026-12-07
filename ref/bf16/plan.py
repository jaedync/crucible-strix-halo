"""Which checkpoint files each step of the layer-major run needs, and when each file can go (task 112).

The index stores layers in name order (0, 1, 10, 11, ..., 19, 2, 20, ...), so one file can hold the tail of
layer 19 and the head of layer 2. The run goes in layer order. A file stays on disk from its first use to its
last use, then the stager deletes it.
"""
import re

LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.")
NGRAM_RE = re.compile(r"\.ngram_embedding\.shard_(\d+)\.weight$")
EMBED = "model.language_model.embed_tokens.weight"
HEAD = ("model.language_model.hyper_connection_mixer.", "lm_head.weight")


def steps(num_layers):
    """The run order: embedding, n-gram row gather, the layers, the head."""
    return ["embed", "ple"] + [f"layer{i}" for i in range(num_layers)] + ["head"]


def step_of(name):
    """The step that reads tensor `name`, or None (vision tower, MTP: the text forward does not use them)."""
    if name == EMBED:
        return "embed"
    if NGRAM_RE.search(name):
        return "ple"
    m = LAYER_RE.match(name)
    if m:
        return f"layer{int(m.group(1))}"
    if name.startswith(HEAD):
        return "head"
    return None


def file_uses(weight_map, num_layers):
    """{step: sorted files} for the steps in run order."""
    uses = {s: set() for s in steps(num_layers)}
    for name, fname in weight_map.items():
        s = step_of(name)
        if s is not None:
            if s not in uses:
                raise ValueError(f"{name}: layer outside 0..{num_layers - 1}")
            uses[s].add(fname)
    return {s: sorted(f) for s, f in uses.items()}


def schedule(weight_map, num_layers):
    """(fetch order, {file: first step index}, {file: last step index}) for the run order."""
    uses = file_uses(weight_map, num_layers)
    order, first, last = [], {}, {}
    for i, s in enumerate(steps(num_layers)):
        for f in uses[s]:
            last[f] = i
            if f not in first:
                first[f] = i
                order.append(f)
    return order, first, last


def ngram_shards(weight_map):
    """[(shard number, tensor name)] in shard-number order: HF concatenates shard_0, shard_1, ... on dim 0."""
    out = []
    for name in weight_map:
        m = NGRAM_RE.search(name)
        if m:
            out.append((int(m.group(1)), name))
    out.sort()
    if [k for k, _ in out] != list(range(len(out))):
        raise ValueError("n-gram shards are not numbered 0..N-1")
    return out


def peak_disk(weight_map, num_layers, sizes):
    """(largest total size of the files that are needed at one time, step index where it happens)."""
    order, first, last = schedule(weight_map, num_layers)
    best = (0, 0)
    for i in range(len(steps(num_layers))):
        held = sum(sizes[f] for f in order if first[f] <= i <= last[f])
        best = max(best, (held, i))
    return best
