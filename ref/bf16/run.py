"""Layer-major fp32 reference forward of the BF16 Qwen3.8-Flash-Next checkpoint on the CPU (task 112).

  python -m bf16.run --ckpt DIR --texts texts.json --work DIR --out DIR [--remote HOST:DIR] [--threads N]

Each step reads its weights once for all chunks: embed, ple (n-gram row gather), layer0 .. layer47, head.
The stream stack of all chunks after each layer is a file on disk, so a stop loses at most one layer; run the
same command again to continue. While the file WORK/PAUSE exists, the run waits between chunks and experts.
See docs/design/bf16-ref.md.
"""
import argparse
import json
import os
import resource
import shutil
import sys
import threading
import time

import numpy as np
import torch

from . import model as Mo
from . import plan, st, tokens
from .npyfile import NpyFile


class _LocalFiles:
    """Local file access for a folder that already holds the whole checkpoint."""

    def __init__(self, folder):
        self.folder = folder

    def start(self):
        return self

    def need(self, files):
        for fname in files:
            path = os.path.join(self.folder, fname)
            if not os.path.exists(path):
                raise FileNotFoundError(fname)
            header, base = st.read_header(path)
            if os.path.getsize(path) != base + st.data_size(header):
                raise FileNotFoundError(fname)

    def release(self, files):
        pass

DEFAULT_CHECKS = "0,1,2,3,10,11,46,47"
CHECK_POSITIONS = (0, 1, 2, 511, 2047, 2048, 2049, 4095)


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


class AnonPeak(threading.Thread):
    """The largest RssAnon of this process, read once a second.

    ru_maxrss also counts mapped file pages, and memory.peak counts the page cache; RssAnon is the part that
    the kernel cannot drop, so it is the number that must stay below the memory limit.
    """

    def __init__(self, every=1.0):
        super().__init__(daemon=True)
        self.every, self.total, self.step = every, 0, 0

    @staticmethod
    def now():
        for line in open("/proc/self/status"):
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) * 1024
        return 0

    def sample(self):
        v = self.now()
        self.total, self.step = max(self.total, v), max(self.step, v)

    def run(self):
        while True:
            self.sample()
            time.sleep(self.every)

    def take_step(self):
        """The step peak in GB, then a new step starts."""
        self.sample()
        v, self.step = self.step, 0
        return v / 1e9


def cgroup_peak_gb():
    """memory.peak of this process's cgroup (the systemd scope): RSS plus page cache, the number MemoryMax caps."""
    try:
        rel = open("/proc/self/cgroup").read().strip().split("::", 1)[1]
        return int(open(f"/sys/fs/cgroup{rel}/memory.peak").read()) / 1e9
    except (OSError, IndexError, ValueError):
        return None


class Run:
    def __init__(self, a, log=print):
        self.a, self.log = a, log
        os.makedirs(a.work, exist_ok=True)
        os.makedirs(a.out, exist_ok=True)
        os.makedirs(os.path.join(a.work, "done"), exist_ok=True)
        self.cfg = Mo.text_config(json.load(open(a.config or os.path.join(a.ckpt, "config.json"))))
        self.weight_map = json.load(open(a.index or os.path.join(a.ckpt, "model.safetensors.index.json")))["weight_map"]
        self.store = st.Store(a.ckpt, self.weight_map)
        self.data = tokens.load_texts(a.texts, a.texts_sha256)
        chunks = self.data["chunks"][:a.chunks or None]
        self.T = min(len(c["ids"]) for c in chunks)
        self.ids = torch.tensor([c["ids"][:self.T] for c in chunks], dtype=torch.long)
        self.C = len(chunks)
        self.L = self.cfg.num_hidden_layers
        self.steps = plan.steps(self.L)
        lo, hi = a.layers
        self.todo = [s for s in self.steps if not s.startswith("layer") or lo <= int(s[5:]) <= hi]
        if lo > 0 or hi < self.L - 1:  # a timing run on some layers: no embedding, rows or head
            self.todo = [s for s in self.todo if s.startswith("layer")]
        self.uses = plan.file_uses(self.weight_map, self.L)
        self.checks = {int(v) for v in a.check_layers.split(",") if v != ""}
        self.check_chunks = {int(v) for v in a.check_chunks.split(",") if v != ""}
        self.pro = {}
        self.anon = AnonPeak()
        self.anon.start()

    # ---- bookkeeping -------------------------------------------------------------------------------------------
    def path(self, *parts):
        return os.path.join(self.a.work, *parts)

    def done(self, step):
        return os.path.exists(self.path("done", step + ".json"))

    def mark(self, step, info):
        tmp = self.path("done", step + ".json.tmp")
        with open(tmp, "w") as f:
            anon = round(self.anon.take_step(), 3)
            json.dump(dict(info, step=step, time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), rss_gb=rss_gb(),
                           anon_peak_gb=anon, anon_peak_run_gb=round(self.anon.total / 1e9, 3),
                           cgroup_peak_gb=cgroup_peak_gb()), f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path("done", step + ".json"))
        self.log(f"done {step}: {json.dumps(info)[:300]} anon peak {anon:.2f} GB, max_rss {rss_gb():.2f} GB, "
                 f"cgroup peak {cgroup_peak_gb()} GB")

    def pause(self):
        """Wait while WORK/PAUSE exists or the free disk is below --pause-free-gb (checked between chunks/experts)."""
        told = False
        while True:
            low = (self.a.pause_free_gb > 0
                   and shutil.disk_usage(self.a.work).free < self.a.pause_free_gb * 1e9)
            if not (os.path.exists(self.path("PAUSE")) or low):
                return
            if low and not told:
                self.log(f"pause: free disk below {self.a.pause_free_gb} GB; waits until it rises")
                told = True
            time.sleep(15)

    def state(self, layer, mode="r"):
        """The stream stack [C, T, hc*D] before `layer`: read it, or (mode "w") start a new one as a .tmp file."""
        p = self.path(f"h_{layer:02d}.npy")
        if mode == "r":
            return NpyFile(p)
        return NpyFile(p + ".tmp", (self.C, self.T, self.cfg.hc_count * self.cfg.hidden_size), create=True)

    def commit_state(self, layer, f):
        f.commit(self.path(f"h_{layer:02d}.npy"))

    def prologue(self, dtype):
        if dtype not in self.pro:
            self.pro[dtype] = Mo.Prologue(self.cfg, self.T, dtype)
        return self.pro[dtype]

    # ---- staging -----------------------------------------------------------------------------------------------
    def files(self):
        order = plan.schedule(self.weight_map, self.L)[0]
        needed = [f for s in self.todo if not self.done(s) for f in self.uses[s]]
        order = [f for f in order if f in set(needed)]
        self.last = {f: max(self.steps.index(s) for s in self.todo if f in self.uses[s]) for f in order}
        self.order = order
        if not self.a.remote:
            return _LocalFiles(self.a.ckpt)
        try:
            from . import stage
        except ImportError as exc:
            raise RuntimeError("remote checkpoint staging requires optional ref.bf16.stage") from exc
        if self.a.remote.startswith("file:"):  # a local source folder (tests): same staging and deletion
            src = self.a.remote[5:]
            sizes = {f: os.path.getsize(os.path.join(src, f)) for f in order}
            return stage.Stager(self.a.ckpt, src, order, sizes, key=None, cap=self.a.cap_gb * 1e9,
                                min_free=self.a.min_free_gb * 1e9, log=self.log,
                                copy=lambda f: shutil.copy(os.path.join(src, f), os.path.join(self.a.ckpt, f))).start()
        sizes_path = self.path("remote_sizes.json")
        sizes = json.load(open(sizes_path)) if os.path.exists(sizes_path) else {}
        if not set(order) <= set(sizes):
            # Even this small `stat` is a read on the remote, so it keeps to the fetch window.
            stage.wait_for_window(stage.parse_window(self.a.fetch_window), 0, self.a.bwlimit, log=self.log,
                                  what="remote sizes")
            sizes = stage.remote_sizes(self.a.remote, order, self.a.key, self.a.remote_alias)
            json.dump(sizes, open(sizes_path, "w"))
        # Files from steps that finished before a restart are not fetched again; old copies go.
        stale = [f for f in sizes if f not in self.last and os.path.exists(os.path.join(self.a.ckpt, f))]
        for f in stale:
            for p in (f, f + ".sha256ok"):
                if os.path.exists(os.path.join(self.a.ckpt, p)):
                    os.remove(os.path.join(self.a.ckpt, p))
        return stage.Stager(self.a.ckpt, self.a.remote, order, sizes, key=self.a.key, alias=self.a.remote_alias,
                            sums=stage.read_sums(self.a.sums) if self.a.sums else None, bwlimit=self.a.bwlimit,
                            cap=self.a.cap_gb * 1e9, min_free=self.a.min_free_gb * 1e9, log=self.log,
                            window=stage.parse_window(self.a.fetch_window)).start()

    def finished(self):
        return all(self.done(s) for s in self.todo)

    def release_after(self, step):
        i = self.steps.index(step)
        gone = [f for f in self.order if self.last[f] == i]
        for f in gone:
            self.store.forget(f)
        self.fs.release(gone)

    # ---- steps -------------------------------------------------------------------------------------------------
    def step_embed(self):
        out = self.state(0, "w")
        for c in range(self.C):
            out.write(c, Mo.embed(self.cfg, self.store, self.ids[c:c + 1]).numpy())
        self.commit_state(0, out)
        return dict(chunks=self.C, tokens=self.C * self.T)

    def step_ple(self):
        rows = [Mo.ngram_rows(self.cfg, self.ids[c:c + 1])[0] for c in range(self.C)]
        uniq = torch.unique(torch.cat([r.reshape(-1) for r in rows]))
        values = torch.zeros(len(uniq), self.cfg.ple_embed_dim // ((self.cfg.ngram_size - 1) * self.cfg.heads_per_ngram),
                             dtype=torch.bfloat16)
        shards = plan.ngram_shards(self.weight_map)
        per = self.store_shape(shards[0][1])[0]
        by_file = {}
        for k, name in shards:
            by_file.setdefault(self.weight_map[name], []).append((k, name))
        filled = 0
        for fname in [f for f in self.order if f in by_file]:
            self.fs.need([fname])
            for k, name in by_file[fname]:
                sel = (uniq >= k * per) & (uniq < (k + 1) * per)
                if bool(sel.any()):
                    local = (uniq[sel] - k * per).numpy()
                    values[sel] = self.store.rows(name, local, dtype=torch.bfloat16)
                    filled += int(sel.sum())
            if self.last[fname] == self.steps.index("ple"):
                self.store.forget(fname)
                self.fs.release([fname])
            self.pause()
        if filled != len(uniq):
            raise ValueError(f"gathered {filled} of {len(uniq)} n-gram rows")
        torch.save(dict(ids=uniq, values=values), self.path("ple_rows.pt.tmp"))
        os.replace(self.path("ple_rows.pt.tmp"), self.path("ple_rows.pt"))
        return dict(rows=len(uniq), shard_rows=per)

    def store_shape(self, name):
        self.fs.need([self.weight_map[name]])
        return self.store.shape(name)

    def expert_fn(self, index, dtype):
        p = f"model.language_model.layers.{index}.mlp.experts."

        def get(e):
            self.pause_counter += 1
            if self.pause_counter % 64 == 0:
                self.pause()
            if self.pause_counter % 128 == 0:
                self.log(f"layer{index} {self.pause_counter} experts read")
            return self.store.get(p + "gate_up_proj", e, dtype), self.store.get(p + "down_proj", e, dtype)
        return get

    pause_counter = 0

    def layer_module(self, index, dtype):
        layer = Mo.build_layer(self.cfg, index, self.store, dtype)
        if layer.ple is not None:
            # The stored hash constants must equal the ones the official code derives from the config,
            # because the row gather (step ple) used the derived ones.
            _, derived = Mo.ngram_rows(self.cfg, self.ids[:1, :4])
            for attr in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                if not torch.equal(getattr(layer.ple.ple_embedding, attr), getattr(derived, attr)):
                    raise ValueError(f"stored {attr} differs from the config-derived value")
            rows = torch.load(self.path("ple_rows.pt"))
            Mo.set_rows(layer, rows["ids"], rows["values"].to(dtype))
        return layer

    def step_layer(self, index):
        t0 = time.monotonic()
        layer = self.layer_module(index, torch.float32)
        h_in = self.state(index) if os.path.exists(self.path(f"h_{index:02d}.npy")) else self.synthetic(index)
        # The stream stack after attention waits on disk while the experts run (2.7 GB at 16 chunks).
        mid = NpyFile(self.path("mid.npy"), h_in.shape, create=True)
        self.pause_counter = 0
        D = self.cfg.hidden_size
        x_all = torch.empty(self.C * self.T, D)
        inj = torch.empty(self.C, self.T, self.cfg.hc_count)
        checks = []
        pro = self.prologue(torch.float32)
        for c in range(self.C):
            h = torch.from_numpy(h_in.read(c))
            x, hyper, inject = Mo.attention_part(layer, h, self.ids[c:c + 1], pro)
            mid.write(c, hyper.numpy())
            x_all[c * self.T:(c + 1) * self.T] = x[0]
            inj[c] = inject[0]
            del h, x, hyper, inject
            if index in self.checks and c in self.check_chunks:
                checks.append(self.check_attention(index, c, torch.from_numpy(h_in.read(c)), layer))
            self.log(f"layer{index} attention chunk {c + 1}/{self.C} {time.monotonic() - t0:.0f} s")
            self.pause()
        h_in.close()
        t1 = time.monotonic()
        y, chosen = Mo.expert_loop(layer, x_all, self.expert_fn(index, torch.float32))
        t2 = time.monotonic()
        if index in self.checks:
            checks.append(self.check_moe(index, x_all, y, chosen))
        out = self.state(index + 1, "w")
        for c in range(self.C):
            hyper = torch.from_numpy(mid.read(c)[0])
            out.write(c, Mo.write_back(hyper, y[c * self.T:(c + 1) * self.T], inj[c]).numpy()[None])
        self.commit_state(index + 1, out)
        mid.close()
        os.remove(self.path("mid.npy"))
        load = torch.bincount(chosen.reshape(-1), minlength=self.cfg.num_experts)
        info = dict(layer=index, kind=layer.layer_type, attention_s=round(t1 - t0, 1), moe_s=round(t2 - t1, 1),
                    total_s=round(time.monotonic() - t0, 1), experts_hit=int((load > 0).sum()),
                    max_expert_tokens=int(load.max()), checks=checks)
        if checks:
            with open(os.path.join(self.a.out, "fp64_checks.jsonl"), "a") as f:
                for row in checks:
                    f.write(json.dumps(row) + "\n")
        return info

    def synthetic(self, index):
        """A seeded random stream stack for a timing run that starts inside the stack (no real activations)."""
        if not self.a.synthetic:
            raise FileNotFoundError(f"no state before layer {index}; run the earlier steps or pass --synthetic")
        g = torch.Generator().manual_seed(index)
        arr = self.state(index, "w")
        for c in range(self.C):
            arr.write(c, (torch.randn(1, self.T, arr.shape[-1], generator=g) * self.a.synthetic).numpy())
        self.commit_state(index, arr)
        return self.state(index)

    # ---- fp64 spot checks --------------------------------------------------------------------------------------
    def check_attention(self, index, c, h32, layer32):
        """Relative L2 error of each part of the fp32 attention half against fp64 on the same BF16 weights."""
        if getattr(self, "_l64", (None,))[0] != index:
            self._l64 = (index, self.layer_module(index, torch.float64))
        layer64 = self._l64[1]
        tr32, tr64 = {}, {}
        _trace(layer32, h32, self.ids[c:c + 1], self.prologue(torch.float32), tr32)
        _trace(layer64, h32.double(), self.ids[c:c + 1], self.prologue(torch.float64), tr64)
        pos = [p for p in CHECK_POSITIONS if p < self.T]
        row = dict(check="attention", layer=index, chunk=c, kind=layer32.layer_type)
        for k in tr32:
            row[k] = Mo.rel_l2(tr32[k], tr64[k])
            row[k + "_at"] = {p: Mo.rel_l2(tr32[k][0, p], tr64[k][0, p]) for p in pos}
        return row

    def check_moe(self, index, x_all, y32, chosen32, count=64):
        g = torch.Generator().manual_seed(1000 + index)
        tok = torch.randperm(x_all.shape[0], generator=g)[:count].sort().values
        layer64 = self._l64[1] if getattr(self, "_l64", (None,))[0] == index else self.layer_module(index, torch.float64)
        y64, chosen64 = Mo.expert_loop(layer64, x_all[tok].double(), self.expert_fn(index, torch.float64),
                                       dtype=torch.float64)
        same = [set(a.tolist()) == set(b.tolist()) for a, b in zip(chosen32[tok], chosen64)]
        self._l64 = (None,)
        return dict(check="moe", layer=index, tokens=count, rel_l2=Mo.rel_l2(y32[tok], y64),
                    routing_same=sum(same), worst_token=max(Mo.rel_l2(a, b) for a, b in zip(y32[tok], y64)))

    def check_head(self, hidden, lp_file, count=32):
        """fp64 log-softmax at `count` seeded positions against the stored fp32 rows."""
        g = torch.Generator().manual_seed(4242)
        sel = torch.randperm(hidden.shape[0], generator=g)[:count].sort().values
        lp32 = torch.from_numpy(np.concatenate([lp_file.read(int(i)) for i in sel]))
        mixer64 = Mo.build_mixer(self.cfg, self.store, torch.float64)
        x64 = mixer64(hidden[sel].double())
        name = "lm_head.weight"
        rows = self.store.shape(name)[0]
        logits = torch.cat([torch.nn.functional.linear(x64, self.store.get(name, slice(s, s + 16384), torch.float64))
                            for s in range(0, rows, 16384)], dim=-1)
        lp64 = logits - torch.logsumexp(logits, -1, keepdim=True)
        diff = (lp32.double() - lp64).abs()
        p32, p64 = lp32.double().exp(), lp64.exp()
        kl = (p64 * (lp64 - lp32.double())).sum(-1)
        return dict(check="head", positions=len(sel), max_abs_logprob=float(diff.max()),
                    argmax_same=int((lp32.argmax(-1) == lp64.argmax(-1)).sum()), max_kl=float(kl.max()),
                    mean_tv=float((p32 - p64).abs().sum(-1).mean() / 2))

    # ---- head --------------------------------------------------------------------------------------------------
    def step_head(self):
        pos = tokens.positions(self.data)
        pos = [(c, k, p) for c, k, p in pos if c < self.C and p <= self.T]
        h = self.state(self.L)
        hidden = torch.empty(len(pos), h.shape[-1])
        for c in sorted({c for c, _, _ in pos}):
            chunk = torch.from_numpy(h.read(c)[0])  # one chunk at a time: the whole stack is 2.7 GB
            for i, (c_, _, p) in enumerate(pos):
                if c_ == c:
                    hidden[i] = chunk[p - 1]
        h.close()
        mixer = Mo.build_mixer(self.cfg, self.store)
        lm_head = self.store.get("lm_head.weight")
        V, K = lm_head.shape[0], self.a.top
        lp_path = os.path.join(self.a.out, "logprobs.f32.npy.tmp")
        lp_all = NpyFile(lp_path, (len(pos), V), create=True)
        top_ids = np.zeros((len(pos), K), np.int32)
        top_lp = np.zeros((len(pos), K), np.float32)
        real_ids = np.array([self.data["chunks"][c]["ids"][p] for c, _, p in pos], np.int64)
        real_lp = np.zeros(len(pos), np.float32)
        for sl, _, lp in Mo.head_logprobs(mixer, lm_head, hidden):
            lp_all.write(sl.start, lp.numpy())
            ids, vals = Mo.top_sorted(lp, K)
            top_ids[sl], top_lp[sl] = ids.numpy(), vals.numpy()
            real_lp[sl] = lp[torch.arange(lp.shape[0]), torch.from_numpy(real_ids[sl])].numpy()
            self.log(f"head rows {sl.stop}/{len(pos)}")
            self.pause()
        lp_all.commit()
        del lm_head
        lp_read = NpyFile(lp_path)
        head_check = self.check_head(hidden, lp_read)
        lp_read.close()
        np.savez(os.path.join(self.a.out, "reference.npz"), chunk=np.array([c for c, _, _ in pos], np.int32),
                 kind=np.array([k for _, k, _ in pos]), p=np.array([p for _, _, p in pos], np.int32),
                 real_id=real_ids, real_logprob=real_lp, argmax_id=top_ids[:, 0], top_ids=top_ids, top_logprob=top_lp)
        with open(os.path.join(self.a.out, "fp64_checks.jsonl"), "a") as f:
            f.write(json.dumps(head_check) + "\n")
        os.replace(os.path.join(self.a.out, "logprobs.f32.npy.tmp"), os.path.join(self.a.out, "logprobs.f32.npy"))
        acc = float((top_ids[:, 0] == real_ids).mean())
        self.write_meta(len(pos), V)
        return dict(positions=len(pos), vocab=V, next_token_accuracy=round(acc, 4), head_check=head_check)

    def write_meta(self, rows, vocab):
        import transformers
        meta = dict(task=112, precision="BF16 weights widened to fp32 exactly; fp32 activations and fp32 matmul "
                    "accumulation (PyTorch CPU); log-sum-exp in fp64, stored fp32",
                    transformers=transformers.__version__, torch=torch.__version__, rows=rows, vocab=vocab,
                    texts_sha256=self.a.texts_sha256, chunks=self.C, tokens_per_chunk=self.T,
                    attn_implementation="sdpa", experts_implementation="eager (copied loop)",
                    row_order="(chunk, p) ascending; logits at index p-1 predict token p",
                    files=dict(logprobs="logprobs.f32.npy [rows, vocab] float32 log-softmax",
                               reference="reference.npz", checks="fp64_checks.jsonl"))
        json.dump(meta, open(os.path.join(self.a.out, "meta.json"), "w"), indent=1)

    # ---- driver ------------------------------------------------------------------------------------------------
    def run(self):
        torch.set_num_threads(self.a.threads)
        self.fs = self.files()
        for step in self.todo:
            if self.done(step):
                continue
            if step != "ple":
                self.fs.need(self.uses[step])
            began = time.monotonic()
            with torch.inference_mode():
                if step == "embed":
                    info = self.step_embed()
                elif step == "ple":
                    info = self.step_ple()
                elif step == "head":
                    info = self.step_head()
                else:
                    index = int(step[5:])
                    info = self.step_layer(index)
            info["seconds"] = round(time.monotonic() - began, 1)
            self.mark(step, info)
            # Only after the mark: a restart before it repeats this layer from its kept input.
            if step.startswith("layer") and not self.a.keep_states:
                old = self.path(f"h_{int(step[5:]):02d}.npy")
                if os.path.exists(old):
                    os.remove(old)
            self.release_after(step)
            if self.a.stop_after and step == self.a.stop_after:
                self.log(f"stop after {step} (--stop-after)")
                return False
        return True


def _trace(layer, h, ids, pro, out):
    """attention_part with its intermediate results kept for the fp64 check."""
    if layer.ple is not None:
        h = h + layer.ple(h, ids, None, conv_mask=None)
        out["ple_out"] = h
    x, hyper, inject = layer.attn_hyper_connection(h)
    out["hc_read"] = x
    if layer.layer_type == "linear_attention":
        y = layer.linear_attn(x, cache_params=None, attention_mask=None)
    else:
        y, _ = layer.self_attn(x, pro.position_embeddings, attention_mask=pro.mask, past_key_values=None)
    out["mixer"] = y
    h = hyper + (y.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
    out["after_attention"] = h
    x, _, inject = layer.mlp_hyper_connection(h)
    out["moe_input"] = x
    out["moe_inject"] = inject


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="local folder of the checkpoint files (staged or complete)")
    ap.add_argument("--texts", required=True)
    ap.add_argument("--texts-sha256", default=tokens.TEXTS_SHA256)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config")
    ap.add_argument("--index")
    ap.add_argument("--remote", help="HOST:DIR to stage files from (rsync); without it every file must be local")
    ap.add_argument("--remote-alias", default="", help="SSH known_hosts alias of the remote host")
    ap.add_argument("--sums", help="SHA256SUMS file: every staged checkpoint file must match it before use")
    ap.add_argument("--key", default=os.path.expanduser("~/.ssh/id_ed25519"))
    ap.add_argument("--bwlimit", default="80M")
    ap.add_argument("--cap-gb", type=float, default=60, help="most bytes of staged files on disk at one time")
    ap.add_argument("--min-free-gb", type=float, default=100)
    ap.add_argument("--pause-free-gb", type=float, default=0,
                    help="the compute waits (between chunks and experts) while the free disk is below this")
    ap.add_argument("--fetch-window", default="", help="HH:MM-HH:MM local time: rsync from the remote only then")
    # Default to 12 CPU threads to leave headroom for concurrent builds or tests.
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--chunks", type=int, default=0, help="first N chunks only (tests, timing)")
    ap.add_argument("--layers", default="", help="A:B: only these layers (timing; needs --synthetic for A > 0)")
    ap.add_argument("--synthetic", type=float, default=0.0, help="std of a random start state (timing only)")
    ap.add_argument("--check-layers", default=DEFAULT_CHECKS)
    ap.add_argument("--check-chunks", default="0,8")
    ap.add_argument("--top", type=int, default=64)
    ap.add_argument("--stop-after", default="")
    ap.add_argument("--keep-states", action="store_true")
    a = ap.parse_args(argv)
    a.layers = tuple(int(v) for v in a.layers.split(":")) if a.layers else (0, 10 ** 6)
    return a


def main(argv=None):
    a = parse(argv)
    log = lambda msg: print(time.strftime("%H:%M:%S"), msg, flush=True)  # noqa: E731
    ok = Run(a, log).run()
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
