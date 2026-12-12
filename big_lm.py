"""Stage 4, step 2: a stronger model. A 110 M parameter transformer on Wikipedia plus web text.

12 layers, width 768, 12 heads, context of 1024 tokens: the size of GPT-2 small. Positions are
rotary (no position table), the output layer shares its weights with the embedding. The training
text is every part written by big_data.py; batches are drawn from all parts in proportion to size.

The schedule is planned for the full run (--total-tokens, 10 billion by default) and the run stops
at --stop-tokens (2 billion by default: the trial, about a day on an 8 GB card). To go on later,
run the same command with a larger --stop-tokens; it continues from the saved state.

The card's memory decides the batch: the script measures how many sequences fit at once without
spilling out of video memory and collects gradients over several such groups per step. Close
games and other programs that use the card before the start: the measurement counts what is free.

Every --eval-every steps it scores two fixed held-out samples (Wikipedia: the same articles the
earlier uk_base was scored on; Kobza: web text), prints bits per token and bits per byte, writes
short continuations of two prompts and saves. It also saves every 20 minutes and on Ctrl+C.
Every --milestone-tokens (2 billion) it keeps a separate copy of the model: big_2B.pt, big_4B.pt ...

A quarter of every batch is Wikipedia (--wiki-share), as in the trial, however many files of web
text big_data.py has added since: the cleanest text keeps its weight and the Wikipedia yardstick
keeps its meaning.

Rule for the trial, written before the run: at --stop-tokens the model must be at least 0.03 bits
per byte better than uk_base on the held-out Wikipedia (uk_base: 0.664). Otherwise the bigger run
is not worth starting as planned.

Usage:
  python big_lm.py                         # the trial: 2 billion tokens
  python big_lm.py --stop-tokens 10e9      # the full run, continues from the trial
  python big_lm.py --sample-only --prompt "Тарас Шевченко народився"
  python big_lm.py --compile --fused-ce --micro-batch 8 [--fp8]   # faster steps, see fast.py and step_bench.py
  python big_lm.py --moe-experts 32 ...    # DeepSeek-style mixture of experts in place of the MLP, see moe.py and moe_ladder.py
"""
import argparse, json, math, os, shutil, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import fast
import moe as moe_lib
from live import Live


class Block(nn.Module):
    def __init__(self, d, n_head, n_layer, moe=None):
        super().__init__()
        self.n_head = n_head
        self.ln1, self.ln2 = nn.LayerNorm(d, bias=False), nn.LayerNorm(d, bias=False)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.moe = moe_lib.MoE(d, n_layer, **moe) if moe else None             # DeepSeek-style experts in place of the MLP (moe.py)
        if self.moe is None:
            self.fc = nn.Linear(d, 4 * d, bias=False)
            self.out = nn.Linear(4 * d, d, bias=False)
        for lin in (self.qkv, self.fc) if self.moe is None else (self.qkv,):
            nn.init.normal_(lin.weight, std=0.02)
        for lin in (self.proj, self.out) if self.moe is None else (self.proj,):   # the layers that write into the residual stream
            nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * n_layer))

    def forward(self, x, cos, sin, mask=None):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.n_head, C // self.n_head).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        if mask is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif isinstance(mask, torch.Tensor):
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            from torch.nn.attention.flex_attention import flex_attention
            a = flex_attention(q, k, v, block_mask=mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, C))
        if self.moe is not None:
            return x + self.moe(self.ln2(x))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


def doc_block_mask(idx, eot):
    """Attention stays inside each document (documents end with <|endoftext|>); copied from speed_lm.py."""
    from torch.nn.attention.flex_attention import create_block_mask
    doc = (idx == eot).cumsum(1)
    b, t = idx.shape
    if idx.device.type != "cuda":     # flex attention trains only on the GPU; on the CPU a dense mask (for tests)
        causal = torch.ones(t, t, dtype=torch.bool, device=idx.device).tril()
        return (causal & (doc[:, :, None] == doc[:, None, :]))[:, None]
    return create_block_mask(lambda bi, h, q, kv: (q >= kv) & (doc[bi, q] == doc[bi, kv]), b, None, t, t, device=idx.device)


doc_block_mask = torch.compiler.disable(doc_block_mask)       # built outside the compiled graph, used inside it


def rotate(x, cos, sin):
    """Rotary positions: turns pairs of coordinates of the queries and keys by an angle that grows with the position."""
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * cos + x2 * sin, x2 * cos - x1 * sin], dim=-1)


class GPT(nn.Module):
    def __init__(self, vocab, d, n_head, n_layer, ctx, moe=None, dense_first=0):
        super().__init__()
        assert d % n_head == 0 and (d // n_head) % 2 == 0
        self.ctx = ctx
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(d, n_head, n_layer, moe if i >= dense_first else None) for i in range(n_layer))
        self.ln = nn.LayerNorm(d, bias=False)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight
        self.set_rope(ctx)
        self.eot = None                             # set to the <|endoftext|> id to keep attention inside documents

    def set_rope(self, ctx, base=10000.0):
        """Rotary tables for `ctx` positions; a larger base (e.g. 1e6) for the long-context phase at the end."""
        h = self.emb.weight.shape[1] // self.blocks[0].n_head // 2
        angle = torch.arange(ctx)[:, None] / (base ** (torch.arange(h) / h))[None]
        self.register_buffer("cos", angle.cos().to(self.emb.weight.device), persistent=False)
        self.register_buffer("sin", angle.sin().to(self.emb.weight.device), persistent=False)
        self.ctx = ctx

    def forward(self, idx, hidden_only=False):
        T = idx.shape[1]
        x = self.emb(idx)
        cos, sin = self.cos[:T].to(x.dtype), self.sin[:T].to(x.dtype)
        mask = doc_block_mask(idx, self.eot) if self.eot is not None else None
        for b in self.blocks:
            x = b(x, cos, sin, mask)
        x = self.ln(x)
        return x if hidden_only else self.head(x)     # hidden_only: for the sliced loss of fast.chunked_ce


class Parts:
    """Token files opened in place (not loaded into memory). A sequence comes from part i with probability probs[i]
    (in proportion to size when probs is not given) and starts at a random position of that part."""

    def __init__(self, paths, in_memory=False, probs=None):
        self.maps = [np.fromfile(p, dtype=np.uint16) if in_memory else np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
        self.sizes = np.array([len(m) for m in self.maps], dtype=np.float64)
        self.total = int(self.sizes.sum())
        self.probs = self.sizes / self.sizes.sum() if probs is None else np.asarray(probs, dtype=np.float64)

    def batch(self, rng, n, ctx, device):
        x = np.empty((n, ctx + 1), dtype=np.int64)
        for i, w in enumerate(rng.choice(len(self.maps), size=n, p=self.probs)):
            s = int(rng.integers(0, len(self.maps[w]) - ctx - 1))
            x[i] = self.maps[w][s:s + ctx + 1]
        t = torch.from_numpy(x)
        if device.type == "cuda":
            t = t.pin_memory().to(device, non_blocking=True)     # the copy runs while the card is still busy
        else:
            t = t.to(device)
        return t[:, :-1], t[:, 1:]


def mix(names, sizes, wiki_share, shares=None, groups=None):
    """Probability of drawing a sequence from each part: Wikipedia gets wiki_share, the other parts share the rest by size.
    With `shares` (meta["mix"] of mix_data.py: source -> share of every batch) each source gets its share, split by size."""
    sizes = np.asarray(sizes, dtype=np.float64)
    if shares:
        g = [groups[n] for n in names]
        per = {k: sum(s for s, h in zip(sizes, g) if h == k) for k in set(g)}
        w = sum(shares[k] for k in per)        # a source with no parts yet gives its share to the others
        return np.array([shares[h] / w * s / per[h] for s, h in zip(sizes, g)])
    wiki = np.array([n.startswith("wiki") for n in names])
    if wiki_share < 0 or wiki.all() or not wiki.any():
        return sizes / sizes.sum()
    return np.where(wiki, wiki_share * sizes / sizes[wiki].sum(), (1 - wiki_share) * sizes / sizes[~wiki].sum())


def loss_fn(model, x, y, device, fused=False):
    """Mean cross-entropy. fused=True: the output layer and the loss in slices (fast.chunked_ce), so the full
    table of logits never sits in video memory; the model must accept hidden_only=True."""
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        if fused:
            m = fast.raw(model)
            return fast.chunked_ce(model(x, hidden_only=True), m.head.weight, y, cap=getattr(m, "softcap", None))
        logits = model(x)
    return F.cross_entropy(logits.float().view(-1, logits.shape[-1]), y.reshape(-1))


@torch.no_grad()
def evaluate(model, parts, a, device, batches, n=4):
    model.eval()
    rng = np.random.default_rng(0)        # the same positions every time
    total = 0.0
    for _ in range(batches):
        x, y = parts.batch(rng, n, a.ctx, device)
        total += loss_fn(model, x, y, device).item()
    model.train()
    return total / batches / math.log(2)  # bits per token


@torch.no_grad()
def sample(model, tok, prompt, a, device, n=80, temperature=0.8, top_k=50):
    model.eval()
    ids = torch.tensor([tok.encode(prompt).ids], device=device)
    for _ in range(n):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(ids[:, -a.ctx:])[0, -1].float() / temperature
        top = logits.topk(top_k)
        ids = torch.cat([ids, top.indices[torch.multinomial(torch.softmax(top.values, -1), 1)][None]], dim=1)
    model.train()
    return tok.decode(ids[0].tolist())


@torch.no_grad()
def leak_check(model, vocab, device):
    """Changing a later token must not change the predictions at earlier positions."""
    model.eval()
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, vocab, (1, 32), generator=g).to(device)
    x2 = x.clone()
    x2[0, 20:] = (x2[0, 20:] + 1) % vocab
    diff = (model(x)[0, :20].float() - model(x2)[0, :20].float()).abs().max().item()
    model.train()
    if diff > 1e-3:
        raise SystemExit(f"leak check failed: predictions before position 20 changed by {diff:.4f} when later tokens changed")


def sizes(a):
    """Group sizes that divide a step evenly, so a step always holds the same number of tokens."""
    per_step = max(1, a.tokens_per_step // a.ctx)
    return [n for n in (1, 2, 4, 8, 16, 32, 64) if per_step % n == 0]


def pick_micro_batch(model, parts, a, device, fused=False):
    """The largest group of sequences whose forward and backward pass stays inside video memory."""
    if device.type != "cuda":
        return sizes(a)[min(1, len(sizes(a)) - 1)]
    total = torch.cuda.get_device_properties(device).total_memory
    budget = min(0.80 * total, 0.90 * (torch.cuda.mem_get_info(device)[0] + torch.cuda.memory_reserved(device)))
    adam = 2 * sum(p.numel() for p in model.parameters() if p.device.type == "cuda") * 4      # the optimizer keeps two more numbers per parameter (on the card)
    rng, best = np.random.default_rng(0), None
    for n in sizes(a):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            x, y = parts.batch(rng, n, a.ctx, device)
            loss_fn(model, x, y, device, fused).backward()
        except torch.cuda.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
            break
        model.zero_grad(set_to_none=True)
        peak = torch.cuda.max_memory_reserved(device) + adam
        print(f"    {n:2d} sequences at once: {peak / 2 ** 30:.1f} GB", flush=True)
        if peak > budget:
            break
        best = n
    torch.cuda.empty_cache()
    if best is None:
        raise SystemExit("Not even one sequence fits into the free video memory. Close other programs that use the card, or lower --ctx.")
    print(f"    using {best} (limit {budget / 2 ** 30:.1f} of {total / 2 ** 30:.1f} GB)")
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data_big", help="folder written by big_data.py")
    ap.add_argument("--out", default="big", help="name for the checkpoint and the log")
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--d-model", type=int, default=768)
    ap.add_argument("--n-head", type=int, default=12)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--tokens-per-step", type=int, default=32768, help="tokens behind every update of the weights")
    ap.add_argument("--micro-batch", type=int, help="sequences processed at once (default: measured on the card)")
    ap.add_argument("--total-tokens", type=float, default=10e9, help="length of the whole planned run; the learning-rate schedule spans it")
    ap.add_argument("--stop-tokens", type=float, default=2e9, help="stop here (the trial); raise it to continue")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--opt", choices=["adamw", "muon"], default="adamw",
                    help="muon: Muon for the matrices inside the blocks (test 3: best on the miniature at lr 4e-3 to 8e-3)")
    ap.add_argument("--warmup", type=int, default=2000, help="steps of learning-rate warm-up")
    ap.add_argument("--schedule", choices=["cosine", "wsd"], default="cosine",
                    help="cosine: down to a tenth over the whole run; wsd: flat after the warm-up, then linear to 0 over the last --decay-frac")
    ap.add_argument("--decay-frac", type=float, default=0.15, help="wsd: share of --total-tokens spent decaying to 0")
    ap.add_argument("--moe-experts", type=int, default=0, help="0: dense MLP. N: DeepSeek-style mixture of N routed experts (moe.py)")
    ap.add_argument("--moe-active", type=int, default=3, help="routed experts each token goes to (top-k)")
    ap.add_argument("--moe-shared", type=int, default=1, help="shared experts every token goes through")
    ap.add_argument("--moe-hidden", type=int, help="width of one expert (default 4*d/(active+shared): the same MLP compute per token as dense)")
    ap.add_argument("--moe-dense-first", type=int, default=1, help="the first N layers keep the dense MLP (DeepSeek-V3: 3 of 61)")
    ap.add_argument("--moe-capacity", type=float, default=1.5, help="slots per expert in training, as a multiple of the fair share; the rest is dropped")
    ap.add_argument("--moe-bias-lr", type=float, default=1e-3, help="speed of the loss-free balancing bias (DeepSeek-V3: 0.001); 0 = no balancing")
    ap.add_argument("--doc-mask", action="store_true", help="attention stays inside each document (flex attention; use with --compile)")
    ap.add_argument("--long-ctx", type=int, default=0, help="long-context phase: this context for the last --long-tokens of the run (can be added on a resume)")
    ap.add_argument("--long-tokens", type=float, default=1.5e9)
    ap.add_argument("--long-rope-base", type=float, default=1e6, help="rotary base in the long-context phase (was 10000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--eval-batches", type=int, default=80, help="held-out groups of 4 sequences scored at every evaluation")
    ap.add_argument("--in-memory", action="store_true", help="load the token files into RAM (2 bytes per token); helps when the disk is slow")
    ap.add_argument("--wiki-share", type=float, default=0.25,
                    help="share of every batch drawn from Wikipedia, however much web text is added (the trial had 0.256); -1 = in proportion to size")
    ap.add_argument("--milestone-tokens", type=float, default=2e9, help="keep a separate copy of the model every so many tokens (0 = never)")
    ap.add_argument("--save-minutes", type=float, default=20)
    ap.add_argument("--base", default="uk_base", help="the earlier model to compare with (its .json log)")
    ap.add_argument("--prompt", default="Київ — це")
    ap.add_argument("--sample-only", action="store_true", help="load the checkpoint and only print a continuation of --prompt")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model (on Windows: pip install triton-windows)")
    ap.add_argument("--fused-ce", action="store_true", help="output layer and loss in slices: less video memory, room for a larger --micro-batch")
    ap.add_argument("--fp8", action="store_true", help="8-bit matrix products inside the blocks (torchao; RTX 40xx/50xx; use with --compile)")
    ap.add_argument("--offload-experts", action="store_true", help="routed experts and their optimizer state stay in RAM, streamed to the card (offload.py; with --opt muon)")
    a = ap.parse_args()
    from tokenizers import Tokenizer

    data = Path(a.data)
    if not (data / "meta.json").exists():
        raise SystemExit(f"{data}/meta.json not found. Run big_data.py first.")
    meta = json.loads((data / "meta.json").read_text(encoding="utf-8"))
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(a.seed)
    moe_cfg = None
    if a.moe_experts:
        hidden = a.moe_hidden or 4 * a.d_model // (a.moe_active + a.moe_shared)
        moe_cfg = dict(experts=a.moe_experts, active=a.moe_active, shared=a.moe_shared, hidden=hidden, capacity=a.moe_capacity)
    model = GPT(meta["vocab"], a.d_model, a.n_head, a.layers, a.ctx, moe_cfg, a.moe_dense_first)
    if a.offload_experts:
        import offload
        if device.type != "cuda" or a.opt != "muon" or a.fp8:
            raise SystemExit("--offload-experts needs the card, --opt muon and no --fp8")
        print(f"offload: {offload.attach(model, device) / 1e6:.1f} M expert parameters stay in RAM")
    model = model.to(device)
    n_params, n_active = moe_lib.count(model, a.d_model)
    ckpt, log = Path(a.out + ".pt"), Path(a.out + ".json")
    settings = {k: getattr(a, k) for k in ("data", "layers", "d_model", "n_head", "ctx", "tokens_per_step", "total_tokens", "lr", "warmup", "seed")}
    if a.opt != "adamw":
        settings["opt"] = a.opt          # only when not the default, so the checkpoints made before keep matching
    if a.schedule != "cosine":
        settings["schedule"], settings["decay_frac"] = a.schedule, a.decay_frac
    if moe_cfg:
        settings["moe"] = dict(moe_cfg, dense_first=a.moe_dense_first, bias_lr=a.moe_bias_lr)
    if a.doc_mask:
        settings["doc_mask"] = True
        model.eot = tok.token_to_id("<|endoftext|>")

    if a.sample_only:
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
        if a.offload_experts:
            offload.refresh(model)
        print(sample(model, tok, a.prompt, a, device, n=150))
        return

    if a.wiki_share >= 1:
        ap.error("--wiki-share must be below 1 (or -1 for 'in proportion to size')")
    names = sorted(meta["parts"])
    sizes_ = [meta["parts"][n]["tokens"] for n in names]
    probs = mix(names, sizes_, a.wiki_share, meta.get("mix"), meta.get("groups"))
    cool_probs = mix(names, sizes_, a.wiki_share, meta["mix_cooldown"], meta["groups"]) if "mix_cooldown" in meta and a.schedule == "wsd" else None
    if meta.get("mix"):
        settings["data_mix"] = meta["mix"]        # only for mix_data.py folders, so older checkpoints keep matching
        print("mix (share of every batch): " + ", ".join(f"{k} {v:.0%}" for k, v in meta["mix"].items())
              + (" | cooldown: " + ", ".join(f"{k} {v:.0%}" for k, v in meta["mix_cooldown"].items()) if cool_probs is not None else ""))
    train = Parts([data / n for n in names], a.in_memory, probs)
    is_wiki = np.array([n.startswith("wiki") for n in names])
    wiki_prob, wiki_tokens = float(probs[is_wiki].sum()), float(train.sizes[is_wiki].sum())
    val = {n: Parts([data / n]) for n in meta["val"]}
    bpt = {n: meta["val"][n]["bytes_per_token"] for n in val}
    base_bpb = None
    if Path(a.base + ".json").exists():
        base_bpb = json.loads(Path(a.base + ".json").read_text())["history"][-1]["bits_per_byte"]
    print(f"device {device} | {n_params / 1e6:.1f} M parameters | vocabulary {meta['vocab']} | context {a.ctx}")
    if moe_cfg:
        print(f"mixture of experts: {a.moe_experts} routed (top {a.moe_active}) + {a.moe_shared} shared, each {moe_cfg['hidden']} wide, "
              f"in layers {a.moe_dense_first + 1}..{a.layers} | a token uses {n_active / 1e6:.1f} M of the {n_params / 1e6:.1f} M parameters")
    print(f"training text: {train.total / 1e9:.2f} billion tokens in {len(names)} parts ({names[0]} ... {names[-1]})" if len(names) > 6 else
          f"training text: {train.total / 1e9:.2f} billion tokens in {len(names)} parts ({', '.join(names)})")
    if 0 < wiki_prob < 1:
        print(f"every batch: {wiki_prob:.0%} Wikipedia ({wiki_tokens / 1e9:.2f} billion tokens), the rest web text ({(train.total - wiki_tokens) / 1e9:.2f} billion tokens)")
    leak_check(model, meta["vocab"], device)

    start, history, spent, micro = 0, [], 0.0, a.micro_batch
    saved = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt.exists() else None   # to RAM, so that video memory holds one copy
    if saved:
        if saved["settings"] != settings:
            changed = [k for k in {**saved["settings"], **settings} if saved["settings"].get(k) != settings.get(k)]
            raise SystemExit(f"{ckpt} was made with other settings ({', '.join(changed)}). Pick another --out or delete it.")
        model.load_state_dict(saved["model"])
        if a.offload_experts:
            offload.refresh(model)
        micro = micro or saved["micro"]
    if a.fp8:
        fast.to_fp8(model, device)          # before the optimizer is built and before measuring memory
        print("fp8: the matrix products inside the blocks run in 8-bit floats")
    if micro is None:
        print("measuring how many sequences fit into video memory at once:")
        micro = pick_micro_batch(model, train, a, device, a.fused_ce)
    if micro not in sizes(a):
        raise SystemExit(f"--micro-batch must be one of {sizes(a)} for {a.tokens_per_step} tokens per step and a context of {a.ctx}")
    accum = max(1, round(a.tokens_per_step / (micro * a.ctx)))
    per_step = accum * micro * a.ctx
    total_steps, stop_step = math.ceil(a.total_tokens / per_step), math.ceil(min(a.stop_tokens, a.total_tokens) / per_step)

    opt = fast.make_optimizer(model, a.opt, a.lr, device)
    run_model = torch.compile(model) if a.compile else model      # `model` stays the plain module: saving, scoring, sampling

    def lr_at(step):   # warm-up, then a cosine from the full rate down to a tenth of it at the end of the whole run
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        if a.schedule == "wsd":   # flat, then linear to 0 over the last decay_frac of the run
            decay = max(1, round(a.decay_frac * total_steps))
            return a.lr * min(1.0, max(0.0, (total_steps - step) / decay))
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - a.warmup) / max(1, total_steps - a.warmup)))))

    rng = np.random.default_rng(a.seed)
    if saved:
        opt.load_state_dict(saved["opt"])
        rng.bit_generator.state = saved["rng"]
        start, history, spent = saved["step"], saved["history"], saved["seconds"]
        print(f"continuing from step {start:,} ({start * per_step / 1e9:.2f} billion tokens, {spent / 3600:.1f} h so far)")
        del saved
    print(f"{micro} sequences at once x {accum} = {per_step:,} tokens per step | this run stops at step {stop_step:,} "
          f"({stop_step * per_step / 1e9:.2f} billion tokens) | the schedule spans {total_steps:,} steps")
    ahead = max(0, stop_step - start) * per_step
    if 0 < wiki_prob < 1 and ahead:
        print(f"from here to the stop Wikipedia is read {ahead * wiki_prob / wiki_tokens:.1f} times and the web text "
              f"{ahead * (1 - wiki_prob) / (train.total - wiki_tokens):.1f} times")
    else:
        print(f"from here to the stop the text is read {ahead / train.total:.1f} times")
    if start >= stop_step:
        print("already there. Raise --stop-tokens to continue.")
    live = Live(a.out, title=f"big_lm.py: {a.out}", note=f"{n_params / 1e6:.0f} M parameters, {per_step:,} tokens per step"
                + (" | compile" if a.compile else "") + (" | fp8" if a.fp8 else "") + (" | doc mask" if a.doc_mask else "") + (" | wsd" if a.schedule == "wsd" else ""))
    print(f"live charts: open {live.html.resolve()} in a browser")

    def save(step, seconds):
        tmp = Path(str(ckpt) + ".tmp")
        torch.save(dict(settings=settings, model=model.state_dict(), opt=opt.state_dict(), rng=rng.bit_generator.state,
                        micro=micro * a.ctx // settings["ctx"], step=step, history=history, seconds=seconds), tmp)
        os.replace(tmp, ckpt)

    def keep_milestone():
        """Copies the saved state to <out>_<N>B.pt when the last evaluation crossed a multiple of --milestone-tokens."""
        if a.milestone_tokens <= 0 or not history:
            return
        k = int(history[-1]["tokens"] // a.milestone_tokens)
        before = int(history[-2]["tokens"] // a.milestone_tokens) if len(history) > 1 else 0
        target = Path(f"{a.out}_{k * a.milestone_tokens / 1e9:g}B.pt")
        if k > before and not target.exists():
            shutil.copyfile(ckpt, target)
            print(f"    kept a copy of this state as {target}", flush=True)

    def checkpoint(step, seconds, left=None):
        row = dict(step=step, tokens=step * per_step, seconds=seconds, lr=lr_at(step), wiki_share=wiki_prob)
        if moe_last:
            row["moe"] = moe_last
        line = f"step {step:7,} | {step * per_step / 1e9:5.2f} B tokens | {seconds / 3600:5.1f} h" + (f", about {left / 3600:.0f} h left" if left else "")
        for n, parts in val.items():
            bits = evaluate(model, parts, a, device, a.eval_batches)
            short = n[4:-4]
            row[short + "_bits_per_token"], row[short + "_bits_per_byte"] = bits, bits / bpt[n]
            line += f" | {short}: {bits:.3f} bits per token = {bits / bpt[n]:.3f} per byte"
            live.point(f"{a.out} held-out {short}", "heldout", step * per_step / 1e6, bits / bpt[n])
        history.append(row)
        save(step, seconds)
        tmp = Path(str(log) + ".tmp")
        tmp.write_text(json.dumps(dict(args=settings, parameters=n_params, active_parameters=n_active, micro_batch=micro, tokens_per_step=per_step,
                                       base_bits_per_byte=base_bpb, history=history), indent=2))
        os.replace(tmp, log)
        print(line)
        keep_milestone()
        for prompt in (a.prompt, "Найбільша проблема сучасної освіти полягає в тому, що"):
            print("    " + sample(model, tok, prompt, a, device).replace("\n", " ")[:400], flush=True)

    if start and history and history[-1]["step"] == start:
        keep_milestone()      # e.g. the end of the trial, before the run goes on
    t0 = last_save = time.time()
    recent, shown = [], False
    moe_lib.update_bias(model, 0)            # forget the loads counted while measuring memory
    moe_lib.report(model)
    moe_last = None
    live_bits, live_t, live_steps = [], time.time(), 0      # the live page gets a point every 50 steps
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for step in range(start, stop_step):
            if cool_probs is not None and train.probs is not cool_probs and step >= total_steps - max(1, round(a.decay_frac * total_steps)):
                train.probs = cool_probs
                print(f"step {step:,}: the learning rate starts to decay; batches now follow the cooldown mix", flush=True)
            if a.long_ctx and a.ctx != a.long_ctx and step * per_step >= a.total_tokens - a.long_tokens:
                # same tokens per step, fewer and longer sequences; not in `settings`, so it can be switched on at a resume
                micro = max(1, micro * a.ctx // a.long_ctx)
                assert per_step % (micro * a.long_ctx) == 0, f"--tokens-per-step must be a multiple of {micro * a.long_ctx}"
                accum, a.ctx = per_step // (micro * a.long_ctx), a.long_ctx
                model.set_rope(a.ctx, a.long_rope_base)
                print(f"step {step:,}: long-context phase, context {a.ctx}, rotary base {a.long_rope_base:g}, {micro} x {accum} sequences per step", flush=True)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            if a.opt == "muon":
                opt.muon.param_groups[0]["momentum"] = 0.85 + 0.10 * min(1.0, step / 300)     # momentum warm-up, as in speed_lm.py
            total = torch.zeros((), device=device)
            for _ in range(accum):
                x, y = train.batch(rng, micro, a.ctx, device)
                loss = loss_fn(run_model, x, y, device, a.fused_ce) / accum
                loss.backward()
                total += loss.detach()          # no .item() here: it would make the CPU wait for the card every micro-step
            total = total.item()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if a.offload_experts:
                offload.refresh(model)
            if moe_cfg:
                moe_lib.update_bias(model, a.moe_bias_lr)
            recent.append(total / math.log(2))
            done = step + 1
            now = time.time()
            live_bits.append(recent[-1])
            live_steps += 1
            if done % 50 == 0:
                live.point(a.out, "train", done * per_step / 1e6, sum(live_bits) / len(live_bits))
                live.point(a.out, "speed", done * per_step / 1e6, live_steps * per_step / (now - live_t) / 1000)
                live_bits, live_t, live_steps = [], now, 0
            if step == start:
                print(f"first step: train {recent[0]:.2f} bits per token" + (f" (an untrained model gives {math.log2(meta['vocab']):.1f})" if step == 0 else ""), flush=True)
            if done - start == 30 and not shown:
                per = (now - t0) / 30
                shown = True
                print(f"speed: {per:.2f} s per step, {per_step / per / 1000:.1f} thousand tokens per second, {per_step / per * 86400 / 1e9:.2f} billion tokens per day; "
                      f"this run will take about {per * (stop_step - done) / 3600:.1f} h more", flush=True)
            if done % 250 == 0:
                vram = ""
                if device.type == "cuda":
                    peak, cap = torch.cuda.max_memory_reserved(device) / 2 ** 30, torch.cuda.get_device_properties(device).total_memory / 2 ** 30
                    vram = f" | VRAM peak {peak:.1f} of {cap:.1f} GB" + ("  <-- close to the limit: expect a slowdown" if peak > 0.92 * cap else "")
                r = moe_lib.report(model)
                if r:
                    moe_last = r
                    vram += f" | experts: imbalance {r['imbalance']:.2f} (worst layer {r['worst']:.2f}), dropped {r['dropped']:.1%}"
                print(f"    step {done:7,} | train {sum(recent) / len(recent):.3f} bits per token | lr {lr_at(step):.1e} | "
                      f"{(spent + now - t0) / 3600:5.2f} h{vram}", flush=True)
                recent = []
            if done % a.eval_every == 0 or done == stop_step:
                checkpoint(done, spent + time.time() - t0, left=(now - t0) / (done - start) * (stop_step - done))
                last_save = live_t = time.time()           # scoring time does not count against the speed
                live_bits, live_steps = [], 0
                live.flush(force=True)
            elif now - last_save > a.save_minutes * 60:
                save(done, spent + now - t0)
                last_save = time.time()
    except KeyboardInterrupt:
        opt.zero_grad(set_to_none=True)
        save(step, spent + time.time() - t0)      # the interrupted step is repeated after the restart
        print(f"\ninterrupted at step {step:,}; saved. The same command continues from here.")
        return

    if history and history[-1]["step"] == stop_step and "wiki_bits_per_byte" in history[-1]:
        got = history[-1]["wiki_bits_per_byte"]
        print(f"\nheld-out Wikipedia after {stop_step * per_step / 1e9:.2f} billion tokens: {got:.3f} bits per byte")
        if base_bpb is not None and stop_step * per_step <= 2.05e9:
            verdict = "PASS" if got <= base_bpb - 0.03 else "STOP"
            print(f"{a.base}: {base_bpb:.3f} bits per byte. {verdict}: the new model is {base_bpb - got:+.3f} bits per byte better (the rule asked for at least 0.030).")
        elif base_bpb is not None:
            print(f"{a.base}: {base_bpb:.3f} bits per byte; the new model is {base_bpb - got:+.3f} bits per byte better.")
        else:
            print(f"{a.base}.json not found, so there is nothing to compare with here (uk_base had 0.664).")
    print(f"saved {ckpt} and {log}")


if __name__ == "__main__":
    main()
