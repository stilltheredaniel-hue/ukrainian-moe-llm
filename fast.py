"""Faster training steps on one card, without changing what the model learns.

Three switches, used by big_lm.py, speed_lm.py and step_bench.py:

  chunked_ce   the output layer and the loss are computed in slices of tokens, and each slice's
               logits are recomputed in the backward pass instead of being kept. The full table of
               logits (tokens x 32 768 words, plus its float32 copy) never sits in video memory, so
               more sequences fit at once. Same loss as before up to rounding.
  compile      torch.compile fuses the small operations of a block (norms, rotary, activation,
               residual adds) into fewer GPU kernels. On Windows it needs the triton-windows package:
                   pip install -U "triton-windows<3.6"   (pick the version that matches your torch)
  fp8          the matrix products inside the blocks run in 8-bit floats with per-tensor scaling
               (torchao.float8). The token table, the output layer and the norms stay in bf16.
               Needs a card of compute capability 8.9 or higher (RTX 40xx, RTX 50xx) and works well
               only together with compile. Install: pip install torchao

Weights are always stored and saved in float32 as before; a checkpoint written with any switch
loads without it.
"""
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _ce_slice(h, weight, y, cap):
    logits = F.linear(h, weight)
    if cap:
        logits = cap * torch.tanh(logits / cap)
    return F.cross_entropy(logits.float(), y, reduction="sum")


def chunked_ce(h, weight, y, cap=None, chunk=2048):
    """Mean cross-entropy of F.linear(h, weight) against y, slice by slice, recomputing each slice in backward.
    h: (..., d) hidden states after the last norm; weight: (vocab, d); y: (...) targets."""
    h, y = h.reshape(-1, h.shape[-1]), y.reshape(-1)
    total = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        total = total + checkpoint(_ce_slice, h[i:i + chunk], weight, y[i:i + chunk], cap, use_reentrant=False)
    return total / h.shape[0]


def fp8_supported(device):
    return device.type == "cuda" and torch.cuda.get_device_capability(device) >= (8, 9)


def to_fp8(model, device, head=False):
    """Swaps the Linear layers inside model.blocks (and with head=True also the output layer) for float8 ones.
    Returns how many were swapped. The output layer shares its weight with the token table; the swap keeps it shared."""
    if not fp8_supported(device):
        raise SystemExit("fp8 needs a CUDA card of compute capability 8.9 or higher (RTX 40xx / 50xx).")
    try:
        from torchao.float8 import convert_to_float8_training
    except ImportError:
        raise SystemExit("fp8 needs torchao: pip install torchao")
    swapped = []

    def keep(module, fqn):
        ok = (isinstance(module, torch.nn.Linear) and (fqn.startswith("blocks.") or (head and fqn == "head")) and "router" not in fqn
              and module.in_features % 16 == 0 and module.out_features % 16 == 0)
        if ok:
            swapped.append(fqn)
        return ok

    convert_to_float8_training(model, module_filter_fn=keep)
    return len(swapped)


def raw(model):
    """The model itself, also when it is wrapped by torch.compile (for saving, sampling and the output weight)."""
    return getattr(model, "_orig_mod", model)


def prepare(model, device, compile=False, fp8=False):
    """Applies fp8 (in place) and compile; returns the module to call in the training loop.
    Keep using the original `model` for state_dict, load_state_dict and sampling."""
    if fp8:
        n = to_fp8(model, device)
        print(f"fp8: {n} matrix layers inside the blocks now multiply in 8-bit floats", flush=True)
    if compile:
        return torch.compile(model)
    return model


def orthogonalize(g, steps=5):
    """Newton-Schulz iteration of modded-nanogpt: pushes every singular value of each matrix towards 1.
    Works on a stack of matrices (the last two dimensions are the matrix). Same as in speed_lm.py."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16() if g.is_cuda else g.float()
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return x.mT if tall else x


class Muon(torch.optim.Optimizer):
    """The Muon of speed_lm.py (test 3 on the miniature: 0.050 bits per byte better than the best AdamW),
    with the momentum kept per parameter so that it goes into state_dict() and a run can be continued.
    Step scaled as in Liu et al. 2025: with the same lr a weight moves about as far as under AdamW."""

    def __init__(self, params, lr=1e-3, momentum=0.95):
        params = list(params)
        super().__init__(params, dict(lr=lr, momentum=momentum))
        self.shapes = {}
        for p in params:
            self.shapes.setdefault(tuple(p.shape), []).append(p)

    @torch.no_grad()
    def step(self):
        lr, mu = self.param_groups[0]["lr"], self.param_groups[0]["momentum"]
        for shape, ps in self.shapes.items():
            ps = [p for p in ps if p.grad is not None]
            scale = 0.2 * max(shape[-2:]) ** 0.5                        # per matrix; a stack of experts (E, a, b) is E matrices
            for p in [p for p in ps if not p.is_cuda and torch.cuda.is_available()]:    # experts kept in RAM (offload.py)
                buf = self.state[p].setdefault("buf", torch.zeros_like(p.grad))
                buf.lerp_(p.grad, 1 - mu)                              # momentum on the CPU, one layer at a time
                g = p.grad.lerp_(buf, mu).to("cuda", torch.bfloat16)    # only the orthogonalization runs on the card
                p.add_(orthogonalize(g).float().cpu(), alpha=-lr * scale)
            ps = [p for p in ps if p.is_cuda or not torch.cuda.is_available()]
            if not ps:
                continue
            for p in ps:
                if "buf" not in self.state[p]:
                    self.state[p]["buf"] = torch.zeros_like(p.grad)
            g = torch.stack([p.grad for p in ps])
            buf = torch.stack([self.state[p]["buf"] for p in ps]).lerp_(g, 1 - mu)
            torch._foreach_copy_([self.state[p]["buf"] for p in ps], list(buf.unbind(0)))
            update = orthogonalize(g.lerp_(buf, mu))                       # Nesterov momentum, then orthogonalization
            for p, u in zip(ps, update):
                p.add_(u.to(p.dtype), alpha=-lr * scale)


class Pair:
    """AdamW and Muon behind one interface (param_groups, step, zero_grad, state_dict), so the training loop stays as it was."""

    def __init__(self, adam, muon):
        self.adam, self.muon = adam, muon
        self.param_groups = adam.param_groups + muon.param_groups

    def step(self):
        self.adam.step()
        self.muon.step()

    def zero_grad(self, set_to_none=True):
        self.adam.zero_grad(set_to_none=set_to_none)
        self.muon.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        return dict(adam=self.adam.state_dict(), muon=self.muon.state_dict())

    def load_state_dict(self, sd):
        self.adam.load_state_dict(sd["adam"])
        self.muon.load_state_dict(sd["muon"])


def make_optimizer(model, kind, lr, device):
    """kind "adamw": the original optimizer of big_lm.py. kind "muon": Muon for the matrices inside the blocks,
    AdamW (same lr) for the embedding, the output layer and the norms, as in the miniature test."""
    named = list(model.named_parameters())
    fused = device.type == "cuda"
    if kind == "adamw":
        decay = [p for n, p in named if p.dim() >= 2]
        rest = [p for n, p in named if p.dim() < 2]
        return torch.optim.AdamW([dict(params=decay, weight_decay=0.1), dict(params=rest, weight_decay=0.0)],
                                 lr=lr, betas=(0.9, 0.95), fused=fused)
    is_matrix = lambda n, p: p.dim() >= 2 and n.startswith("blocks.") and "router" not in n   # experts (E, a, b) too; the MoE router stays in AdamW
    mats = [p for n, p in named if is_matrix(n, p)]
    seen = {id(p) for p in mats}
    rest = [p for n, p in named if id(p) not in seen]
    groups = [dict(params=[p for p in rest if p.dim() >= 2], weight_decay=0.1), dict(params=[p for p in rest if p.dim() < 2], weight_decay=0.0)]
    adam = torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, betas=(0.9, 0.95), fused=fused)
    return Pair(adam, Muon(mats, lr))
