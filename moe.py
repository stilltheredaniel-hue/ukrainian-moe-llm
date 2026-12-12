"""Mixture of experts in the style of DeepSeek-V3 (arXiv 2412.19437), for the MLP of big_lm.py.

What is taken from DeepSeek:
  fine-grained experts   the dense MLP (width 4d) is cut into small experts of width --moe-hidden
                         (by default 4d / (active + shared)), so with the defaults a token uses
                         as much MLP compute as in the dense model, while the model holds many
                         more MLP weights.
  shared expert          one (or more) experts every token always goes through; the routed ones
                         only add what is specific.
  sigmoid router         affinity = sigmoid(x . e_i); the top-k by affinity + bias are chosen and
                         their affinities, normalized to sum to 1, weigh their outputs.
  balance without aux    each expert has a bias that is used ONLY for choosing, never for weighing.
  loss                   After every optimizer step: bias += gamma * sign(mean load - own load), so
                         overloaded experts get chosen less. No extra loss term that fights the
                         language-modelling loss. gamma = --moe-bias-lr (DeepSeek-V3: 0.001); 0 turns
                         balancing off (to see what happens without it).
  first layers dense     --moe-dense-first (DeepSeek-V3: the first 3 of 61 layers).

What is different, because it is one small card and plain PyTorch:
  Each expert gets a fixed number of slots per micro-batch (capacity = --moe-capacity x the fair
  share). Fixed shapes let torch.compile fuse everything and the experts run as one batched matrix
  product (torch.bmm) on any card. Assignments beyond the capacity are dropped (the token still has
  the shared expert and its other experts); the log shows how many. DeepSeek drops none. When the
  model is scored or samples, the capacity is unlimited: nothing is dropped.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoE(nn.Module):
    def __init__(self, d, n_layer, experts, active, shared, hidden, capacity=1.5, scale=1.0):
        super().__init__()
        assert 1 <= active <= experts
        self.E, self.k, self.capacity, self.scale = experts, active, capacity, scale
        self.router = nn.Linear(d, experts, bias=False)          # stays in AdamW and in bf16/fp32 (see fast.py)
        nn.init.normal_(self.router.weight, std=0.02)
        self.w_in = nn.Parameter(torch.randn(experts, d, hidden) * 0.02)
        self.w_out = nn.Parameter(torch.randn(experts, hidden, d) * (0.02 / math.sqrt(2 * n_layer)))
        self.shared = None
        if shared:
            self.shared = nn.ModuleDict(dict(fc=nn.Linear(d, shared * hidden, bias=False), out=nn.Linear(shared * hidden, d, bias=False)))
            nn.init.normal_(self.shared.fc.weight, std=0.02)
            nn.init.normal_(self.shared.out.weight, std=0.02 / math.sqrt(2 * n_layer))
        self.register_buffer("bias", torch.zeros(experts))                      # saved with the model
        self.register_buffer("load", torch.zeros(experts), persistent=False)     # assignments since the last step
        self.register_buffer("stats", torch.zeros(4), persistent=False)          # sum of imbalance, calls, dropped, assignments

    def forward(self, x):
        B, T, C = x.shape
        xf = x.reshape(-1, C)
        N, E, k = xf.shape[0], self.E, self.k
        scores = F.linear(xf.float(), self.router.weight.float()).sigmoid()      # (N, E), router in fp32
        idx = (scores + self.bias).topk(k, dim=-1).indices                          # the bias only chooses
        gate = scores.gather(1, idx)
        gate = gate / gate.sum(-1, keepdim=True) * self.scale                       # (N, k)

        flat = idx.reshape(-1)                                                       # assignment j belongs to token j // k
        M = flat.numel()
        cap = M if not self.training else min(M, math.ceil(self.capacity * M / E))
        counts = torch.zeros(E, dtype=torch.long, device=x.device).scatter_add_(0, flat, torch.ones_like(flat))
        order = flat.argsort(stable=True)
        starts = counts.cumsum(0) - counts
        pos = torch.empty_like(flat)
        pos[order] = torch.arange(M, device=x.device) - starts[flat[order]]          # place of the assignment inside its expert
        keep = pos < cap
        slot = torch.where(keep, flat * cap + pos, E * cap)                          # dropped ones go to a spare row

        dt = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else xf.dtype
        h_in = xf.to(dt)
        buf = h_in.new_zeros(E * cap + 1, C)
        buf[slot] = h_in.repeat_interleave(k, dim=0)
        h = buf[:-1].view(E, cap, C)
        h = self.experts(h, dt)                                                      # all experts at once
        h = torch.cat([h.reshape(E * cap, C), h.new_zeros(1, C)])
        w = (gate.reshape(-1, 1) * keep[:, None]).to(h.dtype)
        y = (h[slot] * w).view(N, k, C).sum(1)
        if self.shared is not None:
            y = y + self.shared.out(F.gelu(self.shared.fc(xf)))
        if self.training:
            with torch.no_grad():
                c = counts.float()
                self.load += c
                self.stats += torch.stack([c.max() / c.mean() - 1, torch.ones((), device=x.device), (~keep).sum().float(), torch.full((), float(M), device=x.device)])
        return y.view(B, T, C).to(x.dtype)

    def experts(self, h, dt):
        """(E, cap, C) -> (E, cap, C) through every expert; offload.py swaps this for a version whose weights live in RAM."""
        return torch.bmm(F.gelu(torch.bmm(h, self.w_in.to(dt))), self.w_out.to(dt))


def layers(model):
    return [m for m in model.modules() if isinstance(m, MoE)]


@torch.no_grad()
def update_bias(model, gamma):
    """DeepSeek's auxiliary-loss-free balancing: call after every optimizer step."""
    for m in layers(model):
        if gamma:
            m.bias += gamma * torch.sign(m.load.mean() - m.load)
        m.load.zero_()


@torch.no_grad()
def report(model, reset=True):
    """Mean over layers of the max/mean load - 1 per micro-batch (0 = perfectly even; E-1 = all tokens on one expert),
    the worst layer, and the share of assignments dropped for capacity. None for a dense model."""
    ms = layers(model)
    if not ms:
        return None
    s = torch.stack([m.stats for m in ms]).cpu()
    if reset:
        for m in ms:
            m.stats.zero_()
    if float(s[:, 1].min()) == 0:
        return None
    vio = s[:, 0] / s[:, 1]
    return dict(imbalance=float(vio.mean()), worst=float(vio.max()), dropped=float(s[:, 2].sum() / s[:, 3].sum()))


def count(model, d_model):
    """(total parameters, parameters a token actually uses)."""
    total = sum(p.numel() for p in model.parameters())
    idle = sum((m.E - m.k) * (m.w_in[0].numel() + m.w_out[0].numel()) for m in layers(model))
    return total, total - idle
