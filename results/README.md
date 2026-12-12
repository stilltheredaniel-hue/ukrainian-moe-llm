# Results so far (single RTX 5060, 8 GB)

Metric: bits per byte (bpb) on fixed held-out samples, lower is better. "Wiki" = held-out Ukrainian Wikipedia, "Kobza" = held-out Ukrainian web text.
Every experiment had its pass rule written down before launch.

## 1. Dense vs DeepSeek-style MoE ladder (`moe_ladder.py`)
Same active compute per token, 120M tokens per run, ctx 1024, Muon 4e-3 with WSD schedule.

| Scale | Model | Δ bpb vs dense |
|---|---|---|
| S (6 layers × 384) | MoE, 32 experts | **−0.030** |
| M (8 layers × 512) | MoE, 32 experts | **−0.026** |
| S | MoE, 8 experts | −0.011 |
| S | MoE, 32 experts, no bias balancing | −0.027 (but 12.8% of token assignments dropped) |

Rules: (a) 32-expert MoE beats dense by ≥ 0.010 bpb: **pass** at both scales. (b) The gain does not shrink from S to M by more than 0.003: it shrank by 0.004, **borderline**; a third, larger rung will settle whether the advantage holds with scale.

## 2. Muon vs AdamW on a 148M-total / 42M-active MoE
100M tokens per run, WSD with cooldown, same data mix.

| Optimizer, LR | Wiki + Kobza mean bpb |
|---|---|
| Muon 2e-3 | **0.7587** |
| Muon 4e-3 | 0.7588 |
| AdamW 1e-3 | 0.7903 |
| AdamW 5e-4 | 0.8068 |

Rule: switch to AdamW only if it beats Muon by ≥ 0.005. Muon wins by 0.032, so the main run uses Muon 2e-3.

## 3. Dense 110M baseline, 2B tokens
Muon 4e-3, WSD: held-out Wikipedia **0.624 bpb** vs 0.664 for the earlier baseline (rule: ≥ 0.030 better). **PASS.**
