# Ukrainian sparse LLM on one consumer GPU

An open, from-scratch Ukrainian-language language model built by an independent researcher, with every architectural choice tested on a single **RTX 5060 (8 GB)** before it is scaled up.

**Target model:** DeepSeek-style Mixture-of-Experts decoder, **~1.2B total / ~139M active parameters**, trained on **~25B tokens** of a cleaned Ukrainian text mix (38.7B tokens collected). Weights, code and training logs will be released openly.

## Why
Ukrainian has ~40M speakers but very few strong small open models; multilingual models spend only a sliver of their capacity on it. This project asks how far careful, measured architecture choices can push a hobbyist compute budget for a single language.

## What is here
| File | What it does |
|---|---|
| `moe.py` | DeepSeek-V3-style MoE layer: fine-grained routed experts + shared expert, sigmoid router, auxiliary-loss-free bias balancing, dense first layer(s), fixed-capacity dispatch as one batched matmul so `torch.compile` fuses it. |
| `big_lm.py` | Training script: GPT-style decoder with RoPE, tied embeddings, document masking, WSD/cosine schedules, auto micro-batch sizing for the free VRAM, held-out bpb evaluation, checkpoints and milestones. `--moe-*` flags swap the MLP for `moe.py`. |
| `fast.py` | Speed and optimizer pieces: Muon (incl. 3-D expert stacks), fused cross-entropy, optional FP8. |
| `moe_ladder.py` | Pre-registered dense-vs-MoE ladder at two scales (the experiment in `results/`). |
| `live.py` | Live HTML training charts. |
| `results/` | Results so far, each with the rule written before the run. |

## Results so far
- **MoE beats dense at equal active compute:** 32 experts give −0.030 bpb (small) and −0.026 bpb (medium); aux-loss-free balancing keeps the gain while avoiding 12.8% dropped tokens.
- **Muon beats AdamW** on the MoE by 0.032 bpb (0.7587 vs 0.7903).
- **Dense 110M baseline** after 2B tokens: 0.624 bpb on held-out Ukrainian Wikipedia.

Details: [`results/README.md`](results/README.md).

## Roadmap
1. ✅ Dense baseline, MoE ladder, optimizer choice (all on one 8 GB card)
2. ⏳ Experts and optimizer state offloaded to CPU RAM so a ~1.2B-total MoE trains on 8 GB
3. ⏳ Main run: ~1.2B / 139M active, ~25B tokens (needs rented or donated GPU time)
4. ⏳ Open release on Hugging Face + technical write-up, Ukrainian benchmarks

## Usage
```bash
pip install -r requirements.txt
# data folder must contain tokenizer.json, meta.json and token shards
python big_lm.py --data path/to/data --out uk_moe --opt muon --lr 2e-3 --schedule wsd \
  --moe-experts 16 --moe-active 3 --moe-shared 1 --moe-dense-first 1 --doc-mask --compile
python moe_ladder.py --summary
```

## License
Apache-2.0
