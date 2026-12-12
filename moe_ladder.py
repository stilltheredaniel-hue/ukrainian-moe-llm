"""Overnight check of the DeepSeek-style mixture of experts (moe.py) on miniatures of big_lm.py.

Question: at the SAME compute per token, does a model with many more (sparse) MLP weights learn more
from the same tokens, and how much? This is the first rung towards a large sparse model on one card.

Two sizes, everything else the same (Muon lr 4e-3, WSD schedule, 120 M tokens, context 1024, compile):
  S  6 layers, width 384  (dense: 23 M parameters, 10.6 M inside the blocks)
  M  8 layers, width 512  (dense: 42 M parameters, 25.2 M inside the blocks)
Each MoE run cuts the dense MLP into experts a quarter as wide: 3 routed + 1 shared per token, so it
spends as much MLP compute per token as its dense twin, but holds 8 or 32 routed experts.

Runs, most important first (each is resumable; a finished one is skipped):
  S_dense, S_moe32, M_dense, M_moe32, S_moe8, S_moe32_nobal (32 experts, balancing switched off)

At the end it prints one table: total and active parameters, hours, held-out bits per byte on
Wikipedia and Kobza, the gain over the dense model of the same size, expert imbalance and dropped
share, and "worth": the size of a dense model (parameters inside the blocks) that would reach the
same loss, read off the line through S_dense and M_dense (beyond M it is an extrapolation).

Rules, written before the run:
  1. S_moe32 must beat S_dense by at least 0.010 bits per byte (mean of wiki and Kobza); seed noise here is ~0.001.
  2. Balancing works: imbalance of S_moe32 stays well below that of S_moe32_nobal and dropped < 5 %.
  3. The gain does not shrink from S to M (M_moe32 - M_dense at least as large as S_moe32 - S_dense, minus 0.003).
  If 1-3 hold, the next rung is M with 64-128 experts and then the 110 M model with experts.

Usage:
  python moe_ladder.py                 # all runs, then the table (about 3-4 h, an estimate)
  python moe_ladder.py --max-hours 4   # do not START a run after 4 h (the ones left are skipped)
  python moe_ladder.py --only S_dense S_moe32
  python moe_ladder.py --summary       # only the table, from the saved .json files
  python moe_ladder.py --dry           # print the commands
"""
import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

TOKENS = 120e6
COMMON = ["--opt", "muon", "--lr", "4e-3", "--warmup", "200", "--schedule", "wsd", "--decay-frac", "0.2",
          "--ctx", "1024", "--eval-batches", "40", "--base", "none", "--milestone-tokens", "0", "--save-minutes", "30"]
SIZES = {"S": ["--layers", "6", "--d-model", "384", "--n-head", "6", "--eval-every", "500"],
         "M": ["--layers", "8", "--d-model", "512", "--n-head", "8", "--eval-every", "500"]}
MOE = lambda e: ["--moe-experts", str(e), "--moe-active", "3", "--moe-shared", "1", "--moe-dense-first", "1"]
RUNS = {
    "S_dense": ("S", []),
    "S_moe32": ("S", MOE(32)),
    "M_dense": ("M", []),
    "M_moe32": ("M", MOE(32)),
    "S_moe8": ("S", MOE(8)),
    "S_moe32_nobal": ("S", MOE(32) + ["--moe-bias-lr", "0"]),
}


def out(name):
    return f"moe_{name}"


def finished(name):
    p = Path(out(name) + ".json")
    if not p.exists():
        return False
    h = json.loads(p.read_text())["history"]
    return bool(h) and h[-1]["tokens"] >= TOKENS - 40000


def command(name, compile_):
    size, extra = RUNS[name]
    cmd = [sys.executable, "big_lm.py", "--out", out(name), "--total-tokens", str(TOKENS), "--stop-tokens", str(TOKENS)]
    return cmd + COMMON + SIZES[size] + extra + (["--compile"] if compile_ else [])


def summary():
    rows = {}
    for name in RUNS:
        p = Path(out(name) + ".json")
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        last = d["history"][-1]
        vocab_d = d["args"]["d_model"] * 32768 if "d_model" in d["args"] else 0
        moe = next((h["moe"] for h in reversed(d["history"]) if "moe" in h), None)
        rows[name] = dict(total=d["parameters"], active=d.get("active_parameters", d["parameters"]),
                          blocks_active=d.get("active_parameters", d["parameters"]) - vocab_d,
                          tokens=last["tokens"], hours=last["seconds"] / 3600,
                          wiki=last.get("wiki_bits_per_byte"), kobza=last.get("kobza_bits_per_byte"), moe=moe,
                          done=finished(name))
        r = rows[name]
        r["mean"] = (r["wiki"] + r["kobza"]) / 2 if r["wiki"] and r["kobza"] else None
    if not rows:
        print("no results yet")
        return
    line = None
    if all(n in rows and rows[n]["done"] for n in ("S_dense", "M_dense")):
        s, m = rows["S_dense"], rows["M_dense"]
        slope = (m["mean"] - s["mean"]) / (math.log(m["blocks_active"]) - math.log(s["blocks_active"]))
        line = (s["mean"], math.log(s["blocks_active"]), slope)
    print(f"\n{'run':16s} {'total M':>8s} {'active M':>9s} {'M tok':>6s} {'hours':>6s} {'wiki':>7s} {'kobza':>7s} {'mean':>7s} "
          f"{'vs dense':>9s} {'imbal.':>7s} {'dropped':>8s} {'worth (dense, M in blocks)':>27s}")
    for name, r in rows.items():
        dense = rows.get(name.split("_")[0] + "_dense")
        gain = f"{r['mean'] - dense['mean']:+.4f}" if dense and dense is not r and r["mean"] and dense["mean"] else ""
        worth = ""
        if line and r["mean"] and line[2] < 0:
            n_eff = math.exp(line[1] + (r["mean"] - line[0]) / line[2])
            worth = f"{n_eff / 1e6:.1f}" + (" (extrapolated)" if n_eff > rows["M_dense"]["blocks_active"] * 1.02 else "")
        im = f"{r['moe']['imbalance']:.2f}" if r["moe"] else ""
        dr = f"{r['moe']['dropped']:.1%}" if r["moe"] else ""
        mean = f"{r['mean']:.4f}" if r["mean"] else ""
        print(f"{name + ('' if r['done'] else ' (unfinished)'):16s} {r['total'] / 1e6:8.1f} {r['active'] / 1e6:9.1f} {r['tokens'] / 1e6:6.0f} {r['hours']:6.2f} "
              f"{r['wiki']:7.4f} {r['kobza']:7.4f} {mean:>7s} {gain:>9s} {im:>7s} {dr:>8s} {worth:>27s}")
    print("bits per byte on held-out text, lower is better; 'vs dense' = mean minus the dense model of the same size;")
    print("'imbal.' = max/mean expert load - 1 per micro-batch, averaged over layers (0 = even); 'worth' = blocks of a dense model with the same loss.")
    Path("moe_ladder.json").write_text(json.dumps(rows, indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=list(RUNS))
    ap.add_argument("--max-hours", type=float, default=0, help="do not start a run after this many hours (0 = no limit)")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summary()
    os.chdir(Path(__file__).resolve().parent)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", TRITON_DEFAULT_FP_FUSION="1")
    t0, failed = time.time(), []
    for name in a.only or RUNS:
        cmd = command(name, not a.no_compile)
        if a.dry:
            print(" ".join(cmd))
            continue
        if finished(name):
            print(f"=== {name}: already finished, skipped")
            continue
        hours = (time.time() - t0) / 3600
        if a.max_hours and hours > a.max_hours:
            print(f"=== {name}: skipped, {hours:.1f} h already spent (--max-hours {a.max_hours})")
            continue
        print(f"\n=== {name} ({hours:.1f} h since start) ===\n>>> {' '.join(cmd)}", flush=True)
        if subprocess.run(cmd, env=env).returncode != 0:
            print(f"=== {name} FAILED, going on with the next run", flush=True)
            failed.append(name)
        summary()
    if not a.dry:
        print(f"\nladder done in {(time.time() - t0) / 3600:.1f} h" + (f"; failed: {', '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    main()
