"""Per-participant EXPERTS of routing R2 for a packaged model (2026-11-13; results/xform/r/final/PREREG.md, candidate R2 =
ExpertMix alpha 0.1 of the experts pC, pBb, pBc, pBs).

xpers.py trained the experts on the leaderboard rounds but kept only their streamed test probabilities. Here the SAME function
(xpers.run: same sources, steps, learning rates, KD teachers, seeds 31000 + 100 k + 7 j) is run unchanged; only tech.train is
wrapped so that every fine-tuned network is also captured and its weights are saved for the packer (final_pack5.py):
  results/xform/pers_nets/<variant>_k<k>_<round>.pt    dict(subjects (training participants, expert order), variant, k, round, specs)
      spec = ("zoo", "jmnet", tech.ARCH, state_dict, None)  (pC, pBb, pBc)   |   ("xf", "spec2d", state_dict)  (pBs)   [final_pack.build]
  results/xform/pers_nets/probs/<variant>_k<k>_<round>.npz   xpers's own output for THESE networks (test stream of the round;
      empty for the pseudo-round "all") -> reference for the package check (the cached results/xform/pers files belong to
      the earlier training run, whose networks were not kept).
Rounds: "all" (final_train's pseudo-round: every public session of the 10 participants -> 10 x 4 experts; P04 / P10 are
fine-tuned on their 3 sessions) or a leaderboard round p1..p9 (for the round-package verification).
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=g python final_experts.py --round all [--k 0] [--variants pC,pBb,pBc,pBs]
"""
import argparse, os, sys, time
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import bbcore as B, tech, dg
import final_train as FT                                            # noqa: F401  (patches C.round_sets: pseudo-rounds "all" / "wu")
import xpers
C = B.C
OUT = B.ROOT / "results" / "xform" / "pers_nets"; VARIANTS = ("pC", "pBb", "pBc", "pBs")


def run(v, k, rnd, data, device, log):
    out = OUT / f"{v}_k{k}_{rnd['round']}.pt"
    if out.exists(): return
    X, M, ch = data; tr, _, _ = C.round_sets(M, rnd); S = sorted(set(M.subject.values[tr])); nets = []; orig = tech.train
    probs = OUT / "probs" / f"{v}_k{k}_{rnd['round']}.npz"
    if probs.exists(): probs.unlink()                               # a crashed earlier run: xpers.run would skip the training

    def train(cfg, *a, **kw):
        net = orig(cfg, *a, **kw); nets.append({kk: vv.detach().cpu().clone() for kk, vv in net.state_dict().items()}); return net

    xpers.OUT = OUT / "probs"; xpers.CLAIMS = OUT / "claims"; cl = xpers.CLAIMS / probs.stem
    if cl.exists(): cl.rmdir()
    tech.train = train
    try: xpers.run(v, k, rnd, data, device, log)
    finally: tech.train = orig
    assert len(nets) == len(S) and probs.exists(), (v, len(nets), len(S))
    xf = xpers.VAR[v].get("src", ("fx", 3))[0] == "xf"
    specs = [("xf", xpers.VAR[v]["src"][1], sd) if xf else ("zoo", "jmnet", dict(tech.ARCH), sd, None) for sd in nets]
    OUT.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".tmp")
    torch.save(dict(subjects=[str(s) for s in S], variant=v, k=k, round=rnd["round"], specs=specs, n_train=int(len(tr))), tmp); tmp.rename(out)
    log(f"saved {out.name}: {len(S)} experts ({', '.join(str(s) for s in S)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--round", default="all"); ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--variants", default=",".join(VARIANTS)); a = ap.parse_args()
    if os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID": raise SystemExit("set CUDA_DEVICE_ORDER=PCI_BUS_ID")
    data = B.load("proteus"); logf = open(dg.LOGS / f"final_experts_{a.round}_k{a.k}.log", "a")
    log = lambda m: (logf.write(time.strftime("%m-%d %H:%M:%S ") + m + "\n"), logf.flush(), print(m, flush=True))
    rnd = {"round": a.round, "U": [], "partition": 0} if a.round in ("all", "wu") else next(r for r in C.rounds("proteus", "main") if r["round"] == a.round)
    for v in a.variants.split(","):
        t0 = time.time(); run(v, a.k, rnd, data, "cuda", log); log(f"{v} k{a.k} {a.round} done ({time.time() - t0:.0f}s)")
