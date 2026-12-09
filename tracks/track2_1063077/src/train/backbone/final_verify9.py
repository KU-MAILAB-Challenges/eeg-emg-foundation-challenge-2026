"""Checks of the R5 packages (final_pack9.py) on a leaderboard round (default k0 p1), 2026-11-15, fork PKG.

  ref      --round p1 --k 0       offline replay of R4n's config V1 (final_verify8.stage_ref: plain personal heads + ExpertMix 0.1, routing
                                  as the round package) with bundle M `s6_gPQ8` (vote 1.0) added to the members -> results/xform/s7/
                                  ref_V1m_k<k>_<r>.npz; the same replay without M is compared with results/xform/s5/ref_V1_k<k>_<r>.npz
  compare  --tags a,b [--ref V1m|V1] --round p1 --k 0
                                  official-path runs (final_fastcheck.py run -> results/xform/s0/run_<tag>_*.npz) vs the offline replay
  pair     --tags a,b             two official-path runs: decisions that differ, max |posterior difference|, scores, ms per window
  orders   --tags t1,t2,..        official-path order runs (xo_order.py -> results/xform/order/summary_<tag>_k<k>_<r>.csv) side by side
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; S7 = ROOT / "results" / "xform" / "s7"; S5 = ROOT / "results" / "xform" / "s5"
S0 = ROOT / "results" / "xform" / "s0"; ORD = ROOT / "results" / "xform" / "order"; BUNDLE = "s6_gPQ8"; VOTE_M = 1.0


def _run(tag, k, rnd): return np.load(S0 / f"run_{tag}_k{k}_{rnd}.npz", allow_pickle=True)


def stage_compare(tags, ref, rnd, k):
    import pandas as pd
    o = np.load((S7 / f"ref_V1m_k{k}_{rnd}.npz") if ref == "V1m" else (S5 / f"ref_V1_k{k}_{rnd}.npz"), allow_pickle=False); po = o["E"].argmax(1); res = dict(ref=ref, offline=100 * float(o["score"]), runs={})
    al = lambda rows: pd.Series(np.arange(len(rows)), index=rows).loc[o["rows"]].values
    print(f"offline {ref} k{k} {rnd}: {100 * float(o['score']):.4f} % (U {100 * float(o['U']):.2f}, L {100 * float(o['L']):.2f}); routed sessions {sorted(o['fire'])}")
    for tag in tags:
        s = _run(tag, k, rnd); ii = al(s["rows"]); pred = s["y_pred"][ii]; P = s["post"][ii]; bad = np.flatnonzero(pred != po)
        r = dict(official=100 * float(s["official"]), decisions_differ=int(len(bad)), n=int(len(pred)), post_max_diff=float(np.abs(P - o["E"]).max()), post_mean_diff=float(np.abs(P - o["E"]).mean()), ms=float(s["ms"]), load_sec=float(s["load_sec"]),
                 differing=[dict(sess=str(o["sess"][i]), pos=int(o["pos"][i]), margin_offline=float(np.sort(o["E"][i])[-1] - np.sort(o["E"][i])[-2]), margin_package=float(np.sort(P[i])[-1] - np.sort(P[i])[-2])) for i in bad[:20]])
        res["runs"][tag] = r
        print(f"  package run '{tag}': official {r['official']:.4f} %; vs offline {ref}: {r['decisions_differ']} of {r['n']} window decisions differ, posterior max |dE| {r['post_max_diff']:.2e} (mean {r['post_mean_diff']:.2e}); {r['ms']:.1f} ms / window, load {r['load_sec']:.1f} s")
        for d in r["differing"]: print(f"      differs: {d}")
    json.dump(res, open(S7 / f"compare_{'_'.join(tags)}_k{k}_{rnd}.json", "w"), indent=1)


def stage_pair(tags, rnd, k):
    import pandas as pd
    a, b = (_run(t, k, rnd) for t in tags); ii = pd.Series(np.arange(len(b["rows"])), index=b["rows"]).loc[a["rows"]].values
    d = int((a["y_pred"] != b["y_pred"][ii]).sum()); dp = float(np.abs(a["post"] - b["post"][ii]).max()); same = bool(np.array_equal(a["post"], b["post"][ii]))
    res = dict(tags=tags, decisions_differ=d, n=int(len(a["rows"])), post_max_diff=dp, bit_identical=same, official=[100 * float(a["official"]), 100 * float(b["official"])], ms=[float(a["ms"]), float(b["ms"])], load_sec=[float(a["load_sec"]), float(b["load_sec"])])
    print(f"{tags[0]} vs {tags[1]}: {d} of {len(a['rows'])} decisions differ, posterior max |diff| {dp:.2e}, bit-identical {same}; official {res['official'][0]:.4f} / {res['official'][1]:.4f} %; {res['ms'][0]:.1f} / {res['ms'][1]:.1f} ms per window")
    json.dump(res, open(S7 / f"pair_{tags[0]}_{tags[1]}_k{k}_{rnd}.json", "w"), indent=1)


def stage_orders(tags, rnd, k):
    import pandas as pd
    T = []
    for t in tags:
        d = pd.read_csv(ORD / f"summary_{t}_k{k}_{rnd}.csv"); d["tag"] = t; T.append(d)
    D = pd.concat(T); sc = [c for c in D.columns if c in ("score", "s", "official")][0]; P = D.pivot_table(index="tag", columns="order", values=sc).loc[tags]
    if P.values.max() <= 1.0: P = 100 * P
    P["win_mean"] = P[[c for c in P.columns if c.startswith("win")]].mean(1); P.round(3).to_csv(S7 / f"orders_k{k}_{rnd}.csv")
    with pd.option_context("display.width", 220): print(P.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--round", default="p1"); ap.add_argument("--k", type=int, default=0); ap.add_argument("--tags", default="")
    ap.add_argument("--ref", default="V1m"); ap.add_argument("--pers", default=str(ROOT / "results" / "xform" / "pers_nets" / "probs")); a = ap.parse_args(); tags = [t for t in a.tags.split(",") if t]
    if a.stage == "compare": stage_compare(tags, a.ref, a.round, a.k)
    elif a.stage == "pair": stage_pair(tags, a.round, a.k)
    elif a.stage == "orders": stage_orders(tags, a.round, a.k)
