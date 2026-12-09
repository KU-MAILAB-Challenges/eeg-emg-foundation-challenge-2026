"""p1pers screening (fast mode = p1-p3 x k0-k2, 9 jobs) and final (pre-registered) evaluation. Driven by xp1_pers.py.
Stage A: PHead alone (coordinate ascent, one factor at a time).  Stage B: PEns reliability alone.  Stage C: GCls alone.
Stage D: combinations of the stage winners (+ feedback variants).  Objective = mean paired delta vs v4a (official score), ties by wins.
Outputs: results/xform/p1pers/screen_log.txt, screen_jobs_<stage>.csv (per job), screen_summary_<stage>.csv, best_<stage>.json."""
import copy, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import xp1_pers as P

OUT = P.OUT; LOG = OUT / "screen_log.txt"


def log(m):
    OUT.mkdir(parents=True, exist_ok=True); print(m, flush=True)
    with open(LOG, "a") as f: f.write(time.strftime("%H:%M:%S ") + m + "\n")


def evaluate(cfgs, jobs, workers, tag):
    cfgs = [{}] + [c for c in cfgs if P.cfg_name(c) != "v4a"]; df = P.run(cfgs, jobs, workers); S = P.summary(df)
    jf = OUT / f"screen_jobs_{tag}.csv"; df.to_csv(jf, mode="a", header=not jf.exists(), index=False); return df, S


def ascent(block, default, factors, jobs, workers, tag, fixed=None, sweeps=2):
    """coordinate ascent over `factors` (dict name -> levels) of the kw block `block` ('head' | 'rel' | 'gcls'); `fixed` = other blocks."""
    cur = dict(default); hist = []
    def mk(kw): c = dict(fixed or {}); c[block] = kw; return c
    for sw in range(sweeps):
        changed = False
        for fac, levels in factors.items():
            cands = [mk({**cur, fac: v}) for v in levels]; df, S = evaluate(cands, jobs, workers, tag); S = S[S.cfg != "v4a"]
            S["sweep"] = sw; S["factor"] = fac; S["level"] = [str(v) for v in levels]; hist.append(S)
            best = S.sort_values(["delta", "wins"], ascending=False).iloc[0]; v = levels[int(np.where(S.level.values == best.level)[0][0])]
            log(f"[{tag}] sweep {sw} {fac}: " + " ".join(f"{l}:{d:+.3f}({w})" for l, d, w in zip(S.level, S.delta, S.wins)) + f" -> {v} (cur {cur[fac]})")
            if v != cur[fac] and best.delta > S[S.level == str(cur[fac])].delta.iloc[0] + 1e-9: cur[fac] = v; changed = True
        if not changed: break
    H = pd.concat(hist); H.to_csv(OUT / f"screen_summary_{tag}.csv", index=False); return cur, H


A_DEFAULT = dict(kinds=("jmnet", "xf"), lam=0.3, every=5, label="ensR", target="soft", wconf=None, balance="sink", mix=0.5, warm=20, center=True)
A_FACTORS = {"label": ["ens", "ensR", "ensRp"], "wconf": [None, "maxp", "ent", "thr:0.5", "thr:0.6", "agr:0.5", "agr:0.6", "agr:0.7", "agrw", "agrp", "top:0.5"],
             "target": ["soft", "hard"], "balance": [None, "sink"], "lam": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0], "mix": [0.25, 0.5, 0.75, 0.9],
             "warm": [10, 20, 30, 45], "every": [1, 5, 10], "kinds": [("jmnet", "xf"), ("jmnet", "xf", "fbcnet"), ("jmnet",), ("xf",)], "center": [True, False]}
B_DEFAULT = dict(beta=1.0, n0=20.0, a0="mean", mode="ratio", wconf=None, label="ens", level="member")
B_FACTORS = {"beta": [0.5, 1.0, 2.0, 4.0, 8.0], "mode": ["ratio", "logodds"], "n0": [5.0, 20.0, 60.0], "wconf": [None, "thr:0.5", "agr:0.6", "maxp"], "label": ["ens", "ensR"], "level": ["member", "group"]}
RJM = ("R_fx:2", "R_fx:3", "R_fxb:2", "R_fxb:3", "R_fxc:2", "R_fxc:3", "R_focal")
C_DEFAULT = dict(members=("jmnet",), lam=0.3, every=5, label="ensR", target="soft", wconf=None, balance="sink", vote=0.5, warm=20, center=True)
C_FACTORS = {"members": [("jmnet",), ("xf",), ("jmnet", "xf"), RJM, ("jmnet", "xf", "fbcnet")], "vote": [0.25, 0.5, 1.0, 2.0, 4.0], "lam": [0.1, 0.3, 1.0, 3.0],
             "label": ["ens", "ensR", "ensRp"], "wconf": [None, "agr:0.6", "thr:0.5", "maxp"], "target": ["soft", "hard"], "balance": [None, "sink"], "warm": [10, 20, 30]}


def screen(stage, workers):
    jobs = P.FAST; log(f"=== stage {stage} on {len(jobs)} fast jobs")
    if stage == "A":
        best, H = ascent("head", A_DEFAULT, A_FACTORS, jobs, workers, "A"); json.dump(best, open(OUT / "best_A.json", "w"), indent=1, default=str); log(f"best A: {best}")
    elif stage == "B":
        best, H = ascent("rel", B_DEFAULT, B_FACTORS, jobs, workers, "B"); json.dump(best, open(OUT / "best_B.json", "w"), indent=1, default=str); log(f"best B: {best}")
    elif stage == "C":
        best, H = ascent("gcls", C_DEFAULT, C_FACTORS, jobs, workers, "C"); json.dump(best, open(OUT / "best_C.json", "w"), indent=1, default=str); log(f"best C: {best}")
    elif stage == "D":
        bA = json.load(open(OUT / "best_A.json")); bB = json.load(open(OUT / "best_B.json")); bC = json.load(open(OUT / "best_C.json"))
        for b in (bA, bC):
            for key in ("kinds", "members"):
                if key in b: b[key] = tuple(b[key])
        cands = [dict(head=bA), dict(rel=bB), dict(gcls=bC), dict(head=bA, rel=bB), dict(head=bA, gcls=bC), dict(rel=bB, gcls=bC), dict(head=bA, rel=bB, gcls=bC),
                 dict(head={**bA, "label": "self"}, fb=True), dict(head={**bA, "label": "self"}, rel=bB, gcls=bC, fb=True), dict(gcls={**bC, "label": "self"}, fb=True),
                 dict(head={**bA, "mix": 0.75}, gcls=bC), dict(head=bA, gcls={**bC, "vote": bC["vote"] / 2}), dict(head={**bA, "every": 1}, gcls={**bC, "every": 1})]
        df, S = evaluate(cands, jobs, workers, "D"); S.to_csv(OUT / "screen_summary_D.csv", index=False); P.show(S); log("stage D done")
    elif stage == "E":                                                   # extra: finer neighbourhood of the stage-D winner
        cands = extra_cfgs(); df, S = evaluate(cands, jobs, workers, "E"); S.to_csv(OUT / "screen_summary_E.csv", index=False); P.show(S); log("stage E done")


def extra_cfgs():
    f = OUT / "extra_cfgs.json"
    return [c for c in json.load(open(f))] if f.exists() else []


def final_cfgs():
    """the pre-registered configurations (results/xform/p1pers/prereg.json), written by hand after the fast mode."""
    D = json.load(open(OUT / "prereg.json")); out = []
    for name, c in {**D["configs"], **D.get("secondary_report_only", {})}.items():        # secondaries: report only, never adopted
        c = copy.deepcopy(c)
        for blk, key in (("head", "kinds"), ("gcls", "members")):
            if c.get(blk) and key in c[blk]: c[blk][key] = tuple(c[blk][key])
        c["_name"] = name; out.append(c)
    return out


def final(workers):
    cfgs = final_cfgs(); names = {P.cfg_name({k: v for k, v in c.items() if k != "_name"}): c["_name"] for c in cfgs}; cfgs = [{k: v for k, v in c.items() if k != "_name"} for c in cfgs]
    log(f"=== FINAL: {len(cfgs)} pre-registered configs on held-out p4-p9 (18 jobs) and all 27: {names}")
    df = P.run([{}] + cfgs, P.ALL, workers); df["part"] = df.r.map(lambda r: "fast" if int(r[1:]) <= 3 else "held"); df["name"] = df.cfg.map(lambda c: names.get(c, c))
    out = []
    for part, sub in (("fast", df[df.part == "fast"]), ("held", df[df.part == "held"]), ("all27", df)):
        S = P.summary(sub); S.insert(0, "part", part); S.insert(1, "name", S.cfg.map(lambda c: names.get(c, c))); out.append(S)
    R = pd.concat(out); df.to_csv(OUT / "final_jobs.csv", index=False); R.to_csv(OUT / "final_summary.csv", index=False)
    P.show(R, ["part", "name", "jobs", "score", "delta", "se", "wins", "losses", "dU", "dL", "dacc"])
    # per-seed-set held-out deltas (for the SE) and per-round
    b = df[df.cfg == "v4a"].set_index(["k", "r"]).s
    for c in df.cfg.unique():
        if c == "v4a": continue
        g = df[df.cfg == c].set_index(["k", "r"]).s; d = 100 * (g - b)
        held = d[[int(r[1:]) >= 4 for _, r in d.index]]
        log(f"{names.get(c, c)}: held per seed set " + " ".join(f"k{k}:{v:+.3f}" for k, v in held.groupby(level=0).mean().items()) + " | per round " + " ".join(f"{r}:{v:+.3f}" for r, v in d.groupby(level=1).mean().items()))
    return R
