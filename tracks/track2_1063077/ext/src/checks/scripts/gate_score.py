"""Scores the gate-loader checks (results/tables/gate_package.md): gate OFF via the new loader vs the source package (round BR / 14 sessions D of d1b),
gate ON P2 vs gate ON CPU (round), timers (adapter ms per window from run_*.json, in-package head and G timers), and the logic-test JSON when present.
  python -B scripts/gate_score.py --runs work/legacy/track2_local/gate/runs/d1rlg [--src-runs work/legacy/track2_local/d1v2/runs/d1b]"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

PC = ["post0", "post1", "post2"]


def load(d, t):
    f = Path(d) / f"preds_{t}.csv"
    if not f.exists(): return None
    o = dict(T=pd.read_csv(f, dtype={"subject": str, "session": str}))
    for k, fn in (("run", f"run_{t}.json"), ("rht", f"rhtime_{t}.json"), ("sgt", f"sgtime_{t}.json")):
        p = Path(d) / fn; o[k] = json.loads(p.read_text()) if p.exists() else None
    h = Path(d) / f"rh_{t}.npz"; o["rh"] = np.load(h) if h.exists() else None
    return o


def cmp(a, b):
    if a is None or b is None: return None
    A, B = a["T"], b["T"]; assert len(A) == len(B) and (A.onset.values == B.onset.values).all()
    S = dict(n=int(len(A)), decisions_differing=int((A.pred.values != B.pred.values).sum()), max_abs_final_post=float(np.abs(A[PC].values - B[PC].values).max()))
    if a["rh"] is not None and b["rh"] is not None: S["max_abs_head_p"] = float(np.abs(a["rh"]["p"] - b["rh"]["p"]).max())
    return S


def timers(o):
    if o is None: return None
    r = o["run"] or {}
    return dict(adapter_ms_per_window=r.get("adapter_ms_per_window"), ms_per_window=r.get("ms_per_window"), wall_ms_median=r.get("wall_ms_median"), host_load=[r.get("host_load_start"), r.get("host_load_end")],
                head_ms_mean=(o["rht"] or {}).get("ms_mean"), head_active=(o["rht"] or {}).get("active"), G_ms_mean=(o["sgt"] or {}).get("ms_mean"), official=r.get("official"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--src-runs", default=__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/d1v2/runs/d1b')); a = ap.parse_args()
    R, S0 = Path(a.runs), Path(a.src_runs)
    GRC, GRP, GROFF, GOFF14 = load(R / "rcpu", "GRC"), load(R / "rp2", "GRP"), load(R / "roff", "GROFF"), load(R / "off14", "GOFF14")
    BR, D14 = load(S0 / "rnd", "BR"), load(S0 / "pair", "D")
    out = dict(gate_off_round_vs_source=cmp(GROFF, BR), gate_off_14_vs_source=cmp(GOFF14, D14), gate_on_p2_vs_cpu_round=cmp(GRP, GRC), gate_on_cpu_vs_gate_off_round=cmp(GRC, GROFF),
               timers=dict(GRC=timers(GRC), GRP=timers(GRP), GROFF=timers(GROFF), BR=timers(BR)))
    lg = R / "logic_GRC.json"
    if lg.exists(): out["logic_vs_scored_rlg_replay"] = json.loads(lg.read_text())
    (R / "gate_score.json").write_text(json.dumps(out, indent=1, default=str)); print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
