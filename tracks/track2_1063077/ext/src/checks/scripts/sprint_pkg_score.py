"""Gate scorer of the sprint 11/20 packages (agent P): p2 = wgkh1s_rlgf_dbp_jm (B + RLGf + dbp), p1 = wgkh1s_rlg_dbp_jm (B + RLG + dbp),
p3 = wgkh1s_rlg_dbp_w144_jm (R2 = P1 + WinPrior2 W 144; C2 against the WP2_144 replay; + vs_p1: decisions differing from P1 on s14 / rnd / off14).
  C2  round logic (scripts/sprint_pkg_logic.py: package inputs into the scored replay code, --rlg + --t1 dbp): decisions differing, split into the documented
      pre-T0 rule window set (never-identified sessions, windows < 10: package = base pipeline, replay = relabel output) and elsewhere; head p max.
      + info: package round decisions vs agent C's scored replay table results/s2/preds/<tag>/rec/k0_p1.csv (stored member dumps, float16 input gap).
  C4  gate off + base head config (check/off_a10) vs wgkh1s's 14-session run H1S14 (must be 0 decisions, 0.0).
  C5  pre-flight / short docker job states + short docker JSON (passed, score); 14-session official score of the shipped config (sanity; public = training data).
  C6  scripts/sprint_pkg_time.py (re-run here with the in-package head timers when present).
  python -B scripts/sprint_pkg_score.py -> work/legacy/track2_local/sprint_pkg/runs/score.json (printed)"""
import sys
sys.dont_write_bytecode = True
import importlib.util, json, subprocess
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
def _m(n, p): s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
GS = _m("gs", ROOT / "scripts/gate_score.py")
RUNS = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/sprint_pkg/runs')); Q = ROOT / "queue"; PLC = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/k0g/platform_like'))
H1S14 = (__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/wgk/runs/wgkh1s/s14'), "H1S14")
TAG = "R5srt+vB1.5sR5a2+LF0.5+LFXgsgtop4@0.75+LFXsgw43@0.125+RH2@0.5+WP2_{W}-0.5+T1dbp+{rl}+PMo0.2"
PKG = {"p2": ("wgkh1s_rlgf_dbp_jm", "P2", "RLGf", 36), "p1": ("wgkh1s_rlg_dbp_jm", "P1", "RLG", 36),
       "p3": ("wgkh1s_rlg_dbp_w144_jm", "R2", "RLG", 144)}   # R2 = P1 + WinPrior2 W 144 (scripts/build_sprint_pkg.py --which rlgw144); + vs-P1 comparisons
VS = {"p3": ("p1", "P1")}


def job(name):
    for nm in (name.replace("spk_", "spk3_", 1), name.replace("spk_", "spk2_", 1), name):
        r = _job(nm)
        if r is not None and not (r["state"] == "failed" and nm.startswith("spk_")): return r
    return _job(name)


def _job(name):
    for st in ("done", "failed", "running", "pending"):
        f = Q / st / f"{name}.json"
        if f.exists():
            d = json.loads(f.read_text()); h = (d.get("history") or [{}])[-1]
            return dict(state=st, exit_code=h.get("exit_code", d.get("exit_code")), started=d.get("started_at"), finished=d.get("finished_at"), log=d.get("log"))
    return None


def rnd_vs_table(o, tag):
    f = ROOT / "results/s2/preds" / tag / "rec/k0_p1.csv"
    if o is None or not f.exists(): return None
    T = o["T"]; R = pd.read_csv(f).set_index("row").loc[T.row.values]; d = T.pred.values != R.prediction.values
    return dict(n=int(len(T)), decisions_differing=int(d.sum()), sessions=sorted(set((T.subject.astype(str) + "_s" + T.session.astype(str)).values[d])),
                note="info: package round inputs vs the replay's stored member dumps differ by float16-level gaps (see logic input_gap); the logic test is the code check")


def main():
    out = {}
    for key, (name, T, rl, W) in PKG.items():
        d = RUNS / key; o = {"package": name}
        lg = d / f"logic_{T}R.json"
        if lg.exists():
            L = json.loads(lg.read_text())
            o["C2"] = {k: L.get(k) for k in ("logic_decisions_differing", "gate_before_T0", "logic_head_p_max_abs", "head_active_equal", "head_active", "head_fits", "fired", "t1_kw", "head_kw", "input_gap_vs_stored_dumps")}
            g = L["gate_before_T0"]; o["C2"]["pass"] = bool(g["decisions_differing_elsewhere"] == 0 and L["logic_head_p_max_abs"] <= 1e-6)
        R = GS.load(d / "rnd", f"{T}R"); o.setdefault("C2", {})["round_vs_C_replay_table"] = rnd_vs_table(R, TAG.format(W=W, rl=rl))
        if R is not None: o["C2"]["round_official"] = (R["run"] or {}).get("official"); o["C2"]["round_adapter_chain"] = (R["run"] or {}).get("adapter_chain")
        OFF = GS.load(d / "off14", f"{T}OFF"); B = GS.load(*H1S14)
        o["C4"] = dict(gate_off_a10_vs_wgkh1s_14=GS.cmp(OFF, B) if OFF and B else None)
        if o["C4"]["gate_off_a10_vs_wgkh1s_14"] is not None:
            c = o["C4"]["gate_off_a10_vs_wgkh1s_14"]; o["C4"]["pass"] = bool(c["decisions_differing"] == 0 and c["max_abs_final_post"] == 0.0)
        S14 = GS.load(d / "s14", f"{T}14")
        sj = PLC / f"PROTEUS_{name}_short.json"
        o["C5"] = dict(pre=job(f"spk_{key}_pre"), short=job(f"spk_{key}_short"), short_json={k: v for k, v in json.loads(sj.read_text()).items() if k in ("sha256", "passed", "run1_exit", "run2_exit", "score", "seconds", "cause")} if sj.exists() else None,
                       s14_official=(S14["run"] or {}).get("official") if S14 else None, s14_adapter_chain=(S14["run"] or {}).get("adapter_chain") if S14 else None,
                       s14_vs_wgkh1s=GS.cmp(S14, B) if S14 and B else None)
        o["timers"] = {x: GS.timers(v) for x, v in (("rnd", R), ("s14", S14), ("off14", OFF)) if v is not None}
        if key in VS:   # package vs its parent package (same 14 sessions / same round): expect only the WinPrior2 W effect
            vk, vT = VS[key]; V = {}
            for x, mine, (dd, tt) in (("s14", S14, ("s14", f"{vT}14")), ("rnd", R, ("rnd", f"{vT}R")), ("off14", OFF, ("off14", f"{vT}OFF"))):
                other = GS.load(RUNS / vk / dd, tt); c = GS.cmp(mine, other) if mine and other else None
                if c is not None:
                    A, B = mine["T"], other["T"]; dm = A.pred.values != B.pred.values; ss = (A.subject.astype(str) + "_s" + A.session.astype(str)).values
                    c["per_session"] = {s: int(dm[ss == s].sum()) for s in pd.unique(ss) if dm[ss == s].any()}
                    if "truth" in A.columns:
                        y = A["truth"].values; c["acc_mine"] = float((A.pred.values == y).mean()); c["acc_parent"] = float((B.pred.values == y).mean())
                        c["official_mine"] = (mine["run"] or {}).get("official"); c["official_parent"] = (other["run"] or {}).get("official")
                V[x] = c
            o[f"vs_{vk}"] = V
        out[key] = o
    r = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/sprint_pkg_time.py")], capture_output=True, text=True, cwd=str(ROOT))
    out["C6"] = json.loads(r.stdout) if r.returncode == 0 else dict(error=r.stderr[-2000:])
    (RUNS / "score.json").write_text(json.dumps(out, indent=1, default=str)); print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
