"""C6 of the sprint 11/20 packages (agent P; + R2 = P1 + WinPrior2 W 144, rows "R2 …"): predicted sealed duration = scripts/t1_time.py model arithmetic (copied; t1_time.py untouched) with the
W1 A100 calibration x 0.908 (2,824.9 s / 3,111 s; scripts/sprint_c_time.py), plus ONE extra relabel option "cheapm" = the measured in-package cheap-relabel
increment 19.37 / 105.23 (scripts/d1v2_time.py --relabel cheapm), because sprint_c_time.py notes that "cheap" U(0.10, 0.15) is slightly optimistic for RLGf.
Head ms: (a) agent C's convention 8.85 x 6.00 / 8.69 x 6.65 / 6.26 (dbp from replay logs), (b) the in-package head timer of the package's round run
(rhtime_<T>R.json ms_mean), when present, scaled like the base row (H1S round run 6.71 ms <-> model a10 9.40 ms) — reported side by side.
  python -B scripts/sprint_pkg_time.py  -> work/legacy/track2_local/sprint_pkg/runs/time.json (printed)"""
import sys
sys.dont_write_bytecode = True
import importlib.util, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; RUNS = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/sprint_pkg/runs')); SCALE = 2824.9 / 3111.0
# R2 (p3) = P1 + WinPrior2 W 144: extra ms per window of the package's _WP2Adapter.step at W 144 vs W 36 (micro-benchmark 11/20 21:30 KST, loaded host,
# 1 thread: median 0.103 vs 0.048 ms -> +0.06, rounded up); everything else as P1.
WP2_144_EXTRA = 0.06


def model(rows, n_win=20100, ms_g=3.11, ms_seed=15.3, scale=1.0):
    spec = importlib.util.spec_from_file_location("rc", ROOT / "scripts/sealed_recal_1117.py"); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    P = R.time_posterior(); out = {}
    for sd in (R.SD,):
        gg = np.random.default_rng(35); n = 400_000; i = gg.choice(len(P["w"]), size=n, p=P["w"]); u, r = P["u"][i], P["r"][i]
        s1 = R.D_F2N / (1 + u * r); f = np.exp(gg.normal(0, sd, n)); fs = gg.uniform(0.8, 1.4, n); res = {}
        gg2 = np.random.default_rng(36); g_p2 = gg2.uniform(0.19, 0.39, n); g_ch = gg2.uniform(0.10, 0.15, n)
        for c in rows:
            g = {0: 0.0, "cpu": 1.0, 1: 1.0, "p2": g_p2, "p2m": 60.59 / 105.23, "p2m5": 60.59 / 105.23 * 5 / 3, "cheap": g_ch, "cheapm": 19.37 / 105.23}[c.get("rlg", 0)]
            core = s1 * (1 + g * u * r + c.get("seed", 0) * (1 - u) * r * (ms_seed / 142.6) * fs)
            add = n_win * (c.get("g", 1) * ms_g + c.get("wp2", 0) * 0.025 + c.get("extra_ms", 0) + c.get("ms_head", 0) * (u + (1 - u) * c.get("f_pre", 0.114))) / 1000
            D = (core + add) * f * scale
            res[c["name"]] = dict(median=round(float(np.median(D)), 0), p_gt_3600=round(float(np.mean(D > 3600)), 4), p_gt_4800=round(float(np.mean(D > 4800)), 4),
                                  p90=round(float(np.percentile(D, 90)), 0))
        out[f"log-sd {sd:g}"] = res
    return out


def main():
    msC = {"a10": 8.85 * 6.65 / 6.26, "dbp": 8.85 * 6.00 / 8.69 * 6.65 / 6.26}
    H1S_PKG = 6.7126                                                             # wgkh1s in-package head ms (wgk_seed_gate_score.json C6), a10
    rows = [dict(name="B (wgkh1s)", g=1, seed=1, wp2=1, rlg=0, ms_head=msC["a10"], extra_ms=0.78),
            dict(name="P2 = B + RLGf + dbp (cheap, C)", g=1, seed=1, wp2=1, rlg="cheap", ms_head=msC["dbp"], extra_ms=0.78),
            dict(name="P2 = B + RLGf + dbp (cheapm, measured)", g=1, seed=1, wp2=1, rlg="cheapm", ms_head=msC["dbp"], extra_ms=0.78),
            dict(name="P1 = B + RLG + dbp (p2m)", g=1, seed=1, wp2=1, rlg=1 and "p2m", ms_head=msC["dbp"], extra_ms=0.78),
            dict(name="R2 = P1 + WP2 W144 (p2m)", g=1, seed=1, wp2=1, rlg="p2m", ms_head=msC["dbp"], extra_ms=0.78 + WP2_144_EXTRA)]
    meas = {}
    for key, T in (("p2", "P2R"), ("p1", "P1R"), ("p3", "R2R")):
        f = RUNS / key / "rnd" / f"rhtime_{T}.json"
        if f.exists():
            ms = json.loads(f.read_text()).get("ms_mean"); meas[key] = ms
            if ms:
                msm = msC["a10"] * ms / H1S_PKG; rl = "cheapm" if key == "p2" else "p2m"; lab = "R2" if key == "p3" else key.upper()
                rows.append(dict(name=f"{lab} head ms in package {ms:.2f} ({rl})", g=1, seed=1, wp2=1, rlg=rl, ms_head=msm, extra_ms=0.78 + (WP2_144_EXTRA if key == "p3" else 0.0)))
    o = dict(calibrated=model(rows, scale=SCALE), uncalibrated_median={k: v["median"] for k, v in model(rows)["log-sd 0.177"].items()}, head_ms_model=msC, head_ms_in_package=meas)
    RUNS.mkdir(parents=True, exist_ok=True); (RUNS / "time.json").write_text(json.dumps(o, indent=1)); print(json.dumps(o, indent=1))


if __name__ == "__main__":
    main()
