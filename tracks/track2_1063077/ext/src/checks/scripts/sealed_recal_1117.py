"""Sealed re-calibration after F2n (2026-11-17): local -> sealed score conversion with three sealed points, and the sealed
time model re-anchored on F2n's Duration 3,685.6 s. Pure arithmetic / Monte Carlo on numbers quoted in
results/tables/sealed_recalibration_1117.md (sources there). CPU only, no data files read. Usage:
    $PY scripts/sealed_recal_1117.py            # prints every number used in the table
"""
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
# 1. Score conversion
# ----------------------------------------------------------------------------------------------------------------------
# sealed (points), local 27-job recording order (official, U, L)
PTS = {"V4L": (81.0, 75.53, 72.78, 81.49), "R2": (81.9, 76.35, 73.10, 83.26), "F2n": (83.2, 78.66, 76.13, 83.71)}


def mix(dU, dL, wU=0.6):
    return wU * dU + (1 - wU) * dL


def conv_user():
    v = PTS["V4L"]
    for k in ("R2", "F2n"):
        s, o, U, L = PTS[k]; dU, dL = U - v[2], L - v[3]; pred = v[0] + mix(dU, dL)
        print(f"user formula {k}: dU {dU:+.2f} dL {dL:+.2f} mix {mix(dU, dL):+.3f} -> pred {pred/100:.4f} obs {s/100:.3f} resid {s - pred:+.3f} pt; realised fraction {(s - v[0]) / mix(dU, dL):.2f}")
    s2, _, U2, L2 = PTS["R2"]; s3, _, U3, L3 = PTS["F2n"]
    m = mix(U3 - U2, L3 - L2); print(f"R2 -> F2n: dU {U3-U2:+.2f} dL {L3-L2:+.2f} mix {m:+.3f}, sealed {s3-s2:+.2f}, realised {(s3-s2)/m:.2f}")


def conv_exact(perturb=0.0):
    """3 points, 3 unknowns: sealed = a + wU U + wL L (rec 27). perturb = rounding of the sealed scores (+-0.05 pt)."""
    res = []
    for e in ([0, 0, 0],) if perturb == 0 else [(a, b, c) for a in (-perturb, perturb) for b in (-perturb, perturb) for c in (-perturb, perturb)]:
        A = np.array([[1, PTS[k][2], PTS[k][3]] for k in ("V4L", "R2", "F2n")]); y = np.array([PTS[k][0] for k in ("V4L", "R2", "F2n")]) + np.array(e)
        res.append(np.linalg.solve(A, y))
    return np.array(res)


def conv_slope():
    """sealed = a + b (0.6 U + 0.4 L): 2 parameters, 1 dof."""
    x = np.array([mix(PTS[k][2], PTS[k][3]) for k in PTS]); y = np.array([PTS[k][0] for k in PTS])
    b, a = np.polyfit(x, y, 1); r = y - (a + b * x); s = np.sqrt((r ** 2).sum() / 1); se = s / np.sqrt(((x - x.mean()) ** 2).sum())
    return a, b, r, s, se


# component deltas (sealed mix 0.6 U + 0.4 L), per local order; [M] sources in the .md
COMP = {
    #           rec: (dU, dL)          run0: (dU, dL)        win: (dU, dL)
    "base R5a2 (uR5@auth16) - V4L": {"rec": (2.16, 1.32), "run0": (2.40, 2.63), "win": (5.08, 3.46)},
    "routing (identity + experts)": {"rec": (0.00, 0.91), "run0": (0.00, 0.91), "win": (0.00, 0.91)},
    "LF6 0.375": {"rec": (0.79, -0.02), "run0": (0.43, -0.04), "win": (0.36, 0.20)},
    "relabel gate": {"rec": (0.40, 0.01), "run0": (0.48, 0.00), "win": (None, 0.00)},
}
R2_FRAMES = {"rec": (0.32, 1.77), "run0": (0.28, 2.57), "win": (-0.46, 1.29)}   # V4L -> R2 (SH0 re-fit)


def components():
    for o in ("rec", "run0", "win"):
        tot = 0.0
        for c, d in COMP.items():
            dU, dL = d[o]
            m = mix(dU, dL) if dU is not None else 0.10      # win relabel: B2 increment +0.10 official (U / L not split)
            tot += m; print(f"  {o:4s} {c:32s} mix {m:+.3f}")
        r2 = mix(*R2_FRAMES[o])
        print(f"  {o:4s} TOTAL F2n - V4L {tot:+.3f} -> {0.810 + tot/100:.4f} (obs 0.832, resid {83.2 - 81.0 - tot:+.2f}); realised F2n {2.2/tot:.2f}, R2 {0.9/r2:.2f} (R2 mix {r2:+.3f})")


def score_pred(seed=33, n=400_000):
    """Next candidates relative to F2n (0.832). Effects are the local rec sealed-mix values times a realisation factor k;
    per-participant noise from the participant SE (x sqrt 2 for ten new participants, reviewer's convention)."""
    g = np.random.default_rng(seed)
    hyp = g.random(n) < 0.5                                       # H-rec vs H-run, equal weight
    k_rec = g.uniform(0.65, 1.0, n); k_run = g.uniform(0.60, 0.80, n)
    bund_rec = mix(0.42, 0.08)                                    # G2 on G1 frame, 27 rec: +0.284 pt
    bund_run = 0.54 * bund_rec                                    # SH0: bundles rec +1.83 -> run0 +0.99
    bund = np.where(hyp, k_rec * bund_rec, k_run * bund_run) + g.normal(0, 0.19 * np.sqrt(2), n)
    seed_rec = mix(-0.02, 0.40)                                   # P-G1a - F2n-form, 27 rec: +0.148 pt
    seedv = np.where(hyp, k_rec * seed_rec, g.uniform(0.0, 0.15, n)) + g.normal(0, 0.4 * 0.40, n)
    out = {}
    for name, d in (("F2n + bundles x1.5", bund), ("F2n + bundles x1.5 + seed", bund + seedv), ("F2n + seed", seedv)):
        s = 83.2 + d; q = np.percentile(s, [5, 50, 95]) / 100
        out[name] = q; print(f"  {name:28s} mean {d.mean():+.2f} pt; sealed 5/50/95 % {q[0]:.4f} / {q[1]:.4f} / {q[2]:.4f}; P(> 0.832) {np.mean(d > 0):.2f}; P(>= 0.8325) {np.mean(d >= 0.05):.2f}")
    return out


# ----------------------------------------------------------------------------------------------------------------------
# 2. Time model
# ----------------------------------------------------------------------------------------------------------------------
D_F2N, D_R2, SD = 3685.6, 3168.0, 0.177       # [M] sealed Durations; log-sd of one run vs another (V4L 2,688 -> 3,210 s)


def time_posterior(seed=34, n=2_000_000, p_on=0.75):
    g = np.random.default_rng(seed)
    on = g.random(n) < p_on
    base = np.where(on, g.uniform(0.788, 0.842, n), g.uniform(0.994, 1.045, n))   # S1 / R2 per-window ratio (jm exclusive timings + LF 14.6-31.2 ms)
    r = np.where(on, np.exp(g.uniform(np.log(0.33), np.log(0.80), n)), np.exp(g.uniform(np.log(0.25), np.log(0.55), n)))  # relabel increment / S1 window
    u = g.uniform(0.40, 0.80, n)
    pred = np.log(D_R2 * base * (1 + u * r))
    w = np.exp(-0.5 * ((np.log(D_F2N) - pred) / SD) ** 2); w /= w.sum()
    return dict(on=on, base=base, r=r, u=u, w=w, g=g)


def wq(x, w, q):
    i = np.argsort(x); c = np.cumsum(w[i]); return np.array([x[i][np.searchsorted(c, qq)] for qq in q])


def time_report(P):
    on, base, r, u, w = P["on"], P["base"], P["r"], P["u"], P["w"]
    ur = u * r; share = ur / (1 + ur)
    print(f"  P(ON | D) {np.sum(w[on]):.2f} (prior 0.75)")
    for lab, msk in (("all", np.ones_like(on)), ("ON", on), ("OFF", ~on)):
        ww = w * msk; ww = ww / ww.sum()
        print(f"  {lab:3s}: u 5/50/95 {np.round(wq(u, ww, [.05, .5, .95]), 2)}  u*r {np.round(wq(ur, ww, [.05, .5, .95]), 3)}  relabel share {np.round(wq(share, ww, [.05, .5, .95]), 3)}"
              f"  relabel s {np.round(D_F2N * wq(share, ww, [.05, .5, .95]))}  S1-part s {np.round(D_F2N * (1 - wq(share, ww, [.95, .5, .05])))}")


def predict(P, g_rl, seed_on, rounds2=False, cheap=False, seed=35, anchor="F2n"):
    """Re-anchored prediction: D_new = 3,685.6 x c_new / c_F2n x run factor (log-sd 0.177). Parameters drawn from the posterior."""
    gg = np.random.default_rng(seed); n = 400_000
    i = gg.choice(len(P["w"]), size=n, p=P["w"]); u, r, base = P["u"][i], P["r"][i], P["base"][i]
    if cheap: g = gg.uniform(0.10, 0.15, n)                       # E2b composite 18.8 ms vs CPU full relabel 142.6-189 ms
    elif g_rl is None: g = np.ones(n)                             # CPU relabel (F2n as shipped)
    else: g = gg.uniform(*g_rl, n)                                # P2: remaining share of the relabel increment
    if rounds2 and not cheap: g = g * gg.uniform(0.70, 0.85, n)   # 3 of 4 fits per window
    s_seed = r * (18.4 / 142.6) * gg.uniform(0.8, 1.4, n) if seed_on else 0.0    # seed adapter cost, same CPU / GPU scaling as the relabel
    c_new = 1 + u * r * g + (1 - u) * s_seed; c_f = 1 + u * r
    if anchor == "F2n":
        D = D_F2N * c_new / c_f * np.exp(gg.normal(0, SD, n))
    else:                                                         # level from both runs (per-run sd 0.125), new run sd 0.125
        s1 = SD / np.sqrt(2); lk = 0.5 * (np.log(D_R2) + np.log(D_F2N / (base * c_f)))
        D = np.exp(lk + np.log(base * c_new) + gg.normal(0, np.sqrt(s1 ** 2 / 2 + s1 ** 2), n))
    return np.median(D), np.mean(D > 3600), np.percentile(D, [10, 90])


CASES = [
    ("F2n as shipped (CPU relabel)", None, False, False, False),
    ("F2n + P2 (GPU relabel)", (0.19, 0.39), False, False, False),
    ("F2n + P2 + seed", (0.19, 0.39), True, False, False),
    ("F2n + P2 + bundles x1.5", (0.19, 0.39), False, False, False),
    ("F2n + P2 + bundles x1.5 + seed  (= F2n+)", (0.19, 0.39), True, False, False),
    ("  ladder 1: drop seed  (= F2n + P2 + bundles)", (0.19, 0.39), False, False, False),
    ("  ladder 2: + relabel rounds 2 (no seed)", (0.19, 0.39), False, True, False),
    ("  ladder 2': rounds 2 with seed", (0.19, 0.39), True, True, False),
    ("  ladder 3: cheap relabel (no seed)", None, False, False, True),
    ("  ladder 3': cheap relabel with seed", None, True, False, True),
    ("F2n + P2 at the optimistic end only (g 0.19)", (0.19, 0.1901), False, False, False),
    ("S1 part only (no relabel at all)", (0.0, 1e-9), False, False, False),
]

if __name__ == "__main__":
    print("== 1. conversion"); conv_user()
    e = conv_exact()[0]; print(f"exact 3-point rec fit: a {e[0]:.2f} wU {e[1]:.3f} wL {e[2]:.3f} (sum {e[1]+e[2]:.3f}, U share {e[1]/(e[1]+e[2]):.2f})")
    ee = conv_exact(0.05); print(f"  with +-0.05 pt rounding of the sealed scores: wU {ee[:,1].min():.3f}..{ee[:,1].max():.3f}, wL {ee[:,2].min():.3f}..{ee[:,2].max():.3f}, sum {(ee[:,1]+ee[:,2]).min():.3f}..{(ee[:,1]+ee[:,2]).max():.3f}")
    a, b, r, s, se = conv_slope(); print(f"slope fit sealed = a + b (0.6U+0.4L): b {b:.3f} (SE {se:.3f}, 1 dof), resid {np.round(r, 3)} pt, s {s:.3f}")
    print("== components"); components()
    print("== score predictions"); score_pred()
    print("== 2. time posterior"); P = time_posterior(); time_report(P)
    print("== predictions (F2n-anchored, log-sd 0.177) | two-anchor variant")
    for lab, grl, sd_on, r2, ch in CASES:
        m, p, q = predict(P, grl, sd_on, r2, ch); m2, p2, _ = predict(P, grl, sd_on, r2, ch, anchor="both")
        print(f"  {lab:48s} median {m:6.0f} s  P(>3600) {100*p:5.1f} %  10-90 % {q[0]:.0f}-{q[1]:.0f}  | two-anchor median {m2:6.0f}  P {100*p2:5.1f} %")
    for p_on in (1.0, 0.0):
        Q = time_posterior(p_on=p_on); print(f"== state forced {'ON' if p_on else 'OFF'}"); time_report(Q)
        for lab, grl, sd_on, r2, ch in [CASES[1], CASES[4], CASES[6], CASES[8], CASES[11]]:
            m, p, q = predict(Q, grl, sd_on, r2, ch); print(f"  {lab:48s} median {m:6.0f} s  P(>3600) {100*p:5.1f} %")
    print(f"bar check: with log-sd {SD} alone, P(>3600) < 10 % needs median <= {3600/np.exp(1.2816*SD):.0f} s")
