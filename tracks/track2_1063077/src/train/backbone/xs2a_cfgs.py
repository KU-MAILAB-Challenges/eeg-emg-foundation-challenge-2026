"""S2 agent a: config registry of the signed slow-path members (name -> cfg). Every config that was ever built stays listed
here so that the number of explored settings can be counted (results/xform/s2/a/build_log.csv has one row per build)."""


def inp(align="ea", q=6, fc=8.0, std="ft", bl="", deriv="all", clip=None, seg=None):
    d = dict(align=align, q=q, fc=fc, std=std)
    if bl: d["bl"] = bl
    if deriv != "all": d["deriv"] = deriv
    if clip: d["clip"] = clip
    if seg: d["seg"] = list(seg)
    return d


def lin(i, clf="lr", **kw): return dict(model="lin", inp=i, clf=clf, **kw)
def net(i, arch, **kw): return dict(model="net", inp=i, arch=arch, **kw)


AUG0 = dict(scale=0.2, shift=1, chdrop=0.1, noise=0.1)
CFGS = {
    # ---- stage L: linear baselines (deterministic, same dump for k0..k2)
    "L_sl8_ea":      lin(inp("ea", 60, None)),                         # = sp_sl8_ea_hp (reproduction check)
    "L_sl8_raw":     lin(inp("raw", 60, None)),
    "L_sl16_ea":     lin(inp("ea", 30, None)),
    "L_sl16_ea_slda": lin(inp("ea", 30, None), "slda"),
    "L_sl8_ea_slda": lin(inp("ea", 60, None), "slda"),
    "L_d20_ea_slda": lin(inp("ea", 6, 8.0), "slda"),                   # 20 Hz samples (80 / channel), LP 8 Hz
    "L_d20_ea_lr":   lin(inp("ea", 6, 8.0)),
    "L_dct8_ea":     lin(inp("ea", 6, 8.0), dct=8),                    # 8 DCT coefficients / channel: 0 - 0.9 Hz
    "L_dct16_ea":    lin(inp("ea", 6, 8.0), dct=16),                   # 0 - 1.9 Hz
    "L_dct32_ea":    lin(inp("ea", 6, 8.0), dct=32),                   # 0 - 3.9 Hz
    "L_dct16_ea_slda": lin(inp("ea", 6, 8.0), "slda", dct=16),
    "L_dct32_ea_slda": lin(inp("ea", 6, 8.0), "slda", dct=32),
    "L_dct16_raw":   lin(inp("raw", 6, 8.0), dct=16),
    "L_sl8_ea_ch":   lin(inp("ea", 60, None, std="ch")),
    "L_sl8_both_ea": lin(inp("ea", 60, None, deriv="both")),
    "L_sl8_ea_dt":   lin(inp("ea", 60, None, bl="dt")),
    "L_sl8_ea_dm":   lin(inp("ea", 60, None, bl="dm")),
    # ---- stage N1: first neural members (20 Hz, LP 8 Hz, EA, per-channel scale, clip 8)
    "N_scn_a":   net(inp("ea", 6, 8.0, std="ch", clip=8), "scn", F=8, H=16, nb=8, drop=0.5, epochs=60, aug=AUG0),
    "N_bil_a":   net(inp("ea", 6, 8.0, std="ch", clip=8), "bil", F=8, nb=8, drop=0.5, epochs=60, aug=AUG0),
    "N_tcn_a":   net(inp("ea", 6, 8.0, std="ch", clip=8), "tcn", H=16, nb=8, L=3, drop=0.5, epochs=60, aug=AUG0),
    "N_gru_a":   net(inp("ea", 6, 8.0, std="ch", clip=8), "gru", F=8, H=16, nb=4, drop=0.5, epochs=60, aug=AUG0),
    # ---- stage N2: personal-head (meta) training: features trained for closed-form session ridge heads
    "N_scn_m":   net(inp("ea", 6, 8.0, std="ch", clip=8), "scn", F=8, H=16, nb=8, drop=0.5, epochs=60, aug=AUG0, meta=dict(w=1.0, flip=0.2)),
    "N_gru_m":   net(inp("ea", 6, 8.0, std="ch", clip=8), "gru", F=8, H=16, nb=4, drop=0.5, epochs=60, aug=AUG0, meta=dict(w=1.0, flip=0.2)),
    "N_bil_m":   net(inp("ea", 6, 8.0, std="ch", clip=8), "bil", F=8, nb=8, drop=0.5, epochs=60, aug=AUG0, meta=dict(w=1.0, flip=0.2)),
    # ---- stage N3: input variants of the scn net
    "N_scn_raw": net(inp("raw", 6, 8.0, std="ch", clip=8), "scn", F=8, H=16, nb=8, drop=0.5, epochs=60, aug=AUG0),
    "N_scn_ft":  net(inp("ea", 6, 8.0, std="ft", clip=8), "scn", F=8, H=16, nb=8, drop=0.5, epochs=60, aug=AUG0),
    "N_scn_30":  net(inp("ea", 4, 12.0, std="ch", clip=8), "scn", F=8, H=16, nb=8, k1=13, k2=7, p1=6, drop=0.5, epochs=60, aug=dict(scale=0.2, shift=2, chdrop=0.1, noise=0.1)),
    "N_scn_lp4": net(inp("ea", 12, 4.0, std="ch", clip=8), "scn", F=8, H=16, nb=8, k1=5, k2=3, p1=2, drop=0.5, epochs=60, aug=dict(scale=0.2, shift=0, chdrop=0.1, noise=0.1)),
    # ---- stage L2: session-adaptive spatial whitening of the slow values (std = wh<shrinkage>)
    "L_sl8_raw_wh":   lin(inp("raw", 60, None, std="wh")),
    "L_sl8_ea_wh":    lin(inp("ea", 60, None, std="wh")),
    "L_sl8_raw_wh2":  lin(inp("raw", 60, None, std="wh0.2")),
    "L_sl16_raw_wh":  lin(inp("raw", 30, None, std="wh")),
    "L_sl4_raw_wh":   lin(inp("raw", 120, None, std="wh")),
    "L_d20_raw_wh":   lin(inp("raw", 6, 8.0, std="wh")),
    "L_dct16_raw_wh": lin(inp("raw", 6, 8.0, std="wh"), dct=16),
    "L_sl8_raw_wh5":  lin(inp("raw", 60, None, std="wh0.5")),
    "L_sl8_raw_wh2p75": lin(inp("raw", 60, None, std="wh0.2p0.75")),
    "L_sl8_raw_wh2p1":  lin(inp("raw", 60, None, std="wh0.2p1")),
    "L_sl8_raw_wh2_slda": lin(inp("raw", 60, None, std="wh0.2"), "slda"),
    "L_sl8_both_wh2": lin(inp("raw", 60, None, std="wh0.2", deriv="both")),
    # ---- stage N4: nets on the slow-whitened raw input (std wh0.2)
    "N_scn_wh":  net(inp("raw", 6, 8.0, std="wh0.2", clip=8), "scn", F=8, H=16, nb=8, drop=0.5, epochs=60, aug=AUG0),
    "N_gru_wh":  net(inp("raw", 6, 8.0, std="wh0.2", clip=8), "gru", F=8, H=16, nb=4, drop=0.5, epochs=60, aug=AUG0),
    "N_bil_wh":  net(inp("raw", 6, 8.0, std="wh0.2", clip=8), "bil", F=8, nb=8, drop=0.5, epochs=60, aug=AUG0),
    "N_scn_wh_m": net(inp("raw", 6, 8.0, std="wh0.2", clip=8), "scn", F=8, H=16, nb=8, drop=0.5, epochs=60, aug=AUG0, meta=dict(w=1.0, flip=0.2)),
    # ---- stage N5: odd-symmetric scn (signed information only)
    "N_odd_a":   net(inp("ea", 6, 8.0, std="ch", clip=8), "scn", odd=True, F=8, H=16, nb=8, drop=0.5, epochs=60, aug=AUG0),
    "N_odd_wh":  net(inp("raw", 6, 8.0, std="wh0.2", clip=8), "scn", odd=True, F=8, H=16, nb=8, drop=0.5, epochs=60, aug=AUG0),
    # ---- final candidates: CPU-deterministic rebuild of N_bil_a (same config; build with --device cpu, OMP_NUM_THREADS=1, --save-model)
    "N_bil_c":   net(inp("ea", 6, 8.0, std="ch", clip=8), "bil", F=8, nb=8, drop=0.5, epochs=60, aug=AUG0),
    "N_bil_wc":  net(inp("raw", 6, 8.0, std="wh0.2", clip=8), "bil", F=8, nb=8, drop=0.5, epochs=60, aug=AUG0),   # = N_bil_wh, CPU-deterministic
}
