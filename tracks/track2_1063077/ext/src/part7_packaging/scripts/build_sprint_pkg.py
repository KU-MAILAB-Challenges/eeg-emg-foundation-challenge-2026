"""Sprint 11/20 sealed candidates (agent P; docs/prereg/SPRINT_1120.md): base B = H1 + seed (r5a2_lf6_k0g475_fast_wgkh1s_jm, ZIP 24054dd7…, NOT modified)
+ the relabel gate on the full member table (RLG 3 rounds or RLGf = 1 round, PHead2 refit every 5) + the T1 RawHead-v2 variant `dbp` (band-power
features only; refit interval = the module default 20, as in the scored replay: t1_heads.VARIANTS["dbp"] = {kinds: "bp"}, no `every`).
  --which rlg   -> wgkh1s_rlg_dbp_jm   (P1 = B + RLG + dbp; replay tag …+T1dbp+RLG+PMo0.2)
  --which rlgf  -> wgkh1s_rlgf_dbp_jm  (P2 = B + RLGf + dbp; replay tag …+T1dbp+RLGf+PMo0.2)
  --which rlgw144 -> wgkh1s_rlg_dbp_w144_jm (R2 = P1 + WinPrior2 W 144 instead of 36, gamma 0.5; replay tag …+WP2_144-0.5+T1dbp+RLG+PMo0.2). Only
                   lcm_lf_config.json "winprior2" W (+ README section H / Solver name / RECEIPT / manifest) differs from P1; the round folders carry W 144;
                   off_a10 additionally takes the base's lcm_lf_config.json (W 36), so C4 still compares with wgkh1s (H1S14).
New files: lcm_gate.py (= src/track2_lcm/pkg_lcm_gate.py a91cacdd…, the file of every checked gate package), lcm_gate_config.json, xt3_ops.py (jm, c144ab46…),
lcm_rlg_gpu.py (e8141399…), lcm_t1.py (NEW: the T1 head class = scripts/t1_heads.py `make` copied verbatim + a loader `prep` that, when lcm_rh2_config.json
has "kinds" != "all", swaps lcm_rh2.register / insert_after_phead exactly as t1_heads.install does in the replay). Changed: lcm_rh2_config.json (every 20,
kinds "bp"), submission.py (loader + Solver name), README (sections J, K; I / W statements), RECEIPT, manifest. lcm_rh2.py is UNCHANGED (c41625bf…).
Check folders (not shipped) under <out>/check:
  round_k0_p1      the base's round folder + this package's code / configs (PMo off as in the base round folder)  -> C2 round logic
  round_k0_p1_cpu  the same with relabel_gpu false
  off_a10          the package with the gate disabled and the base's lcm_rh2_config.json (every 10, no kinds)        -> C4: must equal wgkh1s (H1S14)
  python -B scripts/build_sprint_pkg.py --which rlgf|rlg|rlgw144"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, json, os, re, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; PK = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages'))
BASE_NAME = "r5a2_lf6_k0g475_fast_wgkh1s_jm"; BASE = PK / BASE_NAME / BASE_NAME; BASE_ZIP = PK / BASE_NAME / f"PROTEUS_{BASE_NAME}.zip"
BASE_SHA = "24054dd7be86ca911c48caf8c632e45edda757cf058231174805aad8b7f35b6a"
P2 = PK / "r5a2_lf6_rlg_p2/r5a2_lf6_rlg_p2"; XT3_SHA = "c144ab468327f9a44f9cf9d047b4f5e28aa15d1ed104b5a8dafd2fab0cdac182"; RLG_SHA = "e8141399ffd967f9da525967200a4e6060cc4483f451076d1f11af41507cf767"
GATE_SHA = "a91cacdd5d52d6d7b11bf7d0b20caade820ee6d8247e02ad01247eb88a0fa9a9"; RH2_SHA = "c41625bf945cb621cbc338ac4a1ab267b538a6997ad4862508eaf9d4668ef8e2"
NAMES = {"rlg": "wgkh1s_rlg_dbp_jm", "rlgf": "wgkh1s_rlgf_dbp_jm", "rlgw144": "wgkh1s_rlg_dbp_w144_jm"}
GCFG = {"rlg": dict(rounds=3, every=0, tag="RLG"), "rlgf": dict(rounds=1, every=5, tag="RLGf"), "rlgw144": dict(rounds=3, every=0, tag="RLG", wp2_W=144)}
WP2_BASE = {"W": 36, "gamma": 0.5}
T1_VARIANT = "dbp"


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def sub1(t, old, new):
    assert t.count(old) == 1, ("anchor not unique / missing", old[:100], t.count(old)); return t.replace(old, new)


def wrap_call(s, fn, outer, args=", d, meta"):
    i = s.index(fn + "("); j = i + len(fn); depth = 0
    for k in range(j, len(s)):
        depth += s[k] == "("; depth -= s[k] == ")"
        if depth == 0: break
    return s[:i] + f"{outer}({s[i:k + 1]}{args})" + s[k + 1:]


T1_HEAD = '''"""RawHead v2 variant heads (shipped as `lcm_t1.py`; scripts/build_sprint_pkg.py, sprint 11/20). `make` below is scripts/t1_heads.py `make` of the team
repository COPIED VERBATIM (the class the scored replays used); `lcm_rh2.py` itself is unchanged.
prep(m, d, meta): reads `kinds` (default "all") from lcm_rh2_config.json. "all" -> nothing changes (lcm_rh2's own head class). Otherwise it does what
t1_heads.install does in the replay: lcm_rh2.register registers the variant class as tta_core.OPS["LcmRH2"], and lcm_rh2.insert_after_phead passes
`kinds` in the head operator's keywords. Must be called BEFORE lcm_rh2.wrap (submission.py: lcm_rh2.wrap(lcm_t1.prep(...), d, meta)); returns m unchanged.
kinds "bp" (this ZIP): the head's features are only the log variances of the 4 bands (4-8 / 8-13 / 13-30 / 30-45 Hz) per channel; everything else
(prefix z-score, PCA 20, shrinkage LDA, Sinkhorn consensus targets, temperature, agreement mix, routing latch) is the module's."""
import json, sys, time
from pathlib import Path
import numpy as np

'''

T1_TAIL = '''

def prep(m, d, meta):
    cfg = json.loads((Path(d) / "lcm_rh2_config.json").read_text()); kinds = str(cfg.get("kinds", "all"))
    if not cfg.get("enabled", True) or kinds == "all": return m
    assert kinds in ("ts", "bp", "raw", "mh"), kinds
    import lcm_rh2 as RH, tta_core as T
    if not hasattr(RH, "_lcm_t1_orig"): RH._lcm_t1_orig = (RH.register, RH.insert_after_phead)
    reg0, ins0 = RH._lcm_t1_orig
    cls = T.OPS.get("LcmRH2")
    if cls is None or getattr(cls, "_lcm_t1_kinds", None) != kinds:
        cls = type("LcmRH2", (make(RH, T), T.Op), {"_lcm_t1_kinds": kinds})
    T.OPS["LcmRH2"] = cls

    def register(T_):
        T_.OPS["LcmRH2"] = cls; return cls
    RH.register = register; RH.insert_after_phead = lambda spec, kw: ins0(spec, {**kw, "kinds": kinds})
    print("[lcm] RawHead v2 variant: kinds %s, every %s" % (kinds, cfg.get("every")), file=sys.stderr, flush=True)
    return m
'''


def t1_source():
    s = (ROOT / "scripts/t1_heads.py").read_text(); i = s.index("def make(RH, T):"); j = s.index("\n\ndef install(")
    mk = s[i:j].rstrip("\n") + "\n"; assert "self.kw.get" in mk and 'g("kinds", "all")' in mk
    return T1_HEAD + mk + T1_TAIL, mk


SEC_J = ("\n## J. Relabel gate on the full member table (`lcm_gate.py`, `lcm_gate_config.json`, `xt3_ops.py`, `lcm_rlg_gpu.py`)\n"
         "- jm's relabel gate (as in jm's / our earlier F2n and P2 packages): for sessions that the known-participant routing does NOT identify, the adaptation "
         "pipeline is replaced by the same pipeline with jm's relabel operator (`xt3_ops.PHead2`, jm's file): after the usual fit of the personal heads, the "
         "leave-one-out posteriors of the heads on the delivered windows are computed in closed form; the pseudo-label posterior of every delivered window becomes "
         "0.5 x the ensemble consensus + 0.5 x the heads' leave-one-out posterior, the targets are recomputed and the heads refitted ({rounds}{every}); the "
         "prototype step uses lam 3.0. Pseudo-labels come only from the model's own outputs on the delivered windows of the current session; no true label is used.\n"
         "- Gate rule: per session both pipelines see every window until the routing first identifies the session (window index >= 10 and posterior of the top "
         "public participant >= 0.5); from that window on the session stays on the routed pipeline and the relabel pipeline is no longer stepped. A session that "
         "is never identified uses the relabel pipeline's output from window 10 on. Causal, label-free, reset per session.\n"
         "- Here the gate is installed by `lcm_gate.py` AFTER all vote-only members are added, so both pipelines see every member (the ensemble, LF6, the "
         "path-signature members and the RawHead v2 member). The RawHead v2 member's in-session classifier (sections I and K) learns from the relabel pipeline's "
         "consensus; it is uniform from the first identified window on, as in section I.\n"
         "- GPU form of the relabel operator (`lcm_rlg_gpu.PHead2G`, a subclass of `xt3_ops.PHead2`): the kernel-ridge fits of one fit step are solved together "
         "in one batched float64 call on the GPU; same arithmetic, self-test at load (1e-9), any GPU error -> the CPU operator for that fit (after three, for the "
         "run). This ZIP: `relabel_gpu` true.\n")
SEC_K = ("\n## K. RawHead v2 on band-power features (`lcm_t1.py`; `kinds` in `lcm_rh2_config.json`)\n"
         "- In this ZIP the RawHead v2 member of section I uses ONLY the band-power part of its features: the log variances in 4–8 / 8–13 / 13–30 / 30–45 Hz of every "
         "channel (`kinds` \"bp\"). The covariance tangent-space features and the < 4 Hz time-bin means of section I are not used. Everything else is as described "
         "in section I: prefix z-score, PCA to 20 dimensions, shrinkage LDA, label-free Sinkhorn-balanced consensus targets, temperature matching, agreement mix, "
         "uniform from the first routed window on, refit after 20, 40, 60, … windows (`every` 20).\n"
         "- Code: `lcm_t1.py` (lcm) holds the head class for this setting and, at load time (before `lcm_rh2.wrap`), registers it in place of `lcm_rh2.py`'s "
         "class; `lcm_rh2.py` is unchanged. With `kinds` \"all\" (or absent) `lcm_t1.py` changes nothing.\n"
         "- Selection (declared): chosen among pre-registered RawHead v2 variants on the team's local leave-participants-out rounds (public data only).\n")


def readme(t, which):
    g = GCFG[which]
    t = sub1(t, "+ one RawHead v2 vote member (section I) + 원기옥 additions (section W).**",
             "+ one RawHead v2 vote member (section I; band-power features only, section K) + 원기옥 additions (section W) + jm's relabel gate on the full member table (section J).**")
    t = sub1(t, "- The personal bundle-M classifiers (`pm_mix.py`, `final_pm.pt`) are jm's work, used unchanged (section W).\n",
             "- The personal bundle-M classifiers (`pm_mix.py`, `final_pm.pt`) are jm's work, used unchanged (section W).\n"
             "- jm's relabel operator `xt3_ops.py` (jm's file, unchanged) and the relabel-gate rule are jm's work; the GPU form `lcm_rlg_gpu.py` and the loader "
             "`lcm_gate.py` that installs the gate on the full member table are lcm's (section J). The band-power RawHead v2 variant `lcm_t1.py` is lcm's (section K).\n")
    t = sub1(t, "RawHead v2 vote member) + 원기옥 additions (section W) — declaration", "RawHead v2 vote member) + 원기옥 additions (section W) + relabel gate (section J) + RawHead v2 on band-power features (section K) — declaration")
    t = sub1(t, "## I. RawHead v2 vote member (`lcm_rh2.py`, `lcm_rh2_config.json`, `lcm_rh2_maps.npz`)\n",
             "## I. RawHead v2 vote member (`lcm_rh2.py`, `lcm_rh2_config.json`, `lcm_rh2_maps.npz`)\n- **This ZIP: band-power features only (section K) and refit every 20 windows; "
             "where this section differs, section K takes precedence.**\n")
    t = sub1(t, "and the RawHead v2 member refitted every 10 windows (section I; `lcm_rh2_config.json` `every`).",
             "and the RawHead v2 member refitted every 20 windows (sections I and K; `lcm_rh2_config.json` `every`).")
    t = sub1(t, "\n## W. 원기옥 additions", SEC_J.format(rounds=f"{g['rounds']} round" + ("s" if g["rounds"] > 1 else ""),
                                                      every=f"; the relabelled heads are refitted every {g['every']} windows (cheap form)" if g["every"] else "") + SEC_K + "\n## W. 원기옥 additions")
    t = sub1(t, "WinPrior2 last operator (section H).", "WinPrior2 last operator (section H); jm's relabel gate on never-identified sessions (section J); RawHead v2 on band-power features (section K).")
    W = g.get("wp2_W")
    if W:
        t = sub1(t, "+ WinPrior2 as the last operator (section H) +", f"+ WinPrior2 as the last operator (section H; W = {W}) +")
        t = sub1(t, "WinPrior2 last operator (section H);", f"WinPrior2 last operator (section H; W = {W});")
        t = sub1(t, "windows of the session (W = 36), slack a = W / 3,", f"windows of the session (W = {W} in this ZIP), slack a = W / 3,")
        t = sub1(t, "## H. WinPrior2 (`_WP2Adapter` in `lcm_lf.py`; `winprior2` in `lcm_lf_config.json`)\n",
                 "## H. WinPrior2 (`_WP2Adapter` in `lcm_lf.py`; `winprior2` in `lcm_lf_config.json`)\n"
                 f"- **This ZIP: W = {W} (γ = 0.5 unchanged; `lcm_lf_config.json` `winprior2`): the soft class counts run over the last {W} windows of a session "
                 f"(slack a = {W // 3}). Same operator code as with W 36; only the number differs. W was chosen on the team's local leave-participants-out rounds "
                 "(public data only). The order-risk numbers stated below were measured at W 36.**\n")
    hd =re.findall(r"^## ([A-Z])\. ", t, flags=re.M); assert len(hd) == len(set(hd)), ("README section letters repeat", hd)
    return t


def manifest(t, pk):
    i = t.index("\n## F. File manifest"); j = t.find("\n## ", i + 1); tail = t[j:] if j > 0 else ""
    rows = [(p.name, p.stat().st_size, digest(p)) for p in sorted(pk.iterdir()) if p.is_file() and p.name != "README.md"]
    return t[:i].rstrip("\n") + "\n\n## F. File manifest (sha256 of every other file of this ZIP)\n\n| file | bytes | sha256 |\n|---|---|---|\n" + "".join(f"| `{n}` | {sz:,} | `{h}` |\n" for n, sz, h in rows) + tail


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--which", required=True, choices=sorted(NAMES)); a = ap.parse_args()
    name = NAMES[a.which]; g = GCFG[a.which]; out = PK / name; pk = out / name; zf = out / f"PROTEUS_{name}.zip"; assert not out.exists(), f"{out} exists"
    assert digest(BASE_ZIP) == BASE_SHA, "base ZIP is not wgkh1s 24054dd7…"
    with zipfile.ZipFile(BASE_ZIP) as z:
        names = sorted(z.namelist())
        for n in names: assert z.read(n) == (BASE / n).read_bytes(), f"base folder differs from its ZIP: {n}"
    assert digest(BASE / "lcm_rh2.py") == RH2_SHA and digest(ROOT / "src/track2_lcm/pkg_lcm_gate.py") == GATE_SHA
    assert digest(P2 / "xt3_ops.py") == XT3_SHA and digest(P2 / "lcm_rlg_gpu.py") == RLG_SHA
    pk.mkdir(parents=True)
    with zipfile.ZipFile(BASE_ZIP) as z:
        for n in names: (pk / n).write_bytes(z.read(n))
    for n in ("xt3_ops.py", "lcm_rlg_gpu.py"): (pk / n).write_bytes((P2 / n).read_bytes())
    (pk / "lcm_gate.py").write_bytes((ROOT / "src/track2_lcm/pkg_lcm_gate.py").read_bytes())
    gcfg = dict(enabled=True, relabel_gate="unrouted", relabel=dict(beta=0.5, rounds=g["rounds"], cproto_lam=3.0), relabel_gpu=True, loader="lcm_gate.apply after lcm_rh2.wrap")
    if g["every"]: gcfg["relabel_every"] = g["every"]
    (pk / "lcm_gate_config.json").write_text(json.dumps(gcfg, indent=1))
    src, mk = t1_source(); (pk / "lcm_t1.py").write_text(src); assert mk in (pk / "lcm_t1.py").read_text()
    rhc0 = json.loads((BASE / "lcm_rh2_config.json").read_text()); assert rhc0["every"] == 10 and "kinds" not in rhc0
    rhc = dict(rhc0, every=20, kinds="bp", t1_variant=T1_VARIANT); (pk / "lcm_rh2_config.json").write_text(json.dumps(rhc, indent=1))
    W = g.get("wp2_W"); lfc0 = json.loads((BASE / "lcm_lf_config.json").read_text()); assert lfc0["winprior2"] == WP2_BASE, lfc0["winprior2"]
    wp2 = dict(WP2_BASE, W=W) if W else dict(WP2_BASE)

    def lf_w(txt):   # the given lcm_lf_config.json text with winprior2 W set to this package's W (only that key changes)
        c0 = json.loads(txt); assert c0["winprior2"] == WP2_BASE, c0["winprior2"]
        if not W: return txt
        c1 = dict(c0, winprior2=wp2); out = json.dumps(c1, indent=1); c2 = json.loads(out)
        assert {k for k in set(c0) | set(c2) if c0.get(k) != c2.get(k)} == {"winprior2"}; return out
    if W:
        assert json.dumps(lfc0, indent=1) == (BASE / "lcm_lf_config.json").read_text(), "base lcm_lf_config.json is not indent-1 JSON"
        (pk / "lcm_lf_config.json").write_text(lf_w((BASE / "lcm_lf_config.json").read_text()))
    s = (pk / "submission.py").read_text(); imp = [l for l in s.splitlines() if l.strip().startswith("import final_lib")][0]
    assert imp.strip() == "import final_lib, lcm_lf, lcm_sg, lcm_rh2, lcm_wgk", imp
    s = s.replace(imp, imp.replace("lcm_rh2, lcm_wgk", "lcm_rh2, lcm_wgk, lcm_t1, lcm_gate"), 1)
    s = wrap_call(s, "lcm_wgk.add_sgw43", "lcm_t1.prep"); s = wrap_call(s, "lcm_rh2.wrap", "lcm_gate.apply")
    s0 = s.split('name = "')[1].split('"')[0]; solver = f"{s0}+{g['tag']}+T1dbp" + (f"+WP2W{W}" if W else ""); s = s.replace(f'name = "{s0}"', f'name = "{solver}"', 1)
    s = sub1(s, "+ RawHead v2 vote member (lcm_rh2.py)", "+ RawHead v2 vote member (lcm_rh2.py; band-power variant lcm_t1.py) + relabel gate on the full member table (lcm_gate.py)")
    if W: s = sub1(s, "+ WinPrior2 last (lcm_lf.py)", f"+ WinPrior2 last (lcm_lf.py; W {W} in lcm_lf_config.json)")
    ret = [l for l in s.splitlines() if l.strip().startswith("return ")][0].strip()
    want = ("return lcm_wgk.apply_pmo(lcm_lf.apply_winprior2(lcm_gate.apply(lcm_rh2.wrap(lcm_t1.prep(lcm_wgk.add_sgw43(lcm_sg.wrap(lcm_lf.wrap(final_lib.fast("
            "final_lib.load5(d, meta), meta), d, meta), d, meta), d, meta), d, meta), d, meta), d, meta), d), d, meta)")
    assert ret.split("   #")[0].rstrip() == want, ret
    (pk / "submission.py").write_text(s)
    t = readme((pk / "README.md").read_text(), a.which)
    old = json.loads((pk / "RECEIPT_lcm_lf6.json").read_text())
    rec = dict(old, built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder="scripts/build_sprint_pkg.py " + " ".join(sys.argv[1:]), solver=solver,
               sprint_of=dict(package=str(BASE), zip_sha256=BASE_SHA), gate=gcfg, rh2=rhc, t1=dict(variant=T1_VARIANT, source="scripts/t1_heads.py make (verbatim)"),
               replay_cfg={"buf": "auth16", "seed": "r5a2", "blocks": [["gsgtop4", 0.75], ["sgw43", 0.125]], "wp2": [wp2["W"], wp2["gamma"]], "rh2": 0.5, "lf": 0.5, "t1": "dbp", "pmo": 0.2,
                           "rlg": 1 if a.which in ("rlg", "rlgw144") else "fast"})
    if W: rec["winprior2"] = wp2; rec["variant_of"] = dict(package=str(PK / NAMES["rlg"] / NAMES["rlg"]), note=f"P1 + WinPrior2 W {W} (lcm_lf_config.json winprior2 only)")
    (pk / "RECEIPT_lcm_lf6.json").write_text(json.dumps(rec, indent=1, default=str, ensure_ascii=False))
    (pk / "README.md").write_text(manifest(t, pk))
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pk.iterdir()):
            if p.is_file(): z.write(p, p.name)
    with zipfile.ZipFile(zf) as z:
        assert z.testzip() is None and all("/" not in n for n in z.namelist())
        for n in z.namelist(): assert z.read(n) == (pk / n).read_bytes(), n
    # ---- check folders (not shipped)
    C = out / "check"; C.mkdir(); R0 = PK / BASE_NAME / "check/round_k0_p1"
    CFGS = ("lcm_gate_config.json", "lcm_rh2_config.json", "lcm_lf_config.json", "lcm_wgk_config.json", "lcm_sg_config.json")

    def round_variant(nm, gv):
        rd = C / nm; rd.mkdir()
        for p in sorted(R0.iterdir()):
            if p.is_symlink():
                tg = Path(os.readlink(p)); (rd / p.name).symlink_to(pk / p.name if tg.parent == BASE else tg)
            elif p.name == "lcm_lf_config.json": (rd / p.name).write_text(lf_w(p.read_text()))   # W of this package (round folder otherwise as the base's)
            elif p.name in ("lcm_wgk_config.json", "lcm_sg_config.json"): (rd / p.name).write_bytes(p.read_bytes())
            elif p.name == "lcm_rh2_config.json":
                r0 = json.loads(p.read_text()); assert r0 == rhc0, "base round head config"; (rd / p.name).write_text(json.dumps(rhc, indent=1))
            else: raise SystemExit(f"unexpected file in base round folder: {p}")
        for p in sorted(pk.iterdir()):
            if p.is_file() and not (rd / p.name).exists(): (rd / p.name).symlink_to(p)
        (rd / "lcm_gate_config.json").unlink(); (rd / "lcm_gate_config.json").write_text(json.dumps(gv, indent=1))
        for n in ("submission.py", "lcm_gate.py", "xt3_ops.py", "lcm_rlg_gpu.py", "lcm_t1.py", "lcm_rh2.py", "lcm_wgk.py"): assert (rd / n).resolve() == (pk / n).resolve(), n
        assert not json.loads((rd / "lcm_wgk_config.json").read_text())["pmo"]["enabled"]
    round_variant("round_k0_p1", gcfg); round_variant("round_k0_p1_cpu", dict(gcfg, relabel_gpu=False))
    of = C / "off_a10"; of.mkdir()
    for p in sorted(pk.iterdir()):
        if p.is_file() and p.name not in ("lcm_gate_config.json", "lcm_rh2_config.json", "lcm_lf_config.json"): (of / p.name).symlink_to(p)
    (of / "lcm_gate_config.json").write_text(json.dumps(dict(gcfg, enabled=False), indent=1)); (of / "lcm_rh2_config.json").write_bytes((BASE / "lcm_rh2_config.json").read_bytes())
    if W: (of / "lcm_lf_config.json").write_bytes((BASE / "lcm_lf_config.json").read_bytes())   # base W 36 -> off_a10 must equal wgkh1s
    else: (of / "lcm_lf_config.json").symlink_to(pk / "lcm_lf_config.json")
    for rn in ("round_k0_p1", "round_k0_p1_cpu"): assert json.loads((C / rn / "lcm_lf_config.json").read_text())["winprior2"] == wp2
    assert json.loads((of / "lcm_lf_config.json").read_text())["winprior2"] == WP2_BASE and json.loads((pk / "lcm_lf_config.json").read_text())["winprior2"] == wp2
    bh = {p.name: digest(p) for p in BASE.iterdir() if p.is_file()}; allrows = [(p.name, p.stat().st_size, digest(p)) for p in sorted(pk.iterdir()) if p.is_file()]
    M = [f"## {name} — manifest (scripts/build_sprint_pkg.py --which {a.which})", "", f"- Solver `{solver}`; base ZIP `{BASE_ZIP}` (sha256 `{BASE_SHA}`)",
         f"- ZIP `{zf}` — {zf.stat().st_size:,} bytes, sha256 `{digest(zf)}` ({len(allrows)} files)", f"- Check folders `{C}`: " + ", ".join(sorted(p.name for p in C.iterdir())),
         "- vs base: " + ", ".join(f"`{n}` {'changed' if n in bh else 'new'}" for n, _, h in allrows if bh.get(n) != h),
         f"- gate {json.dumps(gcfg)}; head {json.dumps({k: rhc[k] for k in ('every', 'kinds', 'vote')})}; winprior2 {json.dumps(wp2)}"]
    if W:
        P1d = PK / NAMES["rlg"] / NAMES["rlg"]; ph = {p.name: digest(p) for p in P1d.iterdir() if p.is_file()}
        assert set(ph) == {n for n, _, _ in allrows}, "file set differs from P1"
        dif = [n for n, _, h in allrows if ph[n] != h]; assert set(dif) <= {"lcm_lf_config.json", "README.md", "RECEIPT_lcm_lf6.json", "submission.py"}, dif
        M.append(f"- vs P1 `{P1d}`: differing files " + ", ".join(f"`{n}`" for n in dif) + " (all other files byte-identical)")
    tab = ROOT / "results/tables/sprint_pkg.md"; old_t = tab.read_text() if tab.exists() else "# Sprint 11/20 sealed-candidate packages (agent P; scripts/build_sprint_pkg.py)\n"
    key = M[0]
    if key in old_t:
        i = old_t.index(key); j = old_t.find("\n## ", i + 1); old_t = old_t[:i].rstrip("\n") + ("\n\n" + old_t[j + 1:] if j > 0 else "")
    tab.write_text(old_t.rstrip("\n") + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M))


if __name__ == "__main__":
    main()
