"""Sealed-candidate packages "+ WinPrior2" (user 11/17 B3 / B4): an existing package + WinPrior2 (W 36, gamma 0.5) as the LAST operator.

  --base s1   R5a2 + LF6            (work/legacy/track2_local/packages/r5a2_lf6/r5a2_lf6)          -> .../packages/r5a2_lf6_wp2/{r5a2_lf6_wp2/, PROTEUS_r5a2_lf6_wp2.zip}
  --base rlg  R5a2 + LF6 + relabel gate (work/legacy/track2_local/packages/r5a2_lf6_rlg/r5a2_lf6_rlg) -> .../packages/r5a2_lf6_rlg_wp2/{..., PROTEUS_r5a2_lf6_rlg_wp2.zip}

  operator  the arithmetic of src/track2_lcm/rb_ops.py `WinPrior2` (EXPERIMENT_LOG "RB-WP2 PRE-REGISTRATION"): per session, soft counts c = sum of the
            PRE-adjustment final posteriors of the previous n = min(t, W - 1) windows, slack a = W / 3, E_k <- E_k ((n + 1) / 3 + a - c_k)^gamma / mean,
            renormalised. Causal, label-free, reset per session; the history holds the posteriors before the operator, so nothing feeds back.
  where     a wrapper `_WP2Adapter` around the innermost adapter whose output is the stream's decision (tta_core.Adapter, or the relabel gate's
            `_GateAdapter`); jm's `_RouteAdapter` only prepares the identity input and returns that output unchanged. Appended to lcm_lf.py.
  files     the base folder; lcm_lf.py + the wrapper; lcm_lf_config.json + "winprior2": {W, gamma}; submission.py: the Solver name + "+WP2".
            jm's files stay byte-identical to his ZIP.
  check/wp2_off  gamma 0 with the wrapper installed (must equal the base package on every window; symlink folder, not shipped)
Manifest: results/tables/wp2_packages.md.     python scripts/build_wp2_package.py --base s1"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, json, shutil, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; PK = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages')); JM = PK / "r5a2_lf6/jm_r5a2"
BASE = {"s1": (PK / "r5a2_lf6/r5a2_lf6", PK / "r5a2_lf6/PROTEUS_r5a2_lf6.zip", "r5a2_lf6_wp2"),
        "rlg": (PK / "r5a2_lf6_rlg/r5a2_lf6_rlg", PK / "r5a2_lf6_rlg/PROTEUS_r5a2_lf6_rlg.zip", "r5a2_lf6_rlg_wp2")}
WP2 = dict(W=36, gamma=0.5)

WP2_CODE = '''


# ------------------------------------------------------------------------------------------------ WinPrior2 (scripts/build_wp2_package.py)
class _WP2Adapter:
    """WinPrior2 as the last operator on the final posterior of every window (arithmetic of track2_lcm rb_ops.WinPrior2): soft counts c = sum of the
    PRE-adjustment posteriors of the previous n = min(t, W - 1) windows of the session, slack a = W / 3,  E_k <- E_k ((n + 1) / 3 + a - c_k)^gamma / mean,
    renormalised. Causal, label-free, reset per session; the history holds the posteriors before this operator (no feedback). gamma 0 = off."""
    def __init__(self, inner, W, gamma):
        self.inner, self.W, self.gamma = inner, int(W), float(gamma); self.a = self.W / 3.0; self.hist = []

    def reset(self):
        self.inner.reset(); self.hist = []

    def step(self, P, Z):
        E = self.inner.step(P, Z); e0 = np.asarray(E, np.float64).copy(); n = min(len(self.hist), self.W - 1); out = E
        if self.gamma > 0 and n > 0:
            c = np.sum(self.hist[-n:], axis=0); cap = np.maximum((n + 1) / 3 + self.a - c, 1e-3)
            q = e0 * (cap / cap.mean()) ** self.gamma; out = q / q.sum()
        self.hist.append(e0)
        if len(self.hist) > self.W: del self.hist[0]
        return out


def use_winprior2(model, cfg):
    import tta_core as T
    fs = model.fs if isinstance(model, LFVote) else model; holder, attr, ad = fs, "adapter", fs.adapter
    stop = tuple(c for c in (T.Adapter, globals().get("_GateAdapter")) if c is not None)
    while not isinstance(ad, stop): holder, attr, ad = ad, "ad", ad.ad
    w = cfg["winprior2"]; setattr(holder, attr, _WP2Adapter(ad, w["W"], w["gamma"]))
    print("[lcm] WinPrior2 last operator: W %s, gamma %s (on %s)" % (w["W"], w["gamma"], type(ad).__name__), file=sys.stderr, flush=True)
    fs.reset_state(); return model


_wrap_pre_wp2 = wrap


def wrap(fs, d, meta):
    m = _wrap_pre_wp2(fs, d, meta); cfg = json.loads((Path(d) / "lcm_lf_config.json").read_text())
    if cfg.get("winprior2"):
        if isinstance(m, LFVote): m.reset_state()
        use_winprior2(m, cfg)
    return m
'''


def digest(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True, choices=list(BASE)); a = ap.parse_args()
    src, szip, name = BASE[a.base]; out = PK / name; assert not out.exists(), f"{out} exists: choose a new folder"
    rec = json.loads((src / "RECEIPT_lcm_lf6.json").read_text()); pk = out / name; pk.mkdir(parents=True)
    with zipfile.ZipFile(szip) as z:                                             # the base folder must be exactly the content of its ZIP
        assert sorted(z.namelist()) == sorted(p.name for p in src.iterdir() if p.is_file())
        for n in z.namelist(): assert z.read(n) == (src / n).read_bytes(), n
    for p in sorted(src.iterdir()):
        if p.is_file(): shutil.copy(p, pk / p.name)
    for n in rec["unchanged_jm_files"]: assert (pk / n).read_bytes() == (JM / n).read_bytes(), n
    lib = (pk / "lcm_lf.py").read_text(); assert "_WP2Adapter" not in lib and "\ndef wrap(fs, d, meta):" in lib; (pk / "lcm_lf.py").write_text(lib + WP2_CODE)
    cfg = json.loads((pk / "lcm_lf_config.json").read_text()); cfg.update(winprior2=WP2); (pk / "lcm_lf_config.json").write_text(json.dumps(cfg, indent=1))
    t = (pk / "submission.py").read_text(); old = [ln for ln in t.splitlines() if ln.strip().startswith('name = "')]; assert len(old) == 1, old
    nm = old[0].strip()[len('name = "'):-1]; (pk / "submission.py").write_text(t.replace(f'name = "{nm}"', f'name = "{nm}+WP2"'))
    rec.update(built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder=f"scripts/build_wp2_package.py --base {a.base} (from {rec.get('builder', '?')})", base_zip_sha256=digest(szip),
               changed_jm_files={"submission.py": f"loader wrapped by lcm_lf.wrap; Solver name '{nm}+WP2'"},
               winprior2=dict(**WP2, a="W / 3", rule="last operator on the final posterior of every window; soft counts of the previous min(t, W - 1) pre-adjustment posteriors of the session; "
                              "E_k <- E_k ((n + 1) / 3 + a - c_k)^gamma / mean, renormalised; reset per session"))
    (pk / "RECEIPT_lcm_lf6.json").write_text(json.dumps(rec, indent=1))
    zf = out / f"PROTEUS_{name}.zip"
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pk.iterdir()):
            if p.is_file(): z.write(p, p.name)
    d = out / "check" / "wp2_off"; d.mkdir(parents=True)
    for p in sorted(pk.iterdir()):
        if p.is_file() and p.name != "lcm_lf_config.json": (d / p.name).symlink_to(p)
    (d / "lcm_lf_config.json").write_text(json.dumps(dict(cfg, winprior2=dict(WP2, gamma=0.0)), indent=1))
    changed = {"lcm_lf.py", "lcm_lf_config.json", "submission.py", "RECEIPT_lcm_lf6.json"}
    rows = [(p.name, p.stat().st_size, digest(p), ("changed vs base" if p.name in changed else "= base package") if digest(p) != digest(src / p.name) else "= base package") for p in sorted(pk.iterdir()) if p.is_file()]
    key = f"## {name} — manifest (written by scripts/build_wp2_package.py --base {a.base})"
    M = [key, "", f"- Package folder: `{pk}`", f"- ZIP: `{zf}` — {zf.stat().st_size:,} bytes, sha256 `{digest(zf)}`", f"- Base: `{szip}` (sha256 `{digest(szip)}`); Solver name `{nm}+WP2`",
         f"- WinPrior2: W {WP2['W']}, gamma {WP2['gamma']}, a = W / 3; check variant (symlinks, not shipped): `{d}` (gamma 0)", "",
         "| file | bytes | sha256 | vs base |", "|---|---|---|---|"] + [f"| `{n}` | {s:,} | `{h}` | {o} |" for n, s, h, o in rows]
    tab = ROOT / "results/tables/wp2_packages.md"; old_t = tab.read_text() if tab.exists() else "# + WinPrior2 packages (prepared; nothing uploaded)\n"
    if key in old_t: old_t = old_t[:old_t.index(key)]
    tab.write_text(old_t.rstrip("\n") + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M[:6])); print(f"{len(rows)} files; changed: {[n for n, _, _, o in rows if o != '= base package']}")


if __name__ == "__main__":
    main()
