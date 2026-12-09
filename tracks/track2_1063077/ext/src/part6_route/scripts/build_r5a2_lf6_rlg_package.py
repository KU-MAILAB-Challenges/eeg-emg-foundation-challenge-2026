"""Third sealed-candidate package "R5a2 + LF6 + relabel gate" (user 추가 21-4, 2026-11-16): the R5a2 + LF6 package (scripts/build_r5a2_lf6_package.py)
+ jm's relabel operator applied only to sessions that jm's identity routing does NOT identify as a known person.

  gate     per session, both adapter pipelines see every window until the routing first fires (window index >= T0 = 10 and the posterior of the
           top training participant >= hi = 0.5; jm's tta_ops_ra.route, the same condition under which ExpertMix mixes the experts); from that
           window on the session stays on jm's pipeline (R5a2 + LF6, unchanged) and the relabel pipeline is no longer stepped. Before T0 the output
           is jm's pipeline. Sessions never identified get the relabel pipeline's output from window T0 on.
  relabel  jm's pipeline with CProto lam 3.0 and PHead -> xt3_ops.PHead2(p1a's PHead settings + relabel beta 0.5, rounds 3) = jm's rl_b50_r3_cp3
           (offline: scripts/u_p1a.py variant "relabel"); xt3_ops.py is jm's backbone/xt3_ops.py copied unchanged (registers PHead2).
  files    the R5a2 + LF6 folder; lcm_lf.py = its LF library + the gate code (appended); lcm_lf_config.json: relabel_gate "unrouted" + parameters;
           submission.py: the Solver name only; + xt3_ops.py. jm's files stay byte-identical to his ZIP.
Output (LOCAL disk): work/legacy/track2_local/packages/r5a2_lf6_rlg/{r5a2_lf6_rlg/, PROTEUS_r5a2_lf6_rlg.zip, check/rlg_off/, check/rlg_all/}
  check/rlg_off  relabel_gate false (must equal the R5a2 + LF6 package)       check/rlg_all  relabel pipeline on EVERY window (diagnostic / timing only)
Manifest: section "Third package: R5a2 + LF6 + relabel gate — manifest" of results/tables/r5a2_lf6_package.md.
    python scripts/build_r5a2_lf6_rlg_package.py"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, json, shutil, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; SRC = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages/r5a2_lf6')); XT3 = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_jm/backbone/xt3_ops.py'))
RELABEL = dict(beta=0.5, rounds=3, cproto_lam=3.0)

GATE_CODE = '''


# ------------------------------------------------------------------------------------------------ relabel gate (scripts/build_r5a2_lf6_rlg_package.py)
import types as _types
_GATE_LOG = []                                                      # per delivered window: 1 = the session is on jm's (routed) pipeline, 0 = relabel / not yet


class _GateAdapter:
    """jm's adapter (as packaged) for sessions that jm's identity routing identifies; jm's relabel pipeline for the others. Per session both pipelines
    see every window until the routing first fires (window index >= T0 and posterior of the top training participant >= hi: tta_ops_ra.route, the
    condition of ExpertMix); from then on the session stays on jm's pipeline and the relabel pipeline is not stepped any more. Output before T0: jm's
    pipeline. mode "all" (diagnostic / timing only, not shipped): the relabel pipeline's output on every window."""
    def __init__(self, base, rl, T0, hi, mode):
        self.base, self.rl, self.T0, self.hi, self.mode = base, rl, int(T0), float(hi), mode; self.t = 0; self.routed = False

    def reset(self):
        self.base.reset(); self.rl.reset(); self.t = 0; self.routed = False

    def step(self, P, Z):
        import tta_ops_ra as RA
        t = self.t; self.t += 1; Eb = self.base.step(P, Z)
        if self.mode == "all":
            E = self.rl.step(P, Z); _GATE_LOG.append(0); return E
        if not self.routed and t >= self.T0 and "ident" in Z and RA.route(_types.SimpleNamespace(Z=Z), self.base.ops[0].info, self.T0, self.hi, t) >= 0: self.routed = True
        if self.routed: _GATE_LOG.append(1); return Eb
        Er = self.rl.step(P, Z); _GATE_LOG.append(0)
        return Eb if t < self.T0 else Er


def use_relabel_gate(model, cfg):
    import tta_core as T, xt3_ops  # noqa: F401  (xt3_ops: jm's file, registers PHead2)
    fs = model.fs if isinstance(model, LFVote) else model; holder, attr = fs, "adapter"; ad = fs.adapter
    while not isinstance(ad, T.Adapter): holder, attr, ad = ad, "ad", ad.ad
    spec = [(type(o).__name__, dict(o.kw)) for o in ad.ops]; assert [n for n, _ in spec] == ["T3A", "CProto", "PHead", "Ens", "SoftPrior", "ExpertMix"], spec
    rl = [(n, dict(kw)) for n, kw in spec]; rl[1][1]["lam"] = float(cfg["relabel"]["cproto_lam"])
    rl[2] = ("PHead2", {**rl[2][1], "relabel": dict(beta=float(cfg["relabel"]["beta"]), rounds=int(cfg["relabel"]["rounds"]))})
    em = dict(spec[5][1]); info = ad.ops[0].info
    setattr(holder, attr, _GateAdapter(ad, T.Adapter(info, rl), em["T0"], em["hi"], cfg["relabel_gate"]))
    print("[lcm] relabel gate: %s (relabel %s, CProto lam %s; T0 %s, hi %s)" % (cfg["relabel_gate"], cfg["relabel"], cfg["relabel"]["cproto_lam"], em["T0"], em["hi"]), file=sys.stderr, flush=True)
    fs.reset_state(); return model


_wrap_lf = wrap


def wrap(fs, d, meta):
    m = _wrap_lf(fs, d, meta); cfg = json.loads((Path(d) / "lcm_lf_config.json").read_text())
    if cfg.get("relabel_gate"):
        assert cfg["relabel_gate"] in ("unrouted", "all"), cfg["relabel_gate"]
        if isinstance(m, LFVote): m.reset_state()
        use_relabel_gate(m, cfg)
    return m
'''


def digest(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def link_copy(src, dst, replace):
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.is_file() and p.name not in replace: (dst / p.name).symlink_to(p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages/r5a2_lf6_rlg')); a = ap.parse_args(); out = Path(a.out)
    assert not out.exists(), f"{out} exists: choose a new folder"
    src, jm = SRC / "r5a2_lf6", SRC / "jm_r5a2"; rec = json.loads((src / "RECEIPT_lcm_lf6.json").read_text()); pk = out / "r5a2_lf6_rlg"
    assert digest(SRC / "src" / "PROTEUS_final_v4a_p1a_r5a2_fast.zip") == rec["jm_source_zip_sha256"]
    pk.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.is_file(): shutil.copy(p, pk / p.name)
    for n in rec["unchanged_jm_files"]: assert (pk / n).read_bytes() == (jm / n).read_bytes(), n
    shutil.copy(XT3, pk / "xt3_ops.py")
    lib = (pk / "lcm_lf.py").read_text(); assert "_GateAdapter" not in lib and "\ndef wrap(fs, d, meta):" in lib; (pk / "lcm_lf.py").write_text(lib + GATE_CODE)
    cfg = json.loads((pk / "lcm_lf_config.json").read_text()); cfg.update(relabel_gate="unrouted", relabel=RELABEL); (pk / "lcm_lf_config.json").write_text(json.dumps(cfg, indent=1))
    t = (pk / "submission.py").read_text(); a3 = 'name = "FXv4-p1a-R5a2+LF6"'; assert t.count(a3) == 1; (pk / "submission.py").write_text(t.replace(a3, 'name = "FXv4-p1a-R5a2+LF6+RLG"'))
    rec.update(built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder="scripts/build_r5a2_lf6_rlg_package.py (from scripts/build_r5a2_lf6_package.py)",
               changed_jm_files={"submission.py": "loader wrapped by lcm_lf.wrap; Solver name + '+LF6+RLG'"},
               added_files=sorted(set(rec["added_files"]) | {"xt3_ops.py"}), jm_files_copied_unchanged_from_backbone={"xt3_ops.py": digest(XT3)},
               relabel_gate=dict(mode="unrouted", **RELABEL, rule="jm's pipeline for sessions identified by the routing (first window with route() >= 0 from T0 = 10 on, sticky); relabel pipeline (CProto lam 3.0, PHead2 relabel) for the others from window T0 on"))
    (pk / "RECEIPT_lcm_lf6.json").write_text(json.dumps(rec, indent=1))
    zf = out / "PROTEUS_r5a2_lf6_rlg.zip"
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pk.iterdir()):
            if p.is_file(): z.write(p, p.name)
    for tag, mode in (("rlg_off", False), ("rlg_all", "all")):
        d = out / "check" / tag; link_copy(pk, d, {"lcm_lf_config.json"}); (d / "lcm_lf_config.json").write_text(json.dumps(dict(cfg, relabel_gate=mode), indent=1))
    rows = [(p.name, p.stat().st_size, digest(p), "jm (unchanged)" if p.name in rec["unchanged_jm_files"] else "jm backbone/xt3_ops.py (unchanged copy)" if p.name == "xt3_ops.py"
             else "jm, loader line + name changed" if p.name == "submission.py" else "lcm") for p in sorted(pk.iterdir()) if p.is_file()]
    M = ["## Third package: R5a2 + LF6 + relabel gate — manifest (written by scripts/build_r5a2_lf6_rlg_package.py)", "",
         f"- Package folder: `{pk}`", f"- ZIP: `{zf}` — {zf.stat().st_size:,} bytes, sha256 `{digest(zf)}`",
         f"- Built from `{src}` (R5a2 + LF6, ZIP sha256 `{digest(SRC / 'PROTEUS_r5a2_lf6.zip')}`) + jm's `backbone/xt3_ops.py` (sha256 `{digest(XT3)}`, copied unchanged)",
         f"- Check variants (symlink folders, not shipped): `{out / 'check'}` (`rlg_off`: gate off; `rlg_all`: relabel on every window)", "",
         "| file | bytes | sha256 | origin |", "|---|---|---|---|"] + [f"| `{n}` | {s:,} | `{h}` | {o} |" for n, s, h, o in rows]
    tab = ROOT / "results/tables/r5a2_lf6_package.md"; old = tab.read_text(); key = M[0]; head = old[:old.index(key)].rstrip("\n") if key in old else old.rstrip("\n")
    tab.write_text(head + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M[:6])); print(f"{len(rows)} files")


if __name__ == "__main__":
    main()
