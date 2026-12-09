"""원기옥 1 package (user plan 11/19 ~19:30; main decisions 19:4x): a checked Ya + rh2 package (default source r5a2_lf6_k0g475_fast_yarh2_jm, 6a783f82…; the gate
variant uses r5a2_lf6_k0g475_fast_yarh2rlg_jm, 81c26e12…) + the 원기옥 pieces, each with its own switch:
  --sgw43-vote V   extra vote-only member sgw43 (= G member sg-w-x-4-3-t.ea.lr) [lcm_wgk_config.json sgw43]       default 0.125 (0 = off)
  --pmo-w W        jm's PMo (pm_mix.py + final_pm.pt, jm's files UNCHANGED; mix after WinPrior2 on routed windows) [lcm_wgk_config.json pmo]  default 0.2 (0 = off)
  --lf-vote V      LF6 total vote [lcm_lf_config.json w_lf]                                                                  default 0.5
  --rh2-every N    RawHead v2 refit interval [lcm_rh2_config.json every]                                                     default 10
  D3(ii)           not included (undefined with the seeded personal head); switch present, off, asserted off.
New files lcm_wgk.py (= src/track2_lcm/pkg_lcm_wgk.py), lcm_wgk_config.json, pm_mix.py, final_pm.pt (jm, sha-checked); changed submission.py (loader + Solver
name), configs, README (section W), RECEIPT, manifest. Source never modified; new folder. Check folders:
  pieces_off   all switches off, source configs  (must equal the source package byte for byte in decisions / posteriors)
  pmo_w0       pieces off except PMo enabled with w 0 (must equal the source; the PMo path runs and counts windows)
  round_k0_p1  the source's round folder + this package's code / configs, PMo OFF (no round PMo coefficients; main 19:4x)
  python -B scripts/build_wgk_package.py --src r5a2_lf6_k0g475_fast_yarh2_jm --name r5a2_lf6_k0g475_fast_wgk1_jm"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, json, os, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; PK = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages')); JMPM = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_jm/submission/final_f2n_p2_pmo'))
PM_SHA = {"pm_mix.py": "4792e7ed1c83add04b18b58821b62576efb873aa852374f1aa22f10693b4b18c", "final_pm.pt": "2f91a6bbd23ea9980e062ccb3f06b89559f2b82c5a3353a2ed690c3a5eccb096"}


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def wrap_call(s, fn, outer, args=", d, meta"):
    i = s.index(fn + "("); j = i + len(fn); depth = 0
    for k in range(j, len(s)):
        depth += s[k] == "("; depth -= s[k] == ")"
        if depth == 0: break
    return s[:i] + f"{outer}({s[i:k + 1]}{args})" + s[k + 1:]


SEC_W = """
## W. 원기옥 additions (`lcm_wgk.py`, `lcm_wgk_config.json`, `pm_mix.py`, `final_pm.pt`; each piece has its own switch)
- Personal bundle-M classifiers (PMo; jm's work: `pm_mix.py` and `final_pm.pt` are jm's files, used unchanged): for every public participant, each of the 8
  bundle-M members (time-delay-covariance features -> logistic regression) has a second logistic regression fitted offline on that participant's own public
  windows (coefficients only; no training window or label is stored). On every window on which the known-participant routing routes the session
  (window index >= 10 and identification posterior >= 0.5), the final posterior ({after}) becomes (1 - w) E + w x the mean of the routed
  participant's 8 personal classifiers, w = {pmo_w}. Sessions that are never routed are untouched. Switch `pmo` (enabled, w).
- One more path-signature vote member (`sgw43`): the posterior of the path-signature member `sg-w-x-4-3-t.ea.lr` of section E counted once more as a
  vote-only member with vote {sgw43}. No extra computation and no new fitted part. Switch `sgw43` (enabled, vote).
- LF6 total vote {lf} (section A; `lcm_lf_config.json` `w_lf`) and the RawHead v2 member refitted every {every} windows (section {rhl}; `lcm_rh2_config.json` `every`).
- {d3}
- {offline}
"""


def lf_text(t, lf0, lf):
    """LF6 total vote in README sections A and C (twin C7-type finding 11/19 23:2x: the wgk builds changed w_lf without these two statements)."""
    if lf == lf0: return t
    a0, c0 = f"({lf0 / 6:.6g} each = {lf0:g} in total,", f"6 FBCNetLF vote-only members (total vote {lf0:g})"
    assert t.count(a0) == 1 and t.count(c0) == 1, ("LF statements", t.count(a0), t.count(c0))
    return t.replace(a0, f"({lf / 6:.6g} each = {lf:g} in total; the R5a2-only LF6 build used {lf0:g},").replace(c0, f"6 FBCNetLF vote-only members (total vote {lf:g})")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", default="r5a2_lf6_k0g475_fast_yarh2_jm"); ap.add_argument("--name", required=True)
    ap.add_argument("--sgw43-vote", type=float, default=0.125); ap.add_argument("--pmo-w", type=float, default=0.2); ap.add_argument("--lf-vote", type=float, default=0.5)
    ap.add_argument("--rh2-every", type=int, default=10); ap.add_argument("--plan", default="원기옥 1 (user 11/19 ~19:30)"); ap.add_argument("--solver-tag", default="WGK1"); ap.add_argument("--off-unchecked", action="store_true", help="no pieces-off identity run for this build (no checked source runs)"); a = ap.parse_args()
    SRC = PK / a.src / a.src; SZ = PK / a.src / f"PROTEUS_{a.src}.zip"; out = PK / a.name; pk = out / a.name; zf = out / f"PROTEUS_{a.name}.zip"; assert not out.exists(), out
    ssha = digest(SZ)
    with zipfile.ZipFile(SZ) as z:
        names = sorted(z.namelist())
        for n in names: assert z.read(n) == (SRC / n).read_bytes(), f"source folder differs from its ZIP: {n}"
    for n, h in PM_SHA.items(): assert digest(JMPM / n) == h, f"jm's {n} changed"
    pk.mkdir(parents=True)
    with zipfile.ZipFile(SZ) as z:
        for n in names: (pk / n).write_bytes(z.read(n))
    for n in PM_SHA: (pk / n).write_bytes((JMPM / n).read_bytes())
    (pk / "lcm_wgk.py").write_text((ROOT / "src/track2_lcm/pkg_lcm_wgk.py").read_text())
    import re
    st0 = (SRC / "README.md").read_text(); rhl = re.findall(r"^## ([A-Z])\. RawHead v2", st0, flags=re.M); assert len(rhl) == 1, rhl; rhl = rhl[0]
    seeded = bool(json.loads((SRC / "lcm_lf_config.json").read_text()).get("seed")); has_wp2 = bool(json.loads((SRC / "lcm_lf_config.json").read_text()).get("winprior2"))
    d3note = "not included: undefined with PHeadR (seed)" if seeded else "not included (main 19:4x: D3 dropped)"
    d3txt = ("Not included: the delayed first fit of the personal heads on identified sessions (D3) — it is not defined for the seeded personal heads of this build\n  (switch `d3` off)."
             if seeded else "Not included: the delayed first fit of the personal heads on identified sessions (D3) (switch `d3` off).")
    wcfg = dict(sgw43=dict(enabled=a.sgw43_vote > 0, vote=a.sgw43_vote), pmo=dict(enabled=a.pmo_w > 0, w=a.pmo_w), d3=dict(enabled=False, note=d3note), plan=a.plan)
    (pk / "lcm_wgk_config.json").write_text(json.dumps(wcfg, indent=1, ensure_ascii=False))
    lfc0 = json.loads((SRC / "lcm_lf_config.json").read_text()); rhc0 = json.loads((SRC / "lcm_rh2_config.json").read_text())
    (pk / "lcm_lf_config.json").write_text(json.dumps(dict(lfc0, w_lf=a.lf_vote), indent=1)); (pk / "lcm_rh2_config.json").write_text(json.dumps(dict(rhc0, every=a.rh2_every), indent=1))
    s = (pk / "submission.py").read_text(); imp = [l for l in s.splitlines() if l.strip().startswith("import final_lib")][0]; s = s.replace(imp, imp + ", lcm_wgk", 1)
    s = wrap_call(s, "lcm_sg.wrap", "lcm_wgk.add_sgw43")
    ret = [l for l in s.splitlines() if l.strip().startswith("return ")][0]; expr = ret.strip()[len("return "):].split("   #")[0].rstrip()
    s = s.replace(ret, ret.replace(expr, f"lcm_wgk.apply_pmo({expr}, d, meta)", 1), 1)
    s0 = s.split('name = "')[1].split('"')[0]; s = s.replace(f'name = "{s0}"', f'name = "{s0}+{a.solver_tag}"', 1); (pk / "submission.py").write_text(s)
    t = (pk / "README.md").read_text(); i = t.index("\n## C. Data and method declaration")
    t = t[:i] + SEC_W.format(pmo_w=a.pmo_w, sgw43=a.sgw43_vote, lf=a.lf_vote, every=a.rh2_every, rhl=rhl, d3=d3txt, after="after WinPrior2" if has_wp2 else "the output of the adapted ensemble",
                                 offline="All switches off restores the source build's configuration files exactly (code paths of the pieces are skipped)." if a.off_unchecked else
                                 "All switches off = the source build exactly (checked on the public sessions and a local round test stream: identical decisions and posteriors).") + t[i:]
    t = t.replace("— declaration", "+ 원기옥 additions (section W) — declaration", 1)
    t = lf_text(t, float(lfc0["w_lf"]), a.lf_vote)
    t = t.replace("- Added on top by team member lcm (", "- The personal bundle-M classifiers (`pm_mix.py`, `final_pm.pt`) are jm's work, used unchanged (section W).\n- Added on top by team member lcm (", 1)
    old = json.loads((pk / "RECEIPT_lcm_lf6.json").read_text())
    rec = dict(old, built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder="scripts/build_wgk_package.py " + " ".join(sys.argv[1:]), solver=f"{s0}+{a.solver_tag}", wgk_of=dict(package=str(SRC), zip_sha256=ssha),
               wgk=wcfg, lf_vote=a.lf_vote, rh2_every=a.rh2_every, jm_files={n: dict(source=str(JMPM / n), sha256=h) for n, h in PM_SHA.items()})
    (pk / "RECEIPT_lcm_lf6.json").write_text(json.dumps(rec, indent=1, default=str, ensure_ascii=False))
    i = t.index("\n## F. File manifest"); j = t.find("\n## ", i + 1); tail = t[j:] if j > 0 else ""
    rows = [(p.name, p.stat().st_size, digest(p)) for p in sorted(pk.iterdir()) if p.is_file() and p.name != "README.md"]
    t = t[:i].rstrip("\n") + "\n\n## F. File manifest (sha256 of every other file of this ZIP)\n\n| file | bytes | sha256 |\n|---|---|---|\n" + "".join(f"| `{n}` | {sz:,} | `{h}` |\n" for n, sz, h in rows) + tail
    hd = re.findall(r"^## ([A-Z])\. ", t, flags=re.M); assert len(hd) == len(set(hd)), ("README section letters repeat", hd)
    (pk / "README.md").write_text(t)
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pk.iterdir()):
            if p.is_file(): z.write(p, p.name)
    with zipfile.ZipFile(zf) as z:
        assert z.testzip() is None and all("/" not in n for n in z.namelist())
        for n in z.namelist(): assert z.read(n) == (pk / n).read_bytes(), n
    # ---- check folders
    C = out / "check"; C.mkdir(); off = dict(wcfg, sgw43=dict(wcfg["sgw43"], enabled=False), pmo=dict(wcfg["pmo"], enabled=False))

    def full_variant(name, w, lf, rh):
        f = C / name; f.mkdir()
        for p in sorted(pk.iterdir()):
            if p.is_file() and p.name not in ("lcm_wgk_config.json", "lcm_lf_config.json", "lcm_rh2_config.json"): (f / p.name).symlink_to(p)
        (f / "lcm_wgk_config.json").write_text(json.dumps(w, indent=1, ensure_ascii=False)); (f / "lcm_lf_config.json").write_text(json.dumps(lf, indent=1)); (f / "lcm_rh2_config.json").write_text(json.dumps(rh, indent=1))
    full_variant("pieces_off", off, lfc0, rhc0); full_variant("pmo_w0", dict(off, pmo=dict(enabled=True, w=0.0)), lfc0, rhc0)
    R0 = PK / a.src / "check/round_k0_p1"; rd = C / "round_k0_p1"; rd.mkdir()
    for p in sorted(R0.iterdir()):
        if p.name in ("lcm_lf_config.json", "lcm_rh2_config.json"): continue
        if p.is_symlink(): tg = Path(os.readlink(p)); (rd / p.name).symlink_to(pk / p.name if tg.parent == SRC else tg)
        else: (rd / p.name).write_bytes(p.read_bytes())
    for p in sorted(pk.iterdir()):
        if p.is_file() and not (rd / p.name).exists() and p.name not in ("lcm_wgk_config.json", "lcm_lf_config.json", "lcm_rh2_config.json"): (rd / p.name).symlink_to(p)
    rl = json.loads((R0 / "lcm_lf_config.json").read_text()); (rd / "lcm_lf_config.json").write_text(json.dumps(dict(rl, w_lf=a.lf_vote), indent=1))
    (rd / "lcm_rh2_config.json").write_text(json.dumps(dict(rhc0, every=a.rh2_every), indent=1))
    (rd / "lcm_wgk_config.json").write_text(json.dumps(dict(wcfg, pmo=dict(wcfg["pmo"], enabled=False, note="round: no round PMo coefficients (main 19:4x)")), indent=1, ensure_ascii=False))
    for n in ("submission.py", "lcm_wgk.py", "lcm_sg.py", "lcm_rh2.py"): assert (rd / n).resolve() == (pk / n).resolve() or n == "lcm_sg.py", n
    bh = {p.name: digest(p) for p in SRC.iterdir() if p.is_file()}; allrows = [(p.name, p.stat().st_size, digest(p)) for p in sorted(pk.iterdir()) if p.is_file()]
    M = [f"## {a.name} — manifest (scripts/build_wgk_package.py)", "", f"- `{' '.join(sys.argv[1:])}`; Solver `{s0}+{a.solver_tag}`; source ZIP `{SZ}` (sha256 `{ssha}`)",
         f"- ZIP `{zf}` — {zf.stat().st_size:,} bytes, sha256 `{digest(zf)}` ({len(allrows)} files)", f"- Check folders `{C}`: " + ", ".join(sorted(p.name for p in C.iterdir())),
         "- vs source: " + ", ".join(f"`{n}` {'changed' if n in bh else 'new'}" for n, _, h in allrows if bh.get(n) != h)]
    tab = ROOT / "results/tables/wgk_package.md"; old_t = tab.read_text() if tab.exists() else "# 원기옥 1 packages (user plan 11/19 ~19:30) — builds and checks\n"
    tab.write_text(old_t.rstrip("\n") + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M))


if __name__ == "__main__":
    main()
