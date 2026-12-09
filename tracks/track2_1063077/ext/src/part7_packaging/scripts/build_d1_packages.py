"""D1 packages: K0 + G fast (or one of its checked twins) + RawHead v2 vote member (prereg S_1118 §11; results/tables/d1_package.md).
Base folders are copied from their ZIPs (sha-checked; never modified); new folder work/legacy/track2_local/packages/<name>/.
  --base fast | b16 | seed | yb   r5a2_lf6_k0g4_fast_jm (026434c1…) | its b16 twin (f6f215c9…) | its seed twin (422328f5…) | Yb = b16 + G 0.75 + WinPrior2
                               36-0.5 (8609208…, scripts/build_y_packages.py: WinPrior2 is taken from there, not re-implemented; the head goes INSIDE it)
  --lf-vote V                  LF6 total vote (lcm_lf_config.json w_lf; base 0.375)
  --g-vote V                   path-signature total vote (lcm_sg_config.json vote; base 0.5)
  --rh2-vote V                 RawHead v2 vote (0 = head shipped but weight 0; omit the flag = no head)
  --wp2 W,gamma                WinPrior2: not supported by this builder (no line that needs it passed the §11 bar) -> error
Changed files vs the base: lcm_lf_config.json / lcm_sg_config.json (only if a vote changes), submission.py (loader line, Solver name), README.md,
RECEIPT_lcm_lf6.json; new: lcm_rh2.py (= src/track2_lcm/pkg_lcm_rh2.py + src/track2_lcm/pkg_lcm_rh2_wrap.py), lcm_rh2_config.json, lcm_rh2_maps.npz.
Check folders (symlinks + configs, not shipped): rh2_v0 (head vote 0), round_k0_p1 (the base's round folder + this package's files / votes).
  python -B scripts/build_d1_packages.py --name r5a2_lf6_k0g4_fast_d1_jm --base fast --lf-vote 0.5 --g-vote 0.5 --rh2-vote 0.5"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, json, os, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; PK = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages')); MAPS = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/d1v2/lcm_rh2_maps.npz'))
MAPS_SHA = "d8fb04e1977f6c6f51361e9b6f371e53ab7febd521da496738ecedeb31923f9a"
BASES = {"fast": ("r5a2_lf6_k0g4_fast_jm", "026434c119daf010e0540ae777821b7619a0bdf6ea12f0799e9b83bcddfb7d06"),
         "b16": ("r5a2_lf6_k0g4_fast_b16_jm", "f6f215c9f6ddfa36a22d34d7d9010fea04d4e1a9731ebd7f57239d703f743343"),
         "seed": ("r5a2_lf6_k0g4_fast_seed_jm", "422328f5c1605f7b45b2e6d377db786721e603e839f1cbfa9673c91f4559e891"),
         "yb": ("r5a2_lf6_k0g475_fast_yb_jm", "8609208944a45e4d51dd67b7d0379396f1bc9de63a59b07e19b65b9157863795")}   # Yb (b16 + G 0.75 + WinPrior2, scripts/build_y_packages.py)
LOADER_OLD = "return lcm_sg.wrap(lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta), d, meta)"
LOADER_NEW = "return lcm_rh2.wrap(lcm_sg.wrap(lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta), d, meta), d, meta)"
LOADER_WP2_OLD = "return lcm_lf.apply_winprior2(lcm_sg.wrap(lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta), d, meta), d)"
LOADER_WP2_NEW = "return lcm_lf.apply_winprior2(lcm_rh2.wrap(lcm_sg.wrap(lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta), d, meta), d, meta), d)"   # head inside, WinPrior2 last
IMPORT_OLD = "import final_lib, lcm_lf, lcm_sg\n"; IMPORT_NEW = "import final_lib, lcm_lf, lcm_sg, lcm_rh2\n"


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def sub1(t, old, new):
    assert t.count(old) == 1, ("anchor not unique / missing", old[:100], t.count(old)); return t.replace(old, new)


def links(src, dst, skip=()):
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.is_file() and p.name not in skip: (dst / p.name).symlink_to(p)


def section_g(vote, every, warm, d, cap=240):
    return (
        "\n## G. RawHead v2 vote member (`lcm_rh2.py`, `lcm_rh2_config.json`, `lcm_rh2_maps.npz`)\n"
        f"- What it is: ONE vote-only member (kind \"lf\", vote {vote:g}, appended after the path-signature members): an in-session classifier on raw-signal "
        "features of the delivered window (covariance of the 4–40 Hz signal mapped to the tangent space at the session's mean covariance; log variance "
        "in 4–8 / 8–13 / 13–30 / 30–45 Hz; 8 time-bin means of the < 4 Hz signal), prefix z-scored, PCA to 20 dimensions (exact SVD) and a shrinkage "
        "linear discriminant (Ledoit–Wolf, least squares). The zero-phase Butterworth filters are applied as fixed 480 × 480 linear maps "
        "(`lcm_rh2_maps.npz`, computed from scipy `butter` + `sosfiltfilt` of the unit impulses; no fitted numbers).\n"
        "- How it is trained: NOT offline — nothing in this member was fitted on any data before evaluation. Within each session it is refitted after "
        f"{warm}, {warm + every}, {warm + 2 * every}, … windows on all windows of the session so far, with LABEL-FREE targets: the class of each window "
        "in the Sinkhorn-balanced (equal class shares) consensus of the ensemble's own non-classical members, read right after the personal-head step of the "
        "adapter (this member excluded). Its output for a window comes from the model fitted on EARLIER windows only; its temperature is matched to the "
        "classical members' posterior spread, and it is mixed with the uniform posterior by its running agreement with the consensus on earlier windows "
        "(weight clip((a − 0.40) / 0.25, 0, 1)). Uniform before the first fit.\n"
        "- Routing: from the first window at which the known-participant routing fires (window ≥ 10 and identity posterior ≥ 0.5, the rule of `ExpertMix`), "
        "the member is uniform for the rest of the session and stops computing.\n"
        "- Data: the delivered windows of the current session only; no labels, participant ids or metadata; all state is reset per session (copy.deepcopy + "
        "reset_state); nothing crosses sessions. numpy only.\n"
        f"- History cap: a refit uses at most the last {cap} windows of the session (240 is above every public session length, 186–199 windows, so it "
        "changes nothing there; it only bounds the cost of a refit in a longer session).\n"
        "- Robustness: any error inside this member gives the uniform posterior for that window (or keeps its previous model); it can never stop the "
        "submission. If the member cannot be installed at load time, the ZIP runs without it.\n"
        "- Cost: measured in this package on the local round test stream (1 CPU thread): about 6.5–6.7 ms per window while it computes (mean; most "
        "windows ≈ 4.5 ms, a refit window more); it computes on unrouted sessions and on routed sessions only until the routing fires.\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--base", default="fast", choices=sorted(BASES))
    ap.add_argument("--lf-vote", type=float, default=None); ap.add_argument("--g-vote", type=float, default=None); ap.add_argument("--rh2-vote", type=float, default=None)
    ap.add_argument("--wp2", default=None); ap.add_argument("--every", type=int, default=20); ap.add_argument("--warm", type=int, default=20); ap.add_argument("--d", type=int, default=20); ap.add_argument("--cap", type=int, default=240)
    ap.add_argument("--base-pkg", default=None, help="any existing checked package folder name under packages/ as the base (its ZIP sha256 is recorded, not pre-registered); overrides --base")
    ap.add_argument("--rh2-letter", default="G", help="README section letter of the RawHead v2 member (I for the Y family: G / H are b16 / WinPrior2 there)")
    ap.add_argument("--head-module", default="pkg_lcm_rh2", choices=["pkg_lcm_rh2", "pkg_lcm_rh2_fast"], help="head source (fast = Gram-matrix PCA, identity-tested)")
    a = ap.parse_args()
    if a.wp2: raise SystemExit("--wp2: use --base yb (WinPrior2 comes from scripts/build_y_packages.py's packages; not re-implemented here)")
    bn, bsha = (a.base_pkg, digest(PK / a.base_pkg / f"PROTEUS_{a.base_pkg}.zip")) if a.base_pkg else BASES[a.base]; BASE = PK / bn / bn; BZ = PK / bn / f"PROTEUS_{bn}.zip"; out = PK / a.name; pk = out / a.name; zf = out / f"PROTEUS_{a.name}.zip"
    assert not out.exists(), f"{out} exists: choose a new name"; assert digest(BZ) == bsha, f"base ZIP sha differs: {BZ}"; assert digest(MAPS) == MAPS_SHA, "maps file"
    with zipfile.ZipFile(BZ) as z:
        names = sorted(z.namelist())
        for n in names: assert z.read(n) == (BASE / n).read_bytes(), f"base folder differs from its ZIP: {n}"
    pk.mkdir(parents=True)
    with zipfile.ZipFile(BZ) as z:
        for n in names: (pk / n).write_bytes(z.read(n))
    lfc = json.loads((pk / "lcm_lf_config.json").read_text()); sgc = json.loads((pk / "lcm_sg_config.json").read_text()); t = (pk / "README.md").read_text(); ch = {}
    lf0, g0 = float(lfc["w_lf"]), float(sgc["vote"])
    if a.lf_vote is not None and a.lf_vote != lf0:
        lfc["w_lf"] = float(a.lf_vote); (pk / "lcm_lf_config.json").write_text(json.dumps(lfc, indent=1)); ch["lf_vote"] = [lf0, a.lf_vote]
        t = sub1(t, "(0.0625 each = 0.375 in total,", f"({a.lf_vote / 6:.6g} each = {a.lf_vote:g} in total; the R5a2-only LF6 build used 0.375,")
        t = sub1(t, "6 FBCNetLF vote-only members (total vote 0.375)", f"6 FBCNetLF vote-only members (total vote {a.lf_vote:g})")
    if a.g_vote is not None and a.g_vote != g0:
        sgc["vote"] = float(a.g_vote); (pk / "lcm_sg_config.json").write_text(json.dumps(sgc, indent=1)); ch["g_vote"] = [g0, a.g_vote]
        t = t.replace("vote 0.125 each = 0.5", f"vote {a.g_vote / 4:.6g} each = {a.g_vote:g}").replace("(total vote 0.5, section E)", f"(total vote {a.g_vote:g}, section E)")
    s = (pk / "submission.py").read_text(); solver0 = s.split('name = "')[1].split('"')[0]; solver = solver0
    if a.rh2_vote is not None:
        src = (ROOT / f"src/track2_lcm/{a.head_module}.py").read_text() + (ROOT / "src/track2_lcm/pkg_lcm_rh2_wrap.py").read_text()
        (pk / "lcm_rh2.py").write_text(src); (pk / "lcm_rh2_maps.npz").write_bytes(MAPS.read_bytes())
        rcfg = dict(enabled=True, vote=float(a.rh2_vote), every=a.every, warm=a.warm, d=a.d, cap=a.cap, maps="lcm_rh2_maps.npz", T0=10, hi=0.5, prereg="docs/prereg/S_1118.md §11")
        (pk / "lcm_rh2_config.json").write_text(json.dumps(rcfg, indent=1))
        s = sub1(s, IMPORT_OLD.strip("\n"), IMPORT_NEW.strip("\n")); s = sub1(s, LOADER_OLD, LOADER_NEW) if LOADER_OLD in s else sub1(s, LOADER_WP2_OLD, LOADER_WP2_NEW)
        s = s.replace("+ path-signature vote members (lcm_sg.py)", "+ path-signature vote members (lcm_sg.py) + RawHead v2 vote member (lcm_rh2.py)")
        solver = solver0 + "+RH2"; s = sub1(s, f'name = "{solver0}"', f'name = "{solver}"'); (pk / "submission.py").write_text(s)
        t = t.replace(" + four path-signature vote members.**", f" + four path-signature vote members + one RawHead v2 vote member (section {a.rh2_letter}).**", 1)
        t = sub1(t, "- Added on top by team member lcm (sections A,", f"- Added on top by team member lcm (section {a.rh2_letter}: the RawHead v2 vote member `lcm_rh2.py`, `lcm_rh2_config.json`, "
                                                               "`lcm_rh2_maps.npz`; sections A,")
        t = t.replace("path-signature vote members) — declaration", "path-signature vote members, RawHead v2 vote member) — declaration", 1)
        gtxt = section_g(a.rh2_vote, a.every, a.warm, a.d, a.cap).replace("\n## G. RawHead v2", f"\n## {a.rh2_letter}. RawHead v2", 1)
        if a.head_module == "pkg_lcm_rh2_fast": gtxt = gtxt.replace("PCA to 20 dimensions (exact SVD)", "PCA to 20 dimensions (exact, through the eigendecomposition of the window-by-window Gram matrix)")
        i = t.index("\n## C. Data and method declaration"); t = t[:i] + gtxt + t[i:]
        mk = "section E)"; j = t.index("- Model:", t.index("## C. Data and method declaration")); k_ = t.index(mk, j) + len(mk)
        t = t[:k_] + f"; + 1 RawHead v2 vote-only member (vote {a.rh2_vote:g}, section {a.rh2_letter}; fitted within each session on label-free consensus targets, nothing fitted offline)" + t[k_:]
        ch["rh2"] = rcfg
    old = json.loads((pk / "RECEIPT_lcm_lf6.json").read_text())
    rec = dict(old, built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder="scripts/build_d1_packages.py " + " ".join(sys.argv[1:]), solver=solver,
               d1_of=dict(package=str(BASE), zip_sha256=bsha), d1_changes=ch, head_module=a.head_module if a.rh2_vote is not None else None, rh2_maps_sha256=MAPS_SHA if a.rh2_vote is not None else None)
    (pk / "RECEIPT_lcm_lf6.json").write_text(json.dumps(rec, indent=1, default=str))
    i = t.index("\n## F. File manifest"); t = t[:i].rstrip("\n") + "\n"
    rows = [(p.name, p.stat().st_size, digest(p)) for p in sorted(pk.iterdir()) if p.is_file() and p.name != "README.md"]
    t += "\n## F. File manifest (sha256 of every other file of this ZIP)\n\n| file | bytes | sha256 |\n|---|---|---|\n" + "".join(f"| `{n}` | {s_:,} | `{h}` |\n" for n, s_, h in rows)
    (pk / "README.md").write_text(t)
    import re
    hd = re.findall(r"^## ([A-Z])\. ", t, flags=re.M); assert len(hd) == len(set(hd)), ("README section letters repeat", hd)
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pk.iterdir()):
            if p.is_file(): z.write(p, p.name)
    with zipfile.ZipFile(zf) as z:
        assert z.testzip() is None and all("/" not in n for n in z.namelist())
        for n in z.namelist(): assert z.read(n) == (pk / n).read_bytes(), n
    # ---- check folders
    C = out / "check"; C.mkdir()
    if a.rh2_vote is not None:
        v0 = C / "rh2_v0"; links(pk, v0, {"lcm_rh2_config.json"}); (v0 / "lcm_rh2_config.json").write_text(json.dumps(dict(rcfg, vote=0.0), indent=1))
        off = C / "rh2_off"; links(pk, off, {"lcm_rh2_config.json"}); (off / "lcm_rh2_config.json").write_text(json.dumps(dict(rcfg, enabled=False), indent=1))
    base_round = PK / bn / "check/round_k0_p1"; rd = C / "round_k0_p1"; rd.mkdir()
    for p in sorted(base_round.iterdir()):
        if p.name in ("lcm_lf_config.json", "lcm_sg_config.json"): continue
        tgt = Path(os.readlink(p)) if p.is_symlink() else None
        if tgt is None: raise SystemExit(f"unexpected non-link in base round folder: {p}")
        (rd / p.name).symlink_to(pk / p.name if tgt.parent == BASE else tgt)
    for p in sorted(pk.iterdir()):
        if p.is_file() and not (rd / p.name).exists() and p.name not in ("lcm_lf_config.json", "lcm_sg_config.json"): (rd / p.name).symlink_to(p)
    rl = json.loads((base_round / "lcm_lf_config.json").read_text()); rs = json.loads((base_round / "lcm_sg_config.json").read_text())
    (rd / "lcm_lf_config.json").write_text(json.dumps(dict(rl, w_lf=lfc["w_lf"]), indent=1)); (rd / "lcm_sg_config.json").write_text(json.dumps(dict(rs, vote=sgc["vote"]), indent=1))
    # ---- manifest -> results/tables/d1_package.md (section of this package replaced, others kept)
    allrows = [(p.name, p.stat().st_size, digest(p)) for p in sorted(pk.iterdir()) if p.is_file()]; bh = {p.name: digest(p) for p in BASE.iterdir() if p.is_file()}
    key = f"## {a.name} — manifest (scripts/build_d1_packages.py)"
    M = [key, "", f"- Command: `python -B scripts/build_d1_packages.py {' '.join(sys.argv[1:])}`", f"- Folder `{pk}`; Solver `{solver}`; base `{BZ}` (sha256 `{bsha}`)",
         f"- ZIP `{zf}` — {zf.stat().st_size:,} bytes, sha256 `{digest(zf)}` ({len(allrows)} files, all in the ZIP root)",
         f"- Changes: `{json.dumps(ch)}`", f"- Check folders `{C}`: " + ", ".join(sorted(p.name for p in C.iterdir())), "", "| file | bytes | sha256 | vs base |", "|---|---|---|---|"]
    M += [f"| `{n}` | {s_:,} | `{h}` | {'= base' if bh.get(n) == h else 'changed' if n in bh else 'new'} |" for n, s_, h in allrows]
    tab = ROOT / "results/tables/d1_package.md"; old_t = tab.read_text()
    if key in old_t:
        i = old_t.index(key); j = old_t.find("\n## ", i + 1); old_t = old_t[:i].rstrip("\n") + ("\n\n" + old_t[j + 1:] if j > 0 else "")
    tab.write_text(old_t.rstrip("\n") + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M[:7]))


if __name__ == "__main__":
    main()
