"""K0 and K0 + G sealed packages (user decision 11/18 ~11:45; results/tables/k0g_package.md).

K0  (offline tag R5nrt+vB1.5+LF0.375)            = S1 r2 (R5a2 + routing + LF6 0.375; work/legacy/track2_local/packages/r5a2_lf6_r2, all checks PASS) with the votes of
    jm's member groups E1 / SP / A1 / C1 multiplied by 1.5. Code: S1 r2 files unchanged, except lcm_lf.py = the P2 file (r5a2_lf6_rlg_p2, sha 629d4648…; its
    relabel gate is OFF by config -> gate code not installed; its bundle_vote_factor switch multiplies info["w"] of the 18 bundle members in place), config
    = S1 config + relabel_gate false, bundle_vote_factor 1.5, bundle_idx (checked against final_members.pt names / design votes), seed false; no seed, no gate.
K0G (offline tag R5nrt+vB1.5+LF0.375+LFXgsgtop4@0.5) = K0 + lcm_sg.py (src/track2_lcm/pkg_lcm_sg.py) + the four path-signature members fitted on all public
    windows by scripts/k0g_fit.py --round all (lcm_sg_<i>.npz, lcm_sg_prior.npz, lcm_sg_config.json, vote 0.5 total), appended after LF6 as vote-only members.
Check folders (symlinks, not shipped) under <out>/check: K0: bvf10 (factor 1.0 -> must equal S1 r2), round_k0_p1 (jm's round k0 p1 weights
verify9r5a2_p1k0_fast + our round LF6 + this code); K0G: sg_v0 (G vote 0 -> must equal K0), round_k0_p1 (+ the round-p1 G fit of k0g_fit.py --round p1).
Nothing under track2_jm is written; no existing package is edited (new folders only).
  python -B scripts/build_k0g_package.py --which k0 --name r5a2_lf6_k0
  python -B scripts/build_k0g_package.py --which k0g --name r5a2_lf6_k0g4 --fit work/legacy/track2_local/k0g/fit_all_a --fit-round work/legacy/track2_local/k0g/fit_p1"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, json, shutil, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; PK = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages'))
S1 = PK / "r5a2_lf6_r2/r5a2_lf6_r2"; S1ZIP = PK / "r5a2_lf6_r2/PROTEUS_r5a2_lf6_r2.zip"; S1SHA = "faef664c378d91226458239476fff62f11d97ffeda4e6c0966ed6c4e44008712"
P2LF = PK / "r5a2_lf6_rlg_p2/r5a2_lf6_rlg_p2/lcm_lf.py"; P2LFSHA = "629d46489f8a39bbf9a05bdf3cb6e162297fcb62dd9815b5cb1ba10d2b09dd1a"
RSRC = PK / "r5a2_lf6_rlg_r2/check/src"; RLF = PK / "r5a2_lf6_rlg_r2/check/round_k0_p1"          # jm's round k0 p1 files (copies, sha in FORCED_SOURCES.json) + our round LF6
RSHA = {"round_final_bufmode.pt": "b99cd1f5eefe8872cc43f592c0f0d939ed88eb85ed1852828f0e6426b2e363a8", "round_final_members.pt": "5cbbf7d101892fafe2d53068220405b5aefd9732bda9a61f561c2a22671acfd4",
        "round_final_route.pt": "26ba3002d7c7175b94d3cf5c88afe5587b18e53574546efdc826439bc479a7ef", "round_ident_tables.npz": "495adb58c9fc0dbee33e229a4fbb3c6a859922a659bdf9b451826da87df27034"}
BUNDLES = {"E1": "e1:", "SP": "sp:", "A1": "s2a:", "C1": "s2c:"}; FACTOR = 1.5
SG_SRCS = {"ref": ROOT / "src/track2_lcm/pkg_lcm_sg.py", "fast": ROOT / "src/track2_lcm/pkg_lcm_sg_fast.py"}
JM_STATEMENT = (
    "\n## Origin and authorship of the members (team statement)\n"
    "- **The R5a2 ensemble in this ZIP is the work of team member jm** (KU_MAILAB): all 79 ensemble members (the EA and Riemannian networks, the transform "
    "and classical members, and the member groups E1 / SP / A1 / C1 / M of items 7–9 of the method description), the known-participant identification and the personal "
    "experts of the routing, the test-time adaptation (T3A, prototypes, personal heads) and the inference code. jm designed, trained and packaged them "
    "(jm's package `PROTEUS_final_v4a_p1a_r5a2_fast.zip`, sha256 `f84b60c955c99abb230c8f066f8761f7a563a90ea49fa0b54a89ef53bdc03dad`); its files are used "
    "unchanged: `final_lib.py`, `final_members.pt`, `final_route.pt`, `final_bufmode.pt`, `ident_tables.npz`, `tta_core.py`, `tta_ops.py`, `tta_ops3.py`, "
    "`tta_ops_ra.py`, `zoo.py`, `xr_ident_stream.py`, `fx_tslr.py`, `a1_feats.py`, `c1_feats.py`, `e1_feats.py`, `m_feats.py`, `sp_feats.py`, and the description "
    "of the method, training and validation above the line \"Additions to the R5a2 package\".\n"
    "- Added on top by team member lcm (sections A, D{E} below): {ADD}, the loader line and Solver name of `submission.py`, and the declaration sections.\n")
NAME0 = 'name = "FXv4-p1a-R5a2+LF6"'; IMP0 = "        import final_lib, lcm_lf\n"
RET0 = "        return lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta)   # + lcm LF6 as vote-only members (lcm_lf.py)\n"
RET_G = "        return lcm_sg.wrap(lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta), d, meta)   # + LF6 (lcm_lf.py) + path-signature vote members (lcm_sg.py)\n"
REPLACED = ("lcm_lf.py", "lcm_lf_config.json", "submission.py", "README.md", "RECEIPT_lcm_lf6.json")


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def bundle_idx(members_file):
    import torch
    ck = torch.load(members_file, map_location="cpu", weights_only=False); names = [str(n) for n in ck["names"]]; w = [float(x) for x in ck["w"]]
    ev = ck["design"]["extra_votes"]; out = {}
    for g, pre in BUNDLES.items():
        ix = [i for i, n in enumerate(names) if n.startswith(pre)]; assert ix and abs(sum(w[i] for i in ix) - float(ev[g])) < 1e-9, (g, ix, ev)
        out[g] = ix
    assert len({i for v in out.values() for i in v}) == sum(len(v) for v in out.values())
    return out, {g: [names[i] for i in ix] for g, ix in out.items()}, {g: float(ev[g]) for g in BUNDLES}


def link_copy(src, dst, skip):
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.is_file() and p.name not in skip: (dst / p.name).symlink_to(p)


def readme(which, sgcfg, fitrec, bv, rows, sg_src="ref", jm=False):
    t = (S1 / "README.md").read_text()
    o1 = "> **This ZIP = the R5a2 package described below + LF6 vote members.**"
    n1 = ("> **This ZIP = the R5a2 package described below + LF6 vote members + member-group votes x 1.5" + (" + four path-signature vote members" if which == "k0g" else "") + ".**")
    assert t.count(o1) == 1; t = t.replace(o1, n1)
    if jm:
        add = "the six LF6 vote members (`lcm_lf.py`, `lcm_lf_config.json`, `lcm_lf_0.pt` … `lcm_lf_5.pt`), the member-group vote factor" + (", the four path-signature vote members (`lcm_sg.py`, `lcm_sg_config.json`, `lcm_sg_*.npz`)" if which == "k0g" else "")
        js = JM_STATEMENT.replace("{E}", ", E" if which == "k0g" else "").replace("{ADD}", add); om = "\n## Method (inference, per session, causal and label-free)"
        assert t.count(om) == 1; t = t.replace(om, js + om, 1)
    o2 = "# Additions to the R5a2 package in this ZIP (LF6 vote members) — declaration"
    assert t.count(o2) == 1; t = t.replace(o2, "# Additions to the R5a2 package in this ZIP (LF6 vote members, member-group votes" + (", path-signature vote members" if which == "k0g" else "") + ") — declaration")
    o3 = "byte-identical). The sections below"; assert t.count(o3) == 1
    t = t.replace(o3, "byte-identical; `lcm_lf.py` additionally carries switches that are OFF or neutral in this ZIP except the member-group vote factor). The sections below")
    D = ("\n## D. Member-group votes (`bundle_vote_factor` in `lcm_lf_config.json`)\n"
         f"- The votes of four member groups of the ensemble are multiplied by {FACTOR:g}: connectivity (E1, {len(bv['E1'])} members, 0.5 -> {0.5 * FACTOR:g}), signed slow potentials "
         f"(SP, {len(bv['SP'])}, 0.25 -> {0.25 * FACTOR:g}), whitened slow path (A1, {len(bv['A1'])}, 0.5 -> {0.5 * FACTOR:g}) and instantaneous-map / envelope dynamics (C1, {len(bv['C1'])}, "
         f"1.0 -> {FACTOR:g}) (items 7–8 of the method). Every other vote, member and operator is unchanged; this is a change of four numbers, no training.\n"
         "- The relabel-gate code in `lcm_lf.py` is switched off (`relabel_gate` false) and is not installed; no stored training windows are used (`seed` false).\n")
    E = ""
    if which == "k0g":
        ms = sgcfg["members"]; fits = fitrec["fits"]
        desc = "; ".join(f"`{m['name'].split('.')[0]}`: {m['lo']:g}–{m['hi']:g} Hz, {m['m']} components, levels 1–{m['lev']}" + (f", every {m['stride']}th sample" if m["stride"] > 1 else "")
                         + f", {fits[m['name']]['d']} features" for m in ms)
        E = ("\n## E. Path-signature vote members (`lcm_sg.py`, `lcm_sg_config.json`, `lcm_sg_0.npz` … `lcm_sg_3.npz`, `lcm_sg_prior.npz`)\n"
             f"- Four classical members, numpy only. Per window, causally within the session: (1) Euclidean alignment of the delivered window with the running mean "
             "covariance of the session's windows so far (prior = the mean training covariance, weight 8 windows; the same arithmetic as the ensemble's EA input); "
             "(2) FFT band-pass, projection on the m whitened principal components of the training band signal, plus a time channel (0 → 1 over the window) = a "
             "time-augmented path; (3) the truncated **path signature** of that path (iterated integrals of the piecewise-linear path, levels 1 to 2 or 3; level-k "
             "terms scaled sign(s)|s|^(1/k)); (4) causal running standardisation of the features (running mean / variance of the session's windows so far with "
             "the training prior, weight 8), clipped at ±6; (5) multinomial logistic regression → class posterior.\n"
             f"- Members: {desc}.\n"
             f"- Use: their posteriors are appended after LF6 as VOTE-ONLY members, equal vote {sgcfg['vote'] / len(ms):g} each = {sgcfg['vote']:g} in total. They are not part "
             "of T3A, the prototype step, the personal heads or the participant identification. With their vote set to 0 the package returns the decisions of the "
             "same ZIP without them exactly (checked on the 14 public sessions).\n"
             "- State (window count, alignment covariance sum, running feature sums) lives on the member object, is reset at each session (`reset_state`) "
             "and never crosses sessions. No labels, participant ids or metadata are used; the time channel is the sample index inside the window.\n"
             f"- Training (offline, public data only, deterministic, no random seed): `python scripts/k0g_fit.py --round all` = the recipe of the team's "
             f"member scan (`scripts/g_scan.py`): all {fitrec['n_train']:,} public windows ({fitrec['n_train_people']} participants, {fitrec['n_train_sessions']} sessions), "
             "EA per session with full-session statistics, PCA on the training band signal, per-session feature standardisation, logistic regression "
             "(class-balanced, C chosen from {0.001, 0.01, 0.1, 1} by 3-fold cross-validation grouped by participant: "
             + ", ".join(f"{fits[m['name']]['C']:g}" for m in ms) + f"). numpy {fitrec['numpy']}, scikit-learn {fitrec['sklearn']} (training only); "
             f"fit time {fitrec['seconds']:.0f} s on one CPU core. Two independent fits give identical coefficients.\n"
             "- Selection (declared): the four members are the top four of a pre-registered scan of new member families on the team's local rounds "
             "(public data, leave-participants-out), bundled with equal votes.\n")
    o4 = "\n## C. Data and method declaration"; assert t.count(o4) == 1; t = t.replace(o4, D + E + o4)
    o5 = "+ 6 FBCNetLF vote-only members (total vote 0.375)."; assert t.count(o5) == 1
    t = t.replace(o5, o5[:-1] + f"; member-group votes of E1 / SP / A1 / C1 x {FACTOR:g} (section D)" + ("; + 4 path-signature vote-only members (total vote 0.5, section E)." if which == "k0g" else "."))
    o6 = "- Compute: about 3.2 GPU-hours on RTX 3090-class GPUs for all training stages (ensemble members 8,526 s, personal experts 1,610 s, LF6 1,242 s)."
    assert t.count(o6) == 1
    if which == "k0g":
        ms_txt = ("about 4 ms per window on one CPU core (numpy; signature sums computed as matrix products), about +1–1.5 min" if sg_src == "fast" else
                  "about 7 ms per window on one CPU core (numpy), about +2–3 min")
        t = t.replace(o6, o6[:-1] + f"; path-signature members {fitrec['seconds']:.0f} s on one CPU core. Inference: the four path-signature members add {ms_txt} over a sealed set of about 20,000 windows.")
    t = t.rstrip("\n") + ("\n- No seed tables / stored training windows; no external data; no pretrained weights or foundation models.\n" if which == "k0g" else "\n- No seed tables / stored training windows.\n")
    t += "\n## F. File manifest (sha256 of every other file of this ZIP)\n\n| file | bytes | sha256 |\n|---|---|---|\n" + "".join(f"| `{n}` | {s:,} | `{h}` |\n" for n, s, h in rows)
    return t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--which", required=True, choices=["k0", "k0g"]); ap.add_argument("--name", required=True)
    ap.add_argument("--fit", default=None); ap.add_argument("--fit-round", default=None)
    ap.add_argument("--sg-src", default="ref", choices=sorted(SG_SRCS)); ap.add_argument("--jm-statement", action="store_true", help="README: explicit origin / authorship of jm's members (user 11/18 ~13:30)"); a = ap.parse_args()
    out = PK / a.name; pk = out / a.name; zf = out / f"PROTEUS_{a.name}.zip"; assert not out.exists(), f"{out} exists: choose a new folder"
    assert digest(S1ZIP) == S1SHA, "not the S1 r2 ZIP"; assert digest(P2LF) == P2LFSHA, "not the P2 lcm_lf.py"
    with zipfile.ZipFile(S1ZIP) as z:
        names = sorted(z.namelist())
        for n in names: assert z.read(n) == (S1 / n).read_bytes(), f"S1 r2 folder differs from its ZIP: {n}"
    for n, h in RSHA.items(): assert digest(RSRC / n) == h, n
    bi, bn, bvv = bundle_idx(S1 / "final_members.pt"); bir, _, _ = bundle_idx(RSRC / "round_final_members.pt"); assert bi == bir, ("round bundle indices differ", bi, bir)
    fitrec = sgcfg = None
    if a.which == "k0g":
        fit, fitr = Path(a.fit), Path(a.fit_round); fitrec = json.loads((fit / "fit.json").read_text()); fr = json.loads((fitr / "fit.json").read_text())
        assert fitrec["round"] == "all" and fitrec["n_train"] == 2655 and fitrec["n_train_sessions"] == 14 and fr["round"] == "p1", (fitrec["round"], fr["round"])
        assert all(v["bitwise"] for v in fr["vs_stored_dumps"].values()) or max(v["max_abs_diff"] for v in fr["vs_stored_dumps"].values()) <= 1e-6, fr["vs_stored_dumps"]
        sgcfg = json.loads((fit / "lcm_sg_config.json").read_text())
    pk.mkdir(parents=True); (out / "src").mkdir()
    with zipfile.ZipFile(S1ZIP) as z:
        for n in names:
            if n not in REPLACED: (pk / n).write_bytes(z.read(n))
    shutil.copy(P2LF, pk / "lcm_lf.py")
    cfg0 = json.loads((S1 / "lcm_lf_config.json").read_text()); cfg = dict(cfg0, relabel_gate=False, bundle_vote_factor=FACTOR, bundle_idx=bi, seed=False)
    (pk / "lcm_lf_config.json").write_text(json.dumps(cfg, indent=1))
    solver = "FXv4-p1a-R5a2+LF6+B1.5" + ("+SG4" if a.which == "k0g" else ""); t = (S1 / "submission.py").read_text()
    assert t.count(NAME0) == 1 and t.count(IMP0) == 1 and t.count(RET0) == 1; t = t.replace(NAME0, f'name = "{solver}"')
    if a.which == "k0g":
        t = t.replace(IMP0, "        import final_lib, lcm_lf, lcm_sg\n").replace(RET0, RET_G)
        shutil.copy(SG_SRCS[a.sg_src], pk / "lcm_sg.py"); (pk / "lcm_sg_config.json").write_text(json.dumps(sgcfg, indent=1))
        for e in sgcfg["members"]: shutil.copy(Path(a.fit) / e["file"], pk / e["file"])
        shutil.copy(Path(a.fit) / sgcfg["prior_file"], pk / sgcfg["prior_file"])
    (pk / "submission.py").write_text(t)
    old = json.loads((S1 / "RECEIPT_lcm_lf6.json").read_text())
    rec = dict(old, readme_jm_statement=bool(a.jm_statement), sg_src=a.sg_src if a.which == "k0g" else None, built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder="scripts/build_k0g_package.py", base=dict(package=str(S1), zip_sha256=S1SHA), solver=solver,
               offline_tag="R5nrt+vB1.5+LF0.375" + ("+LFXgsgtop4@0.5" if a.which == "k0g" else ""), lcm_lf_py=dict(source=str(P2LF), sha256=P2LFSHA),
               relabel_gate=False, seed=False, bundle_vote_factor=FACTOR, bundle_members=bn, bundle_votes=bvv)
    if a.which == "k0g":
        rec.update(sg=dict(module=f"lcm_sg.py ({SG_SRCS[a.sg_src].relative_to(ROOT)})", fit_dir=str(a.fit), fit=fitrec, vote=sgcfg["vote"],
                           files={p.name: digest(p) for p in sorted(pk.glob("lcm_sg*"))}))
    (pk / "RECEIPT_lcm_lf6.json").write_text(json.dumps(rec, indent=1, default=str))
    rows = [(p.name, p.stat().st_size, digest(p)) for p in sorted(pk.iterdir()) if p.is_file() and p.name != "README.md"]
    (pk / "README.md").write_text(readme(a.which, sgcfg, fitrec, bn, rows, a.sg_src, a.jm_statement))
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pk.iterdir()):
            if p.is_file(): z.write(p, p.name)
    with zipfile.ZipFile(zf) as z:
        assert z.testzip() is None and all("/" not in n for n in z.namelist())
        for n in z.namelist(): assert z.read(n) == (pk / n).read_bytes(), n
    # ---- check folders (symlinks; not shipped)
    C = out / "check"; C.mkdir()
    if a.which == "k0":
        d = C / "bvf10"; link_copy(pk, d, {"lcm_lf_config.json"}); (d / "lcm_lf_config.json").write_text(json.dumps(dict(cfg, bundle_vote_factor=1.0), indent=1))
    else:
        d = C / "sg_v0"; link_copy(pk, d, {"lcm_sg_config.json"}); (d / "lcm_sg_config.json").write_text(json.dumps(dict(sgcfg, vote=0.0), indent=1))
    rd = C / "round_k0_p1"; skip = {"final_members.pt", "final_route.pt", "final_bufmode.pt", "ident_tables.npz", "lcm_lf_config.json"} | {f"lcm_lf_{i}.pt" for i in range(6)}
    if a.which == "k0g": skip |= {p.name for p in pk.glob("lcm_sg*") if p.suffix in (".npz", ".json")}
    link_copy(pk, rd, skip)
    for n in ("final_members.pt", "final_route.pt", "final_bufmode.pt", "ident_tables.npz"): (rd / n).symlink_to(RSRC / f"round_{n}")
    for i in range(6): (rd / f"lcm_lf_{i}.pt").symlink_to((RLF / f"lcm_lf_{i}.pt").resolve())
    rcfg = json.loads((RLF / "lcm_lf_config.json").read_text()); rcfg = dict(rcfg, relabel_gate=False, bundle_vote_factor=FACTOR, bundle_idx=bi, seed=False)
    (rd / "lcm_lf_config.json").write_text(json.dumps(rcfg, indent=1))
    if a.which == "k0g":
        rs = json.loads((Path(a.fit_round) / "lcm_sg_config.json").read_text()); (rd / "lcm_sg_config.json").write_text(json.dumps(rs, indent=1))
        for e in rs["members"]: (rd / e["file"]).symlink_to(Path(a.fit_round) / e["file"])
        (rd / rs["prior_file"]).symlink_to(Path(a.fit_round) / rs["prior_file"])
    # ---- manifest -> results/tables/k0g_package.md (section of this package replaced, others kept)
    allrows = [(p.name, p.stat().st_size, digest(p)) for p in sorted(pk.iterdir()) if p.is_file()]
    key = f"## {a.name} — manifest (scripts/build_k0g_package.py --which {a.which})"
    M = [key, "", f"- Folder `{pk}`; Solver `{solver}`; offline tag `{rec['offline_tag']}`; relabel gate OFF; seed OFF; bundle_vote_factor {FACTOR:g} on {sum(len(v) for v in bi.values())} members {dict((g, v) for g, v in bi.items())}",
         f"- ZIP `{zf}` — {zf.stat().st_size:,} bytes, sha256 `{digest(zf)}` ({len(allrows)} files, all in the ZIP root)",
         f"- Base: S1 r2 `{S1ZIP}` sha256 `{S1SHA}`; lcm_lf.py = P2 file sha256 `{P2LFSHA}`" + (f"; G fit `{a.fit}` (round all), round fit `{a.fit_round}`" if a.which == "k0g" else ""),
         f"- Check folders `{C}`: " + ", ".join(sorted(p.name for p in C.iterdir())), "", "| file | bytes | sha256 | vs S1 r2 |", "|---|---|---|---|"]
    s1h = {n: digest(S1 / n) for n in names}
    M += [f"| `{n}` | {s:,} | `{h}` | {'= S1 r2' if s1h.get(n) == h else 'changed' if n in s1h else 'new'} |" for n, s, h in allrows]
    tab = ROOT / "results/tables/k0g_package.md"; old_t = tab.read_text() if tab.exists() else "# K0 / K0 + G sealed packages (user 11/18 ~11:45)\n"
    if key in old_t:
        i = old_t.index(key); j = old_t.find("\n## ", i + 1); old_t = old_t[:i].rstrip("\n") + ("\n\n" + old_t[j + 1:] if j > 0 else "")
    tab.write_text(old_t.rstrip("\n") + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M[:6]))


if __name__ == "__main__":
    main()
