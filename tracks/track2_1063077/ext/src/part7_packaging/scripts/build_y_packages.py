"""Y packages of branch S (results/tables/s_stack.md "c3rh-free set"; main's request 11/19 03:45; results in results/tables/twin_package.md "Y packages").
Base = K0 + G fast (jm) r5a2_lf6_k0g4_fast_jm (not modified); the parts are the ones of the checked twins (scripts/build_twin_packages.py) + G vote + WinPrior2:
  --b16        final_bufmode.pt = jm's r5m2 file (b16 twin)
  --seed       final_lib.py / final_members.pt / final_route.pt = the checked b15 files, config seed true, lcm_lf.py comment fix (seed twin)
  --g-vote V   total vote of the four path-signature members (lcm_sg_config.json "vote"; base 0.5)
  --wp2 W,g    WinPrior2 (code text of scripts/build_wp2_package.py: _WP2Adapter, use_winprior2) appended to lcm_lf.py + apply_winprior2(m, d); config
               "winprior2": {W, gamma}. It is installed AFTER lcm_sg.wrap (lcm_sg rebuilds jm's adapter under _LFFront and asserts a plain tta_core.Adapter
               there), so submission.py calls lcm_lf.apply_winprior2(lcm_sg.wrap(...), d): the last operator on the final posterior, as f_replay's wp2_apply.
  Yb = --b16 --g-vote 0.75 --wp2 36,0.5 ; Ya = --b16 --seed --g-vote 0.75 --wp2 36,0.5 ; Yd = --seed --g-vote 0.75 --wp2 36,0.5
Check folders (symlinks, not shipped) under <out>/check: wp2_off (gamma 0 -> offline wp2_apply of its posteriors must give the package decisions),
twin_eq (gamma 0 and G vote 0.5 -> must equal the twin run TB / TS; not for b16 + seed), seed_off (seed packages: seed_F = {}), round_k0_p1.
  python -B scripts/build_y_packages.py --name r5a2_lf6_k0g475_fast_yb_jm --b16 --g-vote 0.75 --wp2 36,0.5"""
import sys
sys.dont_write_bytecode = True
import argparse, importlib.util, io, json, os, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mod(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


TW = _mod("tw", ROOT / "scripts/build_twin_packages.py"); WP = _mod("wp", ROOT / "scripts/build_wp2_package.py"); sub1 = TW.sub1; digest = TW.digest
i0 = WP.WP2_CODE.index("class _WP2Adapter"); i1 = WP.WP2_CODE.index("_wrap_pre_wp2 = wrap")
WP2_CODE = ("\n\n# ------------------------------------------------------------------------------------------------ WinPrior2 (code of scripts/build_wp2_package.py;\n"
            "# installed by apply_winprior2 AFTER lcm_sg.wrap, called by submission.py; scripts/build_y_packages.py)\n" + WP.WP2_CODE[i0:i1].rstrip("\n") + "\n\n\n"
            "def apply_winprior2(m, d):\n"
            "    \"\"\"WinPrior2 as the last operator of the finished model (after lcm_sg.wrap); config winprior2 absent / null -> m unchanged.\"\"\"\n"
            "    cfg = json.loads((Path(d) / \"lcm_lf_config.json\").read_text())\n"
            "    if cfg.get(\"winprior2\"):\n"
            "        m.reset_state(); use_winprior2(m, cfg); m.reset_state()\n"
            "    return m\n")
WP2_RISK = {(36, 0.5): ("+0.32", "+0.43", "−0.10", 2), (36, 0.25): ("+0.14", "+0.22", "−0.01", 3)}   # rb_wp2_all.md rows wp2_36-0.5 / wp2_36-0.25 (rec / run0 / win, U up)
RET_G = "        return lcm_sg.wrap(lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta), d, meta)   # + LF6 (lcm_lf.py) + path-signature vote members (lcm_sg.py)\n"
RET_W = ("        return lcm_lf.apply_winprior2(lcm_sg.wrap(lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta), d, meta), d)   "
         "# + LF6 (lcm_lf.py) + path-signature vote members (lcm_sg.py) + WinPrior2 last (lcm_lf.py)\n")
SEED_PT = ("> Where the text below says that no training window, training feature or training label is stored in the package or used at evaluation time (title, step 6,\n"
           "> \"This build (R4n)\", Files), or that `tta_ops_ra.PHeadR` is not part of the pipeline, section B at the end takes precedence for this ZIP: labelled head features of\n"
           "> public training windows ARE stored in `final_route.pt` and ARE used for sessions identified as a public participant.")


def readme(t, b15_readme, a, vote, wp2, r5m2_sha, buf_sha, seed_rec):
    pts = ["LF6 vote members", "member-group votes x 1.5", f"four path-signature vote members (total vote {vote:g})"] + (["seeded personal heads (section B)"] if a.seed else []) \
        + (["jm's batch-norm buffer mode `b16` instead of `auth16` (section G)"] if a.b16 else []) + (["WinPrior2 as the last operator (section H)"] if wp2 else [])
    chg = (["`final_lib.py` (two loader lines), `final_members.pt` (personal-head pipeline entry), `final_route.pt` (seed tables added), all three for the seeding step (section B)"] if a.seed else []) \
        + (["`final_bufmode.pt` (jm's file of his b16 build, section G)"] if a.b16 else []) + ["`submission.py` (loader line and Solver name)"]
    t = sub1(t, TW.TOP_OLD, "> **This ZIP = the R5a2 package described below + " + " + ".join(pts) + ".** The R5a2 files are unchanged except " + ", ".join(chg) + "."
             + ("\n" + SEED_PT if a.seed else ""))
    lst = "its files are used unchanged: " + ("" if a.seed else "`final_lib.py`, `final_members.pt`, `final_route.pt`, ") + ("" if a.b16 else "`final_bufmode.pt`, ") + "`ident_tables.npz`,"
    t = sub1(t, TW.LIST_OLD, lst); pre = ""
    if a.seed: pre += ("- `final_lib.py`, `final_members.pt` and `final_route.pt` are jm's R5a2 files with jm's seeding step of his earlier builds R2–R4 put back (section B): the two "
                       "loader lines of `final_lib.load5` and the personal-head pipeline entry (`PHeadR` with its settings) are taken verbatim from jm's package "
                       "`PROTEUS_final_v4a_p1a_r4_fast.zip`; the seed tables in `final_route.pt` were computed with jm's table code (final_pack5 / final_pack7 `tables`) from the "
                       "members of this package. The seeded personal head (`tta_ops_ra.PHeadR`) and the seed-table design are jm's work.\n")
    if a.b16: pre += (f"- `final_bufmode.pt` is jm's own file from jm's b16 build (`PROTEUS_final_v4a_p1a_r5m2_fast.zip`, sha256 `{r5m2_sha}`; the file: sha256 `{buf_sha}`), "
                      "which selects jm's batch-norm buffer mode `b16` (section G). The buffer modes and their code are jm's.\n")
    t = sub1(t, TW.ADD_OLD, pre + TW.ADD_OLD)
    secs = ", ".join(["A"] + (["B"] if a.seed else []) + ["D", "E"] + (["G"] if a.b16 else []) + (["H"] if wp2 else []))
    items = (["putting jm's seeding step back into the R5a2 files (section B)"] if a.seed else []) + (["the choice of buffer mode `b16` (section G)"] if a.b16 else []) \
        + (["WinPrior2 (`_WP2Adapter`, `use_winprior2`, `apply_winprior2` in `lcm_lf.py`, section H)"] if wp2 else [])
    t = sub1(t, TW.ADD_OLD + "the six LF6", f"- Added on top by team member lcm (sections {secs} below): " + "".join(x + ", " for x in items) + "the six LF6")
    hp = ["LF6 vote members"] + (["seeded personal heads"] if a.seed else []) + ["member-group votes", "path-signature vote members"] + (["buffer mode b16"] if a.b16 else []) + (["WinPrior2"] if wp2 else [])
    t = sub1(t, TW.HDR_OLD, "# Additions to the R5a2 package in this ZIP (" + ", ".join(hp) + ") — declaration")
    diff = ["`submission.py`"] + (["`final_lib.py`, `final_members.pt`, `final_route.pt` (seeding step, section B)"] if a.seed else []) + (["`final_bufmode.pt` (buffer mode `b16`, section G)"] if a.b16 else [])
    t = sub1(t, TW.BODY_OLD, "Everything above this line" + (" (below the note at the top)" if a.seed else "") + " is the description of the R5a2 package, which this ZIP contains (all of its files except "
             + ", ".join(diff) + " are\nbyte-identical; `lcm_lf.py` additionally carries switches that are OFF or neutral in this ZIP except the member-group vote factor"
             + (", `seed` (true)" if a.seed else "") + (" and `winprior2`" if wp2 else "") + ").")
    t = sub1(t, TW.TOT_OLD, TW.TOT_NEW)
    t = sub1(t, "equal vote 0.125 each = 0.5 in total.", f"equal vote {vote / 4:g} each = {vote:g} in total.")
    if a.seed:
        i = b15_readme.index("## D. Seeded personal heads"); j = b15_readme.index("\n## E. Member-group votes"); B = b15_readme[i:j].rstrip("\n") + "\n"
        B = sub1(B, "## D. Seeded personal heads", "## B. Seeded personal heads")
        B = sub1(B, "(weight 1, refit staggered over 5 windows)", "(weight 1; all seeded heads are fitted at that window, then each window refits one fifth of them in turn, so every seeded "
                                                              "head is refit every 5 windows)")
        if a.b16: B = sub1(B, "members of this package with its own buffer mode (auth16))", "members of this package with buffer mode auth16 — the tables of the seed twin; this ZIP streams with b16, section G)")
        t = sub1(t, TW.D_HDR, "\n" + B + TW.D_HDR)
        t = sub1(t, TW.D_SEED_OLD, "is not installed. `seed` is true: the seeded personal heads of section B are used.\n")
        t = sub1(t, TW.ADAPT_OLD, "- Evaluation-time adaptation: causal (alignment, AdaBN, T3A, personal heads), from the delivered windows of the current session, with one\n"
                                  "  addition: for sessions identified as a public participant, up to 200 class-balanced PUBLIC training windows of that participant (head features with\n"
                                  "  their true labels, stored in the package) are added to the kernel-ridge history of the personal heads (section B). No label of any evaluation\n"
                                  "  window is used; all session state is reset per session; no evaluation data crosses sessions.")
        t = sub1(t, TW.ROUTE_OLD, "  participant-specific networks trained offline on public data (weight 0.1) and seeds the personal heads (section B).")
        t = sub1(t, TW.NOSEED_OLD, f"- Stored training-derived data: the seed tables of section B (head features and true labels of {seed_rec['rows']:,} public training windows, "
                                   f"{seed_rec['heads']} heads); no external data; no pretrained weights or foundation models.\n")
    GH = ""
    if a.b16:
        GH += ("\n## G. Batch-norm buffer mode `b16` (`final_bufmode.pt`)\n"
               "- `final_bufmode.pt` = `{\"bufmode\": \"b16\"}` (jm's file from his b16 build R5m2, see the statement at the top). `final_lib.load5` reads it; with `b16` the "
               "buffer selection `final_lib._BufSel` is not installed and the code path is the original one: every member network normalises over a batch of the newest "
               "window and the last 15 delivered windows of the session (step 2, \"last 16 windows\"), and the personal experts of the routing use the same buffer. This is the "
               "buffer of every build before R5a2 (R2, R4n, R5m). The paragraph \"Batch-norm buffer (this build: `auth16`)\" in the description above does not apply to this ZIP.\n"
               "- No training; the same members and weights. The buffer is causal, label-free and reset at every session.\n"
               "- Order dependence (measured, stated as a risk): the last-15-windows buffer helps when windows arrive in chronological order and hurts when they "
               "arrive fully shuffled. On the team's local leave-participants-out rounds (R5 base, 18 held jobs) `b16` minus `auth16` was +0.56 points in recording "
               "order, +0.04 with whole runs shuffled and −1.16 with all windows of a session shuffled. The official description delivers chronological windows "
               "in BIDS run order; if the sealed windows were fully shuffled, this choice would lose.\n")
    if wp2:
        GH += ("\n## H. WinPrior2 (`_WP2Adapter` in `lcm_lf.py`; `winprior2` in `lcm_lf_config.json`)\n"
               f"- The last operator on the final class posterior of every window (after the adapted ensemble, the routing, LF6 and the path-signature votes): soft counts "
               f"c = sum of the final posteriors BEFORE this operator of the previous n = min(t, W − 1) windows of the session (W = {wp2[0]}), slack a = W / 3, "
               f"E_k ← E_k ((n + 1) / 3 + a − c_k)^γ / mean, renormalised (γ = {wp2[1]:g}). It moves the decisions of a session slightly toward equal class counts over "
               "its last W windows (a prior that the three tasks occur about equally often within a session). Causal and label-free: it uses only the session's own past "
               "posteriors; its history holds the posteriors before the operator, so nothing feeds back; reset at every session; nothing crosses sessions. No training; "
               "W and γ are fixed numbers. Installed after the path-signature members by `lcm_lf.apply_winprior2` (called in `submission.py`). With γ = 0 the package "
               "returns the decisions without it exactly. Cost: well below 0.1 ms per window.\n"
               "- Order risk (measured, stated truthfully): WinPrior2 assumes that the windows of a session arrive in their recorded order, so that the last W "
               f"windows mix the three tasks. On the team's local leave-participants-out rounds (unrouted R5a2 + LF6 frame, 9 jobs x 3 seed sets, W {wp2[0]}, γ {wp2[1]:g}; "
               f"results/tables/rb_wp2_all.md) it gave {WP2_RISK[wp2][0]} points in recording order and {WP2_RISK[wp2][1]} with whole runs shuffled, but "
               f"**{WP2_RISK[wp2][2]} when all windows of a session are fully shuffled** ({WP2_RISK[wp2][3]} of 10 unseen participants up). It loses under a full shuffle. "
               "The official description delivers chronological windows in BIDS run order.\n")
    t = sub1(t, "\n## C. Data and method declaration", GH + "\n## C. Data and method declaration")
    t = sub1(t, TW.MODEL_OLD, f"; + 4 path-signature vote-only members (total vote {vote:g}, section E)" + ("; seeded personal heads (section B)" if a.seed else "")
             + ("; batch-norm buffer mode `b16` (section G)" if a.b16 else "") + ("; WinPrior2 last operator (section H)" if wp2 else "") + ".")
    return t


def main():
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--b16", action="store_true"); ap.add_argument("--seed", action="store_true")
    ap.add_argument("--g-vote", type=float, default=0.5); ap.add_argument("--wp2", default=""); ap.add_argument("--lf-vote", type=float, default=None); a = ap.parse_args()
    wp2 = (int(a.wp2.split(",")[0]), float(a.wp2.split(",")[1])) if a.wp2 else None; vote = float(a.g_vote)
    PK, BASE, BASE_ZIP = TW.PK, TW.BASE, TW.BASE_ZIP; out = PK / a.name; pk = out / a.name; zf = out / f"PROTEUS_{a.name}.zip"; assert not out.exists(), f"{out} exists"
    assert digest(BASE_ZIP) == TW.BASE_SHA
    with zipfile.ZipFile(BASE_ZIP) as z:
        names = sorted(z.namelist())
        for n in names: assert z.read(n) == (BASE / n).read_bytes(), n
    ld = lambda p: torch.load(p, map_location="cpu", weights_only=False); pk.mkdir(parents=True); (out / "src").mkdir()
    with zipfile.ZipFile(BASE_ZIP) as z:
        for n in names: (pk / n).write_bytes(z.read(n))
    cfg = json.loads((BASE / "lcm_lf_config.json").read_text()); sg = json.loads((BASE / "lcm_sg_config.json").read_text()); rec_x = {}; r5m2_sha = buf_sha = None; seed_rec = None
    if a.b16:
        r5m2_sha = digest(TW.JM_R5M2)
        with zipfile.ZipFile(TW.JM_R5M2) as z: b = z.read("final_bufmode.pt")
        assert str(torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)["bufmode"]) == "b16"; (pk / "final_bufmode.pt").write_bytes(b); buf_sha = digest(pk / "final_bufmode.pt")
        rec_x["bufmode"] = dict(value="b16", file_sha256=buf_sha, source=f"{TW.JM_R5M2}:final_bufmode.pt", source_zip_sha256=r5m2_sha)
    if a.seed:
        assert digest(TW.B15_ZIP) == TW.B15_SHA
        for n, h in TW.B15_FILES.items(): assert digest(TW.B15 / n) == h, n; (pk / n).write_bytes((TW.B15 / n).read_bytes())
        rt = ld(pk / "final_route.pt"); seed_rec = dict(rows=int(len(rt["seed_rows"])), heads=int(len(rt["seed_F"]))); assert seed_rec == dict(rows=1908, heads=32); del rt
        cfg["seed"] = True; lf = (pk / "lcm_lf.py").read_text(); (pk / "lcm_lf.py").write_text(sub1(lf, TW.LF_OLD, TW.LF_NEW))
        rec_x["seed"] = dict(on=True, from_zip_sha256=TW.B15_SHA, files=TW.B15_FILES, **seed_rec)
    sg["vote"] = vote; (pk / "lcm_sg_config.json").write_text(json.dumps(sg, indent=1))
    if a.lf_vote is not None and a.lf_vote != float(cfg["w_lf"]): cfg["w_lf"] = float(a.lf_vote); rec_x["lf_vote"] = a.lf_vote      # LF6 total vote (as build_d1_packages --lf-vote)
    s = (pk / "submission.py").read_text(); solver = "FXv4-p1a-R5a2" + ("s" if a.seed else "") + f"+LF6+B1.5+SG4@{vote:g}" + ("+b16" if a.b16 else "") + ("+WP2" if wp2 else "")
    s = sub1(s, f'name = "{TW.SOLVER0}"', f'name = "{solver}"')
    if wp2:
        lf = (pk / "lcm_lf.py").read_text(); assert "_WP2Adapter" not in lf; (pk / "lcm_lf.py").write_text(lf + WP2_CODE)
        cfg["winprior2"] = dict(W=wp2[0], gamma=wp2[1]); s = sub1(s, RET_G, RET_W)
    (pk / "submission.py").write_text(s); (pk / "lcm_lf_config.json").write_text(json.dumps(cfg, indent=1))
    old = json.loads((BASE / "RECEIPT_lcm_lf6.json").read_text())
    rec = dict(old, built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder="scripts/build_y_packages.py " + " ".join(sys.argv[1:]), solver=solver, base=dict(package=str(BASE), zip_sha256=TW.BASE_SHA),
               g_vote=vote, winprior2=dict(W=wp2[0], gamma=wp2[1]) if wp2 else None, **rec_x)
    (pk / "RECEIPT_lcm_lf6.json").write_text(json.dumps(rec, indent=1, default=str))
    t = readme((BASE / "README.md").read_text(), (TW.B15 / "README.md").read_text(), a, vote, wp2, r5m2_sha, buf_sha, seed_rec); (pk / "README.md").write_text(TW.manifest(t, pk))
    if a.lf_vote is not None and a.lf_vote != 0.375:
        t = sub1(t, "(0.0625 each = 0.375 in total,", f"({a.lf_vote / 6:.6g} each = {a.lf_vote:g} in total; the R5a2-only LF6 build used 0.375,")
        t = sub1(t, "6 FBCNetLF vote-only members (total vote 0.375)", f"6 FBCNetLF vote-only members (total vote {a.lf_vote:g})"); (pk / "README.md").write_text(TW.manifest(t, pk))
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pk.iterdir()):
            if p.is_file(): z.write(p, p.name)
    with zipfile.ZipFile(zf) as z:
        assert z.testzip() is None and all("/" not in n for n in z.namelist())
        for n in z.namelist(): assert z.read(n) == (pk / n).read_bytes(), n
    # ---- check folders
    C = out / "check"; C.mkdir()
    if wp2:
        d = C / "wp2_off"; TW.links(pk, d, {"lcm_lf_config.json"}); (d / "lcm_lf_config.json").write_text(json.dumps(dict(cfg, winprior2=dict(W=wp2[0], gamma=0.0)), indent=1))
        if not (a.b16 and a.seed):
            d = C / "twin_eq"; TW.links(pk, d, {"lcm_lf_config.json", "lcm_sg_config.json"})
            (d / "lcm_lf_config.json").write_text(json.dumps(dict(cfg, winprior2=dict(W=wp2[0], gamma=0.0)), indent=1)); (d / "lcm_sg_config.json").write_text(json.dumps(dict(sg, vote=0.5), indent=1))
    if a.seed:
        d = C / "seed_off"; TW.links(pk, d, {"final_route.pt"}); (d / "final_route.pt").symlink_to(TW.B15_SEED_OFF_ROUTE)
    br = PK / TW.BASE_NAME / "check/round_k0_p1"; rd = C / "round_k0_p1"; rd.mkdir()
    for p in sorted(br.iterdir()):
        if p.name in ("lcm_lf_config.json", "lcm_sg_config.json"): continue
        tgt = Path(os.readlink(p)); (rd / p.name).symlink_to(pk / p.name if tgt.parent == BASE else tgt)
    if a.b16: (rd / "final_bufmode.pt").unlink(); (rd / "final_bufmode.pt").symlink_to(pk / "final_bufmode.pt")
    if a.seed:
        for n in ("final_members.pt", "final_route.pt", "ident_tables.npz"): (rd / n).unlink(); (rd / n).symlink_to(Path(os.readlink(TW.SEED_ROUND / n)))
        assert digest(rd / "ident_tables.npz") == digest(br / "ident_tables.npz")
    rcfg = json.loads((br / "lcm_lf_config.json").read_text()); rcfg.update(seed=bool(a.seed)); rcfg.update(winprior2=dict(W=wp2[0], gamma=wp2[1])) if wp2 else None
    (rd / "lcm_lf_config.json").write_text(json.dumps(rcfg, indent=1)); rsg = json.loads((br / "lcm_sg_config.json").read_text()); (rd / "lcm_sg_config.json").write_text(json.dumps(dict(rsg, vote=vote), indent=1))
    # ---- manifest -> results/tables/twin_package.md (section of this package replaced, others kept)
    allrows = [(p.name, p.stat().st_size, digest(p)) for p in sorted(pk.iterdir()) if p.is_file()]; bh = {p.name: digest(p) for p in BASE.iterdir() if p.is_file()}
    key = f"## {a.name} — manifest (scripts/build_y_packages.py)"
    M = [key, "", f"- `{' '.join(sys.argv[1:])}`; Folder `{pk}`; Solver `{solver}`; base `{BASE_ZIP}` (sha256 `{TW.BASE_SHA}`)",
         f"- ZIP `{zf}` — {zf.stat().st_size:,} bytes, sha256 `{digest(zf)}` ({len(allrows)} files, all in the ZIP root)",
         f"- Check folders `{C}`: " + ", ".join(sorted(p.name for p in C.iterdir())), "", "| file | bytes | sha256 | vs base |", "|---|---|---|---|"]
    M += [f"| `{n}` | {s_:,} | `{h}` | {'= base' if bh.get(n) == h else 'changed' if n in bh else 'new'} |" for n, s_, h in allrows]
    tab = ROOT / "results/tables/twin_package.md"; old_t = tab.read_text()
    if key in old_t:
        i = old_t.index(key); j = old_t.find("\n## ", i + 1); old_t = old_t[:i].rstrip("\n") + ("\n\n" + old_t[j + 1:] if j > 0 else "")
    tab.write_text(old_t.rstrip("\n") + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M[:5]))
    print(json.dumps({n: "changed" for n, s_, h in allrows if bh.get(n) != h}))


if __name__ == "__main__":
    main()
