"""Twin packages of K0 + G fast (user directive 11/18 ~22:12 KST: "b16 twin and seed twin of K0 + G fast are built AND checked (C1-C7)";
results/tables/twin_package.md). Base = work/legacy/track2_local/packages/r5a2_lf6_k0g4_fast_jm (the 11/19 upload; sha 026434c1...; NOT modified).

  b16  r5a2_lf6_k0g4_fast_b16_jm  = base with ONE block changed: final_bufmode.pt = jm's own file of his b16 build (PROTEUS_final_v4a_p1a_r5m2_fast.zip,
       {"bufmode": "b16"}) instead of the r5a2 file ({"bufmode": "auth16"}). final_lib.load5 reads it; with b16 the buffer selection (_BufSel) is not
       installed = the stream of every build before R5a2 (newest window + the last 15 delivered). submission.py unchanged. README / RECEIPT updated.
  seed r5a2_lf6_k0g4_fast_seed_jm = base + the seed of the checked b15 package r5a2_lf6_seed_p2_b15 (scripts/build_f2n_plus_package.py; sha 59cf4773...):
       final_lib.py, final_members.pt, final_route.pt byte-identical to the b15 files (= base file + the inverse of jm's R4 -> R4n derivation + R5a2 auth16
       seed tables), lcm_lf_config.json = base config with seed true, lcm_lf.py = base file with the stale comment (L250-252) corrected (comment only),
       submission.py Solver name FXv4-p1a-R5a2s+LF6+B1.5+SG4. README: seed section B (b15 section D with the refit wording fixed), total vote 8.475.
Check folders (symlinks, not shipped) under <out>/check:
  b16 : sg_v0 (G vote 0), k0_b16 (K0 jm + b16 file = the expected result of sg_v0), round_k0_p1 (base round folder with the b16 file)
  seed: sg_v0 (G vote 0 = expected b15 seed-on run), seed_off (seed_F = {} = expected base), round_k0_p1 (seeded round members + round seed route
        of the b15 checks + round LF6 + round G fit)
Nothing under track2_jm is written; no existing package is edited (new folders only).
  python -B scripts/build_twin_packages.py --which b16|seed"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, io, json, os, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; PK = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages'))
BASE_NAME = "r5a2_lf6_k0g4_fast_jm"; BASE = PK / BASE_NAME / BASE_NAME; BASE_ZIP = PK / BASE_NAME / f"PROTEUS_{BASE_NAME}.zip"
BASE_SHA = "026434c119daf010e0540ae777821b7619a0bdf6ea12f0799e9b83bcddfb7d06"
K0J = PK / "r5a2_lf6_k0_jm/r5a2_lf6_k0_jm"; K0J_ZIP_SHA = "7048e357b7e6bb28045771b872a7fce855a48af119bbf3a0a879ca1997be25a8"
JM_R5M2 = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_jm/deliverables/PROTEUS_final_v4a_p1a_r5m2_fast.zip'))
B15N = "r5a2_lf6_seed_p2_b15"; B15 = PK / B15N / B15N; B15_ZIP = PK / B15N / f"PROTEUS_{B15N}.zip"; B15_SHA = "59cf4773a378373bf62ca00df948d4e5157575b0d82887162765d39f36cc70f0"
B15_FILES = {"final_lib.py": "c58c8fd4f46644931f9742df66ee9a7918c9817c1ef1c57dbe6f972836f74a10", "final_members.pt": "3c15e7ba2d9683739d93f555cd5b0ee9bef1ef367d7d94f47f8cdd43cf01645e",
             "final_route.pt": "8cfac1a7d25e2ea3bc01a1967a4117ee46ad47b03736074694a0f92af2449536"}
B15_SEED_OFF_ROUTE = PK / B15N / "src/variants/final_route_seed_off.pt"
SEED_ROUND = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/seed_chk_b15/round_k0_p1'))            # the b15 check's round folder (seeded round members, round seed route)
NAMES = {"b16": "r5a2_lf6_k0g4_fast_b16_jm", "seed": "r5a2_lf6_k0g4_fast_seed_jm"}
SOLVER0 = "FXv4-p1a-R5a2+LF6+B1.5+SG4"; SOLVER_SEED = "FXv4-p1a-R5a2s+LF6+B1.5+SG4"
LF_OLD = ("#     needs a seed-built member / route file and jm's R4 loader lines in final_lib.py (scripts/build_seed_packages.py steps 1-3) — TODO, not built here;\n")
LF_NEW = ("#     needs a seed-built member / route file and jm's R4 loader lines in final_lib.py (scripts/build_seed_packages.py steps 1-3; built for the seeded\n"
          "#     packages by scripts/build_f2n_plus_package.py, and this ZIP by scripts/build_twin_packages.py, both with the relabel gate off);\n")


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def sub1(t, old, new):
    assert t.count(old) == 1, ("README anchor not unique / missing", old[:90], t.count(old)); return t.replace(old, new)


def links(src, dst, skip=()):
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.is_file() and p.name not in skip: (dst / p.name).symlink_to(p)


# ------------------------------------------------------------------------------------------------ README edits
TOT_OLD = "(0.0625 each = 0.375 in total, next to the\n  ensemble's own total vote of 7.35)"
TOT_NEW = "(0.0625 each = 0.375 in total, next to the\n  ensemble's own total vote of 8.475 = 7.35 with the member-group votes of section D x 1.5)"
TOP_OLD = "> **This ZIP = the R5a2 package described below + LF6 vote members + member-group votes x 1.5 + four path-signature vote members.** The R5a2 files are unchanged (only `submission.py` differs: loader line and Solver name)."
HDR_OLD = "# Additions to the R5a2 package in this ZIP (LF6 vote members, member-group votes, path-signature vote members) — declaration"
BODY_OLD = ("Everything above this line is the description of the R5a2 package, which this ZIP contains unchanged (all of its files except `submission.py` are\n"
            "byte-identical; `lcm_lf.py` additionally carries switches that are OFF or neutral in this ZIP except the member-group vote factor).")
LIST_OLD = "its files are used unchanged: `final_lib.py`, `final_members.pt`, `final_route.pt`, `final_bufmode.pt`, `ident_tables.npz`,"
ADD_OLD = "- Added on top by team member lcm (sections A, D, E below): "
MODEL_OLD = "; + 4 path-signature vote-only members (total vote 0.5, section E)."
NOSEED_OLD = "- No seed tables / stored training windows; no external data; no pretrained weights or foundation models.\n"
D_SEED_OLD = "is not installed; no stored training windows are used (`seed` false).\n"
ADAPT_OLD = ("- Evaluation-time adaptation: causal, from the delivered windows of the current session only (alignment, AdaBN, T3A, personal heads);\n"
             "  no true label of an evaluation window is ever available or used; everything is reset per session; nothing crosses sessions.")
ROUTE_OLD = "  participant-specific networks trained offline on public data (weight 0.1)."
D_HDR = "\n## D. Member-group votes (`bundle_vote_factor` in `lcm_lf_config.json`)"


def readme_b16(t, r5m2_sha, buf_sha):
    t = sub1(t, TOP_OLD, "> **This ZIP = the R5a2 package described below + LF6 vote members + member-group votes x 1.5 + four path-signature vote members, with jm's batch-norm "
                         "buffer mode `b16` (section B) instead of `auth16`.** The R5a2 files are unchanged except `final_bufmode.pt` (jm's file of his b16 build) and `submission.py` (loader line and Solver name).")
    t = sub1(t, LIST_OLD, "its files are used unchanged: `final_lib.py`, `final_members.pt`, `final_route.pt`, `ident_tables.npz`,")
    t = sub1(t, ADD_OLD, f"- `final_bufmode.pt` is jm's own file from jm's b16 build (`PROTEUS_final_v4a_p1a_r5m2_fast.zip`, sha256 `{r5m2_sha}`; the file: "
                         f"sha256 `{buf_sha}`), which selects jm's batch-norm buffer mode `b16` (section B). The buffer modes and their code are jm's.\n" + ADD_OLD)
    t = sub1(t, ADD_OLD + "the six LF6", "- Added on top by team member lcm (sections A, B, D, E below): the choice of buffer mode `b16` (section B), the six LF6")
    t = sub1(t, HDR_OLD, "# Additions to the R5a2 package in this ZIP (LF6 vote members, member-group votes, path-signature vote members, buffer mode b16) — declaration")
    t = sub1(t, BODY_OLD, "Everything above this line is the description of the R5a2 package, which this ZIP contains unchanged (all of its files except `submission.py` and\n"
                          "`final_bufmode.pt` are byte-identical; `final_bufmode.pt` selects the buffer mode `b16`, section B; `lcm_lf.py` additionally carries switches that are OFF or neutral in this ZIP except the member-group vote factor).")
    t = sub1(t, TOT_OLD, TOT_NEW)
    B = ("\n## B. Batch-norm buffer mode `b16` (`final_bufmode.pt`)\n"
         "- `final_bufmode.pt` = `{\"bufmode\": \"b16\"}` (jm's file from his b16 build R5m2, see the statement at the top). `final_lib.load5` reads it; with `b16` the "
         "buffer selection `final_lib._BufSel` is not installed and the code path is the original one: every member network normalises over a batch of the newest "
         "window and the last 15 delivered windows of the session (step 2, \"last 16 windows\"), and the personal experts of the routing use the same buffer. This is the "
         "buffer of every build before R5a2 (R2, R4n, R5m). The paragraph \"Batch-norm buffer (this build: `auth16`)\" in the description above does not apply to this ZIP.\n"
         "- Nothing else changes: the same members and weights, votes, routing, adaptation, LF6 and path-signature members; no training. The buffer is causal, label-free "
         "and reset at every session.\n")
    t = sub1(t, D_HDR, B + D_HDR)
    t = sub1(t, MODEL_OLD, "; + 4 path-signature vote-only members (total vote 0.5, section E); batch-norm buffer mode `b16` (section B).")
    return t


SEED_TOP = ("> **This ZIP differs from the R5a2 description below in four points: LF6 vote members, seeded personal heads, member-group votes, path-signature vote members"
            " — see the end of this file (sections A–F).** Where the text below says that no\n"
            "> training window, training feature or training label is stored in the package or used at evaluation time (title, step 6, \"This build (R4n)\",\n"
            "> Files), or that `tta_ops_ra.PHeadR` is not part of the pipeline, section B at the end takes precedence for this ZIP: labelled head features of\n"
            "> public training windows ARE stored in `final_route.pt` and ARE used for sessions identified as a public participant.")


def readme_seed(t, b15_readme, seed_rec):
    t = sub1(t, TOP_OLD, SEED_TOP + "\n> The R5a2 files are unchanged except `final_lib.py` (two loader lines), `final_members.pt` (personal-head pipeline entry), `final_route.pt` (seed tables added), "
                         "all three for the seeding step (section B), and `submission.py` (loader line and Solver name).")
    t = sub1(t, LIST_OLD, "its files are used unchanged: `final_bufmode.pt`, `ident_tables.npz`,")
    t = sub1(t, ADD_OLD, "- `final_lib.py`, `final_members.pt` and `final_route.pt` are jm's R5a2 files with jm's seeding step of his earlier builds R2–R4 put back (section B): the two "
                         "loader lines of `final_lib.load5` and the personal-head pipeline entry (`PHeadR` with its settings) are taken verbatim from jm's package "
                         "`PROTEUS_final_v4a_p1a_r4_fast.zip`; the seed tables in `final_route.pt` were computed with jm's table code (final_pack5 / final_pack7 `tables`) from the "
                         "members of this package. The seeded personal head (`tta_ops_ra.PHeadR`) and the seed-table design are jm's work.\n" + ADD_OLD)
    t = sub1(t, ADD_OLD + "the six LF6", "- Added on top by team member lcm (sections A, B, D, E below): putting jm's seeding step back into the R5a2 files (section B), the six LF6")
    t = sub1(t, HDR_OLD, "# Additions to the R5a2 package in this ZIP (LF6 vote members, seeded personal heads, member-group votes, path-signature vote members) — declaration")
    t = sub1(t, BODY_OLD, "Everything above this line (below the note at the top) is the description of the R5a2 package. This ZIP contains its files byte-identical except\n"
                          "`submission.py` (loader line, name), `final_lib.py` (two loader lines), `final_members.pt` (the pipeline entry: personal head operator `PHead` ->\n"
                          "`PHeadR`), `final_route.pt` (seed tables added) and this file, see section B; `lcm_lf.py` additionally carries switches that are OFF or neutral in this ZIP except the member-group vote factor and `seed` (true).")
    t = sub1(t, TOT_OLD, TOT_NEW)
    i = b15_readme.index("## D. Seeded personal heads"); j = b15_readme.index("\n## E. Member-group votes"); B = b15_readme[i:j].rstrip("\n") + "\n"
    B = sub1(B, "## D. Seeded personal heads", "## B. Seeded personal heads")
    B = sub1(B, "(weight 1, refit staggered over 5 windows)", "(weight 1; all seeded heads are fitted at that window, then each window refits one fifth of them in turn, so every seeded "
                                                          "head is refit every 5 windows)")
    for o in ("(section D)",): assert o not in B, o
    t = sub1(t, D_HDR, "\n" + B + D_HDR)
    t = sub1(t, D_SEED_OLD, "is not installed. `seed` is true: the seeded personal heads of section B are used.\n")
    t = sub1(t, MODEL_OLD, "; + 4 path-signature vote-only members (total vote 0.5, section E); seeded personal heads (section B).")
    t = sub1(t, ADAPT_OLD, "- Evaluation-time adaptation: causal (alignment, AdaBN, T3A, personal heads), from the delivered windows of the current session, with one\n"
                           "  addition: for sessions identified as a public participant, up to 200 class-balanced PUBLIC training windows of that participant (head features with\n"
                           "  their true labels, stored in the package) are added to the kernel-ridge history of the personal heads (section B). No label of any evaluation\n"
                           "  window is used; all session state is reset per session; no evaluation data crosses sessions.")
    t = sub1(t, ROUTE_OLD, "  participant-specific networks trained offline on public data (weight 0.1) and seeds the personal heads (section B).")
    t = sub1(t, NOSEED_OLD, f"- Stored training-derived data: the seed tables of section B (head features and true labels of {seed_rec['rows']:,} public training windows, "
                            f"{seed_rec['heads']} heads); no external data; no pretrained weights or foundation models.\n")
    return t


def manifest(t, pk):
    i = t.index("\n## F. File manifest"); t = t[:i].rstrip("\n") + "\n"
    rows = [(p.name, p.stat().st_size, digest(p)) for p in sorted(pk.iterdir()) if p.is_file() and p.name != "README.md"]
    return t + "\n## F. File manifest (sha256 of every other file of this ZIP)\n\n| file | bytes | sha256 |\n|---|---|---|\n" + "".join(f"| `{n}` | {s:,} | `{h}` |\n" for n, s, h in rows)


def main():
    import torch
    ap = argparse.ArgumentParser(); ap.add_argument("--which", required=True, choices=sorted(NAMES)); a = ap.parse_args()
    name = NAMES[a.which]; out = PK / name; pk = out / name; zf = out / f"PROTEUS_{name}.zip"; assert not out.exists(), f"{out} exists: choose a new folder"
    assert digest(BASE_ZIP) == BASE_SHA, "not the K0 + G fast (jm) ZIP"
    with zipfile.ZipFile(BASE_ZIP) as z:
        names = sorted(z.namelist())
        for n in names: assert z.read(n) == (BASE / n).read_bytes(), f"base folder differs from its ZIP: {n}"
    ld = lambda p: torch.load(p, map_location="cpu", weights_only=False); rec_x = {}
    pk.mkdir(parents=True); (out / "src").mkdir()
    with zipfile.ZipFile(BASE_ZIP) as z:
        for n in names: (pk / n).write_bytes(z.read(n))
    t = (BASE / "README.md").read_text(); cfg = json.loads((BASE / "lcm_lf_config.json").read_text())
    if a.which == "b16":
        r5m2_sha = digest(JM_R5M2)
        with zipfile.ZipFile(JM_R5M2) as z: b = z.read("final_bufmode.pt")
        assert str(torch.load(io.BytesIO(b), map_location="cpu", weights_only=False)["bufmode"]) == "b16"; assert str(ld(BASE / "final_bufmode.pt")["bufmode"]) == "auth16"
        (pk / "final_bufmode.pt").write_bytes(b); (out / "src/jm_r5m2_final_bufmode.pt").write_bytes(b); buf_sha = digest(pk / "final_bufmode.pt")
        t = readme_b16(t, r5m2_sha, buf_sha); solver = SOLVER0
        rec_x = dict(twin="b16", bufmode=dict(value="b16", file_sha256=buf_sha, source=f"{JM_R5M2}:final_bufmode.pt", source_zip_sha256=r5m2_sha, replaced_sha256=digest(BASE / "final_bufmode.pt")))
    else:
        assert digest(B15_ZIP) == B15_SHA, "not the checked b15 ZIP"
        with zipfile.ZipFile(B15_ZIP) as z:
            for n, h in B15_FILES.items(): assert z.read(n) == (B15 / n).read_bytes() and digest(B15 / n) == h, n
        for n in B15_FILES: (pk / n).write_bytes((B15 / n).read_bytes())
        rt = ld(pk / "final_route.pt"); ck = ld(pk / "final_members.pt"); assert "PHeadR" in repr(ck["pipeline"])
        subj = [str(s) for s in rt["seed_subj"]] if "seed_subj" in rt else []
        seed_rec = dict(rows=int(len(rt["seed_rows"])), heads=int(len(rt["seed_F"])))
        assert seed_rec == dict(rows=1908, heads=32), seed_rec                      # = the checked b15 manifest
        cfg = dict(cfg, seed=True); (pk / "lcm_lf_config.json").write_text(json.dumps(cfg, indent=1))
        lf = (pk / "lcm_lf.py").read_text(); (pk / "lcm_lf.py").write_text(sub1(lf, LF_OLD, LF_NEW))
        s = (pk / "submission.py").read_text(); (pk / "submission.py").write_text(sub1(s, f'name = "{SOLVER0}"', f'name = "{SOLVER_SEED}"')); solver = SOLVER_SEED
        t = readme_seed(t, (B15 / "README.md").read_text(), seed_rec)
        rec_x = dict(twin="seed", seed=dict(on=True, from_package=str(B15), from_zip_sha256=B15_SHA, files=B15_FILES, rows=seed_rec["rows"], heads=seed_rec["heads"],
                                            per_participant={p: subj.count(p) for p in sorted(set(subj))} if subj else None),
                     lcm_lf_py="base file, comment lines 250-252 corrected (no code change)")
    old = json.loads((BASE / "RECEIPT_lcm_lf6.json").read_text())
    rec = dict(old, built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder="scripts/build_twin_packages.py", solver=solver, twin_of=dict(package=str(BASE), zip_sha256=BASE_SHA), **rec_x)
    (pk / "RECEIPT_lcm_lf6.json").write_text(json.dumps(rec, indent=1, default=str))
    (pk / "README.md").write_text(manifest(t, pk))
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pk.iterdir()):
            if p.is_file(): z.write(p, p.name)
    with zipfile.ZipFile(zf) as z:
        assert z.testzip() is None and all("/" not in n for n in z.namelist())
        for n in z.namelist(): assert z.read(n) == (pk / n).read_bytes(), n
    # ---- check folders (symlinks; not shipped)
    C = out / "check"; C.mkdir(); sgcfg = json.loads((pk / "lcm_sg_config.json").read_text())
    d = C / "sg_v0"; links(pk, d, {"lcm_sg_config.json"}); (d / "lcm_sg_config.json").write_text(json.dumps(dict(sgcfg, vote=0.0), indent=1))
    base_round = PK / BASE_NAME / "check/round_k0_p1"; rd = C / "round_k0_p1"; rd.mkdir()
    for p in sorted(base_round.iterdir()):                                       # base round folder: package files -> this twin's; round files kept
        tgt = Path(os.readlink(p)) if p.is_symlink() else None
        if p.name in ("lcm_lf_config.json", "lcm_sg_config.json"): continue
        if tgt is not None and tgt.parent == BASE: (rd / p.name).symlink_to(pk / p.name)
        elif tgt is not None: (rd / p.name).symlink_to(tgt)
        else: raise SystemExit(f"unexpected non-link in base round folder: {p}")
    rcfg = json.loads((base_round / "lcm_lf_config.json").read_text()); (rd / "lcm_sg_config.json").write_text((base_round / "lcm_sg_config.json").read_text())
    if a.which == "b16":
        (rd / "final_bufmode.pt").unlink(); (rd / "final_bufmode.pt").symlink_to(pk / "final_bufmode.pt")
        (rd / "lcm_lf_config.json").write_text(json.dumps(rcfg, indent=1))
        assert digest(K0J.parent / "PROTEUS_r5a2_lf6_k0_jm.zip") == K0J_ZIP_SHA, "K0 jm ZIP"
        k = C / "k0_b16"; links(K0J, k, {"final_bufmode.pt"}); (k / "final_bufmode.pt").symlink_to(pk / "final_bufmode.pt")
    else:
        for n, q in (("final_members.pt", SEED_ROUND / "final_members.pt"), ("final_route.pt", SEED_ROUND / "final_route.pt"), ("ident_tables.npz", SEED_ROUND / "ident_tables.npz"),
                     ("final_bufmode.pt", SEED_ROUND / "final_bufmode.pt")):
            (rd / n).unlink(); (rd / n).symlink_to(Path(os.readlink(q)))
        assert digest(rd / "ident_tables.npz") == digest(base_round / "ident_tables.npz") and digest(rd / "final_bufmode.pt") == digest(base_round / "final_bufmode.pt")
        (rd / "lcm_lf_config.json").write_text(json.dumps(dict(rcfg, seed=True), indent=1))
        so = C / "seed_off"; links(pk, so, {"final_route.pt"}); (so / "final_route.pt").symlink_to(B15_SEED_OFF_ROUTE)
        rso = ld(B15_SEED_OFF_ROUTE); rt = ld(pk / "final_route.pt"); assert rso["seed_F"] == {} and set(rso) == set(rt)
    # ---- manifest -> results/tables/twin_package.md (section of this package replaced, others kept)
    allrows = [(p.name, p.stat().st_size, digest(p)) for p in sorted(pk.iterdir()) if p.is_file()]
    bh = {p.name: digest(p) for p in BASE.iterdir() if p.is_file()}
    key = f"## {name} — manifest (scripts/build_twin_packages.py --which {a.which})"
    M = [key, "", f"- Folder `{pk}`; Solver `{solver}`; twin of `{BASE_ZIP}` (sha256 `{BASE_SHA}`)",
         f"- ZIP `{zf}` — {zf.stat().st_size:,} bytes, sha256 `{digest(zf)}` ({len(allrows)} files, all in the ZIP root)",
         f"- Check folders `{C}`: " + ", ".join(sorted(p.name for p in C.iterdir())), "", "| file | bytes | sha256 | vs base |", "|---|---|---|---|"]
    M += [f"| `{n}` | {s:,} | `{h}` | {'= base' if bh.get(n) == h else 'changed' if n in bh else 'new'} |" for n, s, h in allrows]
    tab = ROOT / "results/tables/twin_package.md"; old_t = tab.read_text() if tab.exists() else "# Twin packages of K0 + G fast (user 11/18 ~22:12)\n"
    if key in old_t:
        i = old_t.index(key); j = old_t.find("\n## ", i + 1); old_t = old_t[:i].rstrip("\n") + ("\n\n" + old_t[j + 1:] if j > 0 else "")
    tab.write_text(old_t.rstrip("\n") + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M[:5]))
    print(json.dumps({n: ("= base" if bh.get(n) == h else "changed") for n, s, h in allrows if bh.get(n) != h}))


if __name__ == "__main__":
    main()
