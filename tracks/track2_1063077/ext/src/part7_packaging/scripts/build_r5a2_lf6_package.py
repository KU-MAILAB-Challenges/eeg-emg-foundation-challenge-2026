"""Sealed-candidate package "R5a2 + LF6" (user 추가 14-1, 2026-11-16): jm's R5a2 fast package, unchanged, + our six LF members as vote-only members.

  source   track2_jm/deliverables/PROTEUS_final_v4a_p1a_r5a2_fast.zip  (read / copied only; nothing is written under track2_jm)
  LF6      the six FBCNetLF members trained on ALL public data that the sealed V4L package carries
           (<main>/submissions/sealed_v4l/lcm_lf_{0..5}.pt + lcm_lf_config.json: lf_idx, lf_kw, k_bn 16), streamed by MemberLag as there
  attach   lcm_lf.py = the LF library of the B1 board recipes (recipes_board/lcm_b1_r5a_lf6/recipe.py: LF_LIB — the sealed member code + LFVote,
           a front of jm's adapter that appends the LF posteriors as vote-only members, kind "lf", total vote 0.375); submission.py: jm's file with
           the loader wrapped: lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta). Nothing else of jm's package is changed
           (members, votes, pipeline, buffer mode auth16, routing tables, experts, speed patch, TF32 fallback).
Output (LOCAL disk, default work/legacy/track2_local/packages/r5a2_lf6/):
  src/<jm zip>                      copy of jm's ZIP                    jm_r5a2/            jm's package unpacked (reference for the checks)
  r5a2_lf6/                         the package                         PROTEUS_r5a2_lf6.zip  its ZIP (files in the ZIP root)
  check/r5a2_lf6_w0/                LF attached with vote 0 (check a)   check/r5a2_lf6_tfoff/, check/jm_r5a2_tfoff/   TF32 fallback switched off (timing only)
  (check folders hold symlinks to the unchanged files). Manifest: results/tables/r5a2_lf6_package.md (section "Manifest", rewritten by this script).
    python scripts/build_r5a2_lf6_package.py [--out DIR]"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, importlib.util, json, shutil, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; MAIN = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_lcm')); JMZIP = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_jm/deliverables/PROTEUS_final_v4a_p1a_r5a2_fast.zip'))
V4L = MAIN / "submissions/sealed_v4l"; W_LF = 0.375; MD5_DOC = "aa703bda4b810d80a9a66cc75df1fd2d"          # jm docs/R5_PACKAGE_1115.md section 7
TF_OFF = "\n\n# ---- timing-only variant (scripts/build_r5a2_lf6_package.py): the TF32 fallback of fast() is switched off, so that on a GPU whose cuDNN runs\n# convolutions in TF32 the self-test fails and the original (unbatched) forward keeps running. Not part of the package.\nfast = _fast_tf0\n"


def digest(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def link_copy(src, dst, replace):
    """dst = folder of symlinks to the files of src, except the names in `replace` (written by the caller)."""
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.is_file() and p.name not in replace: (dst / p.name).symlink_to(p)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages/r5a2_lf6')); a = ap.parse_args(); out = Path(a.out)
    assert not str(out.resolve()).startswith(str(JMZIP.parents[1])) and not out.exists(), f"{out} exists or is inside track2_jm: choose a new folder"
    (out / "src").mkdir(parents=True); src = out / "src" / JMZIP.name; shutil.copy(JMZIP, src); assert digest(src, "md5") == MD5_DOC, "jm's ZIP is not the documented R5a2 build"
    jm = out / "jm_r5a2"; pk = out / "r5a2_lf6"
    with zipfile.ZipFile(src) as z:
        names = z.namelist(); assert all("/" not in n for n in names); z.extractall(jm); z.extractall(pk)
    # ---- our additions
    spec = importlib.util.spec_from_file_location("b1r5a", ROOT / "recipes_board/lcm_b1_r5a_lf6/recipe.py"); rec = importlib.util.module_from_spec(spec); spec.loader.exec_module(rec)
    (pk / "lcm_lf.py").write_text(rec.LF_LIB); cfg0 = json.loads((V4L / "lcm_lf_config.json").read_text()); assert cfg0["n_members"] == 6 and cfg0["k_bn"] == 16 and dict(cfg0["lf_kw"]) == dict(rec.LF_KW)
    for i in range(6): shutil.copy(V4L / f"lcm_lf_{i}.pt", pk / f"lcm_lf_{i}.pt")
    cfg = dict(n_members=6, lf_idx=cfg0["lf_idx"], lf_kw=cfg0["lf_kw"], k_bn=16, w_lf=W_LF, source="submissions/sealed_v4l lcm_lf_0..5.pt (= submissions/sealed_v2_A weights_0..5)", lf_receipt=cfg0.get("lf_receipt"))
    (pk / "lcm_lf_config.json").write_text(json.dumps(cfg, indent=1))
    t = (pk / "submission.py").read_text(); a1 = "        import final_lib\n"; a2 = "        return final_lib.fast(final_lib.load5(d, meta), meta)\n"; a3 = 'name = "FXv4-p1a-R5a2"'
    assert t.count(a1) == 1 and t.count(a2) == 1 and t.count(a3) == 1
    t = t.replace(a1, "        import final_lib, lcm_lf\n").replace(a2, "        return lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta)   # + lcm LF6 as vote-only members (lcm_lf.py)\n").replace(a3, 'name = "FXv4-p1a-R5a2+LF6"')
    (pk / "submission.py").write_text(t)
    lfsha = {f"lcm_lf_{i}.pt": digest(pk / f"lcm_lf_{i}.pt") for i in range(6)}
    (pk / "RECEIPT_lcm_lf6.json").write_text(json.dumps(dict(built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder="scripts/build_r5a2_lf6_package.py", jm_source_zip=JMZIP.name, jm_source_zip_sha256=digest(src), jm_source_zip_md5=MD5_DOC,
        unchanged_jm_files=sorted(n for n in names if n != "submission.py"), changed_jm_files={"submission.py": "loader wrapped by lcm_lf.wrap; Solver name + '+LF6'"},
        added_files=["lcm_lf.py", "lcm_lf_config.json", "RECEIPT_lcm_lf6.json"] + sorted(lfsha), lf_weights_sha256=lfsha, lf_vote_total=W_LF, lf_members="FBCNetLF x 3 + FBCNetLF+crop x 3, trained on all public PROTEUS sessions (sealed V4L / v2_A members)",
        lf_library="LF_LIB of recipes_board/lcm_b1_r5a_lf6/recipe.py (sealed member code + LFVote)"), indent=1))
    for n in names:
        if n != "submission.py": assert (pk / n).read_bytes() == (jm / n).read_bytes(), n
    # ---- ZIP (files in the root, as jm's)
    zf = out / "PROTEUS_r5a2_lf6.zip"
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pk.iterdir()):
            if p.is_file(): z.write(p, p.name)
    # ---- check variants (not shipped)
    w0 = out / "check" / "r5a2_lf6_w0"; link_copy(pk, w0, {"lcm_lf_config.json"}); (w0 / "lcm_lf_config.json").write_text(json.dumps(dict(cfg, w_lf=0.0), indent=1))
    for s_, d_ in ((pk, out / "check" / "r5a2_lf6_tfoff"), (jm, out / "check" / "jm_r5a2_tfoff")):
        link_copy(s_, d_, {"final_lib.py"}); lib = (s_ / "final_lib.py").read_text(); assert "_fast_tf0 = fast" in lib; (d_ / "final_lib.py").write_text(lib + TF_OFF)
    # ---- manifest
    rows = [(p.name, p.stat().st_size, digest(p), "jm (unchanged)" if p.name in names and p.name != "submission.py" else "jm, loader line changed" if p.name == "submission.py" else "lcm") for p in sorted(pk.iterdir()) if p.is_file()]
    M = ["## Manifest (written by scripts/build_r5a2_lf6_package.py)", "",
         f"- Package folder: `{pk}`", f"- ZIP: `{zf}` — {zf.stat().st_size:,} bytes, sha256 `{digest(zf)}`",
         f"- jm's source ZIP: `{JMZIP.name}` — {src.stat().st_size:,} bytes, sha256 `{digest(src)}`, md5 `{MD5_DOC}` (= docs/R5_PACKAGE_1115.md §7); local copy `{src}`",
         f"- Unpacked reference of jm's package: `{jm}`; check variants (symlink folders, not shipped): `{out / 'check'}`", "",
         "| file | bytes | sha256 | origin |", "|---|---|---|---|"] + [f"| `{n}` | {s:,} | `{h}` | {o} |" for n, s, h, o in rows]
    tab = ROOT / "results/tables/r5a2_lf6_package.md"; old = tab.read_text() if tab.exists() else "# R5a2 + LF6 sealed-candidate package\n\n"
    key = "## Manifest (written by scripts/build_r5a2_lf6_package.py)"; head = old[:old.index(key)] if key in old else old
    tab.write_text(head.rstrip("\n") + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M[:6])); print(f"{len(rows)} files; total {sum(r[1] for r in rows):,} bytes")


if __name__ == "__main__":
    main()
