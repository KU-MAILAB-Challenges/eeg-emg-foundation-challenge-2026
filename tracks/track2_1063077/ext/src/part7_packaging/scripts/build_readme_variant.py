"""README-completed copies of existing sealed-candidate packages (user 11/17: the shipped README must declare LF6, the crop windows, the relabel gate,
the data and the training commands; docs/AUDIT_S1.md risk "README does not mention LF6").

  --base s1   R5a2 + LF6                 -> work/legacy/track2_local/packages/r5a2_lf6_r2/{r5a2_lf6_r2/, PROTEUS_r5a2_lf6_r2.zip}
  --base rlg  R5a2 + LF6 + relabel gate  -> work/legacy/track2_local/packages/r5a2_lf6_rlg_r2/{r5a2_lf6_rlg_r2/, PROTEUS_r5a2_lf6_rlg_r2.zip}

Only README.md changes: jm's README (unchanged text) with a note at the top + the addendum docs/README_ADDENDUM_LF6_RLG.md (sections A LF6, B relabel gate
(rlg only), C declaration). Every other file is byte-identical to the base package (asserted), so the dynamic checks of the base package hold for the code
and the weights; the pre-flight is run again on the new folder. Manifest: results/tables/readme_variants.md.
    python scripts/build_readme_variant.py --base rlg"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib, json, shutil, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; PK = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages')); ADD = ROOT / "docs/README_ADDENDUM_LF6_RLG.md"
BASE = {"s1": (PK / "r5a2_lf6/r5a2_lf6", PK / "r5a2_lf6/PROTEUS_r5a2_lf6.zip", "r5a2_lf6_r2", "LF6 vote members"),
        "rlg": (PK / "r5a2_lf6_rlg/r5a2_lf6_rlg", PK / "r5a2_lf6_rlg/PROTEUS_r5a2_lf6_rlg.zip", "r5a2_lf6_rlg_r2", "LF6 vote members and a relabel gate")}
NOTE = ("> **This ZIP = the R5a2 package described below + {what}.** The R5a2 files are unchanged (only `submission.py` differs: loader line and Solver name).\n"
        "> The additions and the complete data / method declaration are at the end of this file (\"Additions to the R5a2 package in this ZIP\").\n\n")


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True, choices=list(BASE)); a = ap.parse_args()
    src, szip, name, what = BASE[a.base]; out = PK / name; assert not out.exists(), f"{out} exists: choose a new folder"; pk = out / name; pk.mkdir(parents=True)
    with zipfile.ZipFile(szip) as z:
        assert sorted(z.namelist()) == sorted(p.name for p in src.iterdir() if p.is_file())
        for n in z.namelist(): assert z.read(n) == (src / n).read_bytes(), n
    for p in sorted(src.iterdir()):
        if p.is_file(): shutil.copy(p, pk / p.name)
    add = ADD.read_text()
    if a.base == "s1":                                                           # no relabel gate in S1: drop section B and its mentions
        i, j = add.index("## B. Relabel gate"), add.index("## C. Data and method declaration"); add = add[:i] + add[j:]
        add = add.replace("(LF6 vote members, relabel gate) — declaration", "(LF6 vote members) — declaration").replace("personal heads, relabel gate);", "personal heads);")
        assert "relabel" not in add.lower(), [ln for ln in add.splitlines() if "relabel" in ln.lower()]
    old = (pk / "README.md").read_text(); head, _, rest = old.partition("\n"); (pk / "README.md").write_text(head + "\n\n" + NOTE.format(what=what) + rest.lstrip("\n") + "\n" + add)
    rec = json.loads((pk / "RECEIPT_lcm_lf6.json").read_text())
    rec.update(readme_variant=dict(built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder=f"scripts/build_readme_variant.py --base {a.base}", base_zip_sha256=digest(szip),
                                   changed="README.md only (note at the top + addendum: LF6, relabel gate, data / method declaration); RECEIPT updated"))
    (pk / "RECEIPT_lcm_lf6.json").write_text(json.dumps(rec, indent=1))
    same = [p.name for p in sorted(pk.iterdir()) if p.name not in ("README.md", "RECEIPT_lcm_lf6.json")]
    for n in same: assert (pk / n).read_bytes() == (src / n).read_bytes(), n
    zf = out / f"PROTEUS_{name}.zip"
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pk.iterdir()):
            if p.is_file(): z.write(p, p.name)
    key = f"## {name} — README-completed copy of `{szip.name}` (written by scripts/build_readme_variant.py --base {a.base})"
    M = [key, "", f"- Package folder: `{pk}`", f"- ZIP: `{zf}` — {zf.stat().st_size:,} bytes, sha256 `{digest(zf)}`", f"- Base ZIP sha256 `{digest(szip)}`",
         f"- Byte-identical to the base: {len(same)} of {len(same) + 2} files (all code and weights); changed: `README.md` ({(pk / 'README.md').stat().st_size:,} bytes, sha256 `{digest(pk / 'README.md')}`), `RECEIPT_lcm_lf6.json`"]
    tab = ROOT / "results/tables/readme_variants.md"; t = tab.read_text() if tab.exists() else "# README-completed package copies (nothing uploaded)\n"
    if key in t: t = t[:t.index(key)]
    tab.write_text(t.rstrip("\n") + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M))


if __name__ == "__main__":
    main()
