"""(copy of scripts/fix_hy_readme.py for the SEED builds wgkh1s / wgkh0s, 11/20 00:2x)
README-only text fix of the seed-free 원기옥 builds (11/19 23:3x), second pass after scripts/fix_lf_readme.py.
The README text is brought to the twin's Yb + rh2 README form (r5a2_lf6_k0g475_fast_ybrh2_jm), where this build's d1 builder missed it:
  - all three builds: the summary line at the top names the 원기옥 additions (section W);
  - H1 / H0 (sources built by scripts/build_d1_packages.py --base-pkg):
    - the summary line names the RawHead v2 member (section I);
    - the declaration heading lists the RawHead v2 member (H1);
    - the WinPrior2 text lists the RawHead v2 vote among the operators before it (H1);
    - the "Shipped lcm_rh2.py" line of section I (the same file, sha-checked).
Only README.md changes. The script proves every other file is byte-identical to the previous ZIP and prints the old / new sha256.
  python -B scripts/fix_hy_readme.py"""
import hashlib, json, shutil, zipfile
from pathlib import Path

PK = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages')); RH2_SHA = "c41625bf945cb621cbc338ac4a1ab267b538a6997ad4862508eaf9d4668ef8e2"
SHIP = f"- Shipped `lcm_rh2.py` = src/track2_lcm/pkg_lcm_rh2.py + src/track2_lcm/pkg_lcm_rh2_wrap.py of the team repository at commit eea15447 (frozen copy), sha256 `{RH2_SHA}`.\n"
NAMES = {"r5a2_lf6_k0g475_fast_wgkh1s_jm": "h1", "r5a2_lf6_k0g475_fast_wgkh0s_jm": "h0"}   # seed builds (user 11/20 00:25): the same passes as H1 / H0


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def one(t, old, new):
    assert t.count(old) == 1, (old[:90], t.count(old)); return t.replace(old, new)


def fix(t, kind):
    l3 = t.split("\n")[2]; assert l3.startswith("> **This ZIP =") and l3.count(".**") == 1, l3[:80]
    add = (" + one RawHead v2 vote member (section I)" if kind in ("h1", "h0") else "") + " + 원기옥 additions (section W)"
    t = one(t, l3, l3.replace(".**", add + ".**", 1))
    if kind == "h1":
        t = one(t, "path-signature vote members, WinPrior2) + 원기옥 additions", "path-signature vote members, WinPrior2, RawHead v2 vote member) + 원기옥 additions")
        t = one(t, "(after the adapted ensemble, the routing, LF6 and the path-signature votes):", "(after the adapted ensemble, the routing, LF6, the path-signature votes and the RawHead v2 vote):")
    if kind in ("h1", "h0"):
        assert "Shipped `lcm_rh2.py`" not in t; i = t.index("\n## W. "); t = t[:i].rstrip("\n") + "\n" + SHIP + t[i:]
    return t


def main():
    out = {}
    for n, kind in NAMES.items():
        pk = PK / n / n; zf = PK / n / f"PROTEUS_{n}.zip"; old_sha = digest(zf); assert digest(pk / "lcm_rh2.py") == RH2_SHA, n
        t0 = (pk / "README.md").read_text(); t1 = fix(t0, kind)
        with zipfile.ZipFile(zf) as z: old = {m: z.read(m) for m in z.namelist()}
        bak = PK / n / "README.md.before_hy_fix"; assert not bak.exists(), bak; bak.write_text(t0); (pk / "README.md").write_text(t1)
        tmp = PK / n / f".PROTEUS_{n}.zip.tmp"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(pk.iterdir()):
                if p.is_file(): z.write(p, p.name)
        with zipfile.ZipFile(tmp) as z:
            assert z.testzip() is None and sorted(z.namelist()) == sorted(old); diff = [m for m in z.namelist() if z.read(m) != old[m]]
        assert diff == ["README.md"], diff
        shutil.move(str(tmp), str(zf)); out[n] = dict(old_sha256=old_sha, new_sha256=digest(zf), files_changed=diff, readme_backup=str(bak))
        (PK / n / "readme_hy_fix.json").write_text(json.dumps(out[n], indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
