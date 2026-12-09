"""S0 (2026-11-14, docs/WIN_PLAN_1114.md): faster inference for a built submission package, SAME predictions.

A post-processing step for a package folder made by final_pack4.py / final_pack5.py / final_pack6.py (any packer that keeps
final_lib.FinalStream as the front end, tta_core.Adapter as the back end and `return final_lib.load*(d, meta)` in submission.py):

    python final_fast.py apply <package folder>            appends final_fast_block.py to <folder>/final_lib.py (idempotent: an older
                                                           block is replaced) and makes submission.py return
                                                           final_lib.fast(final_lib.load*(d, meta), meta)
    python final_fast.py copy <src folder> <dst folder>    copy of the folder (the original is not touched) + apply
    python final_fast.py revert <package folder>           removes the block and the fast(...) call again
    python final_fast.py zip <package folder> <new.zip>    ZIP with the packers' file set (refuses to overwrite an existing ZIP)

Run it AFTER the packer's own stages (pack -> tables) and BEFORE zipping. Nothing in the validated sources (fx.py, tta_core.py,
tta_ops*.py, final_pack*.py) is changed; the block (backbone/final_fast_block.py, plain python) only replaces HOW the same quantities
are computed, and it does not depend on the number or order of the members. What it does (measured shares: results/xform/s0/profile.md):

 1. JMNet members (the largest cost). A member forward is ~245 small GPU operations and its time is launch overhead, not arithmetic.
    Members with the same architecture and the same input run as ONE grouped network (_JMGroup): Morlet kernels built once per
    session, one conv1d for all filter banks (kept for the last 16 windows, so only the newest window is filtered), grouped
    convolutions + BatchNorm over the concatenated channels; the small per-member layers are called through the member's own modules.
    A self-test at load (random buffers, the real buffer length) compares every group with its separate networks and prefers the
    variant that is BIT-identical (grouped convolutions only if they do not change a bit); a group that differs by more than 1e-4
    keeps the original forward.
 2. Parameter-free front ends shared by members that get the same input (FBCNet's FIR filter bank, the STFT / wavelet image), the
    Chebyshev polynomials of DGCNN built once per session: identical computations done once.
 3. Classical members: the analytic band signals are computed once per input window (was once per member) with cached masks;
    two np.einsum loops are BLAS products (relative difference 1e-15, below the float32 the members report).
 4. Adapter operators: the session histories of CProto live in one array (was a list re-stacked every window); the kernel row of a
    window is computed once for predict + add in the personal heads. Same arithmetic, same refit schedule.
 5. Per session: the harness's deepcopy of the model skips the per-session member copies that reset_state() rebuilds anyway.
    The head features of all members come to the CPU in one transfer.

Acceptance (results/xform/s0): round package k0 p1 through the official path, original vs fast: all 1,330 decisions equal and the
ensemble posteriors BIT-identical; Codabench replay timing in timing.csv. Checker: final_fastcheck.py (run / cmp / table).
"""
import re, shutil, sys
from pathlib import Path

BLOCK = Path(__file__).resolve().parent / "final_fast_block.py"       # the code that is appended (plain python, kept beside this file)
MARK = BLOCK.read_text().splitlines()[0]
FAST_CODE = BLOCK.read_text()


RMARK = "## Inference speed (added by backbone/final_fast.py; predictions unchanged)"
README_NOTE = RMARK + """
The last block of `final_lib.py` ("S0 fast inference") changes only HOW the quantities described above are computed:
- JMNet members with the same architecture and the same input run as one grouped network (Morlet kernels built once per session,
  one filter-bank convolution for all members and bands with its output kept for the buffered windows, grouped convolutions and
  BatchNorm over the concatenated channels);
- parameter-free front ends (FBCNet's FIR filter bank, the STFT / wavelet images, the analytic band signals of the classical
  members) are computed once per input instead of once per member;
- the session histories of the adaptation operators are kept in arrays instead of being re-stacked for every window, and the
  per-session copy of the model skips the member copies that `reset_state()` rebuilds anyway.
No hyper-parameter, member, refit schedule or decision rule is changed. At load time `final_lib.fast()` compares every grouped path
with the original forward on random buffers and keeps the original code wherever the two differ. Check on the round package (k0 p1,
official streaming path, results/xform/s0): identical decisions on all 1,330 windows, bit-identical ensemble posteriors, about 40 %
less time per window; loading takes 6-9 s longer (the self-test).
"""


def revert_text(s):
    return s[:s.index(MARK)].rstrip("\n") + "\n" if MARK in s else s


def apply(package_dir):
    """append the block to <package_dir>/final_lib.py, route submission.py's loader through final_lib.fast() and add a note to
    README.md. Idempotent."""
    d = Path(package_dir); lib = d / "final_lib.py"; sub = d / "submission.py"; rd = d / "README.md"
    lib.write_text(revert_text(lib.read_text()).rstrip("\n") + "\n\n\n" + FAST_CODE)
    t = sub.read_text()
    if "final_lib.fast(" not in t:
        t, n = re.subn(r"return (final_lib\.load\w*\(d, meta\))", r"return final_lib.fast(\1, meta)", t)
        assert n == 1, "submission.py: could not find `return final_lib.load*(d, meta)`"
        sub.write_text(t)
    if rd.is_file():
        r = rd.read_text(); r = r[:r.index(RMARK)].rstrip("\n") + "\n" if RMARK in r else r
        rd.write_text(r.rstrip("\n") + "\n\n" + README_NOTE)
    return d


def revert(package_dir):
    d = Path(package_dir); lib = d / "final_lib.py"; sub = d / "submission.py"; rd = d / "README.md"
    lib.write_text(revert_text(lib.read_text())); sub.write_text(re.sub(r"final_lib\.fast\((final_lib\.load\w*\(d, meta\)), meta\)", r"\1", sub.read_text()))
    if rd.is_file() and RMARK in rd.read_text(): r = rd.read_text(); rd.write_text(r[:r.index(RMARK)].rstrip("\n") + "\n")


def zip_package(package_dir, zf):
    """ZIP of a package folder with the file set the packers use (.py / .pt / .md / .npz at the top level)."""
    import zipfile
    d = Path(package_dir); z = Path(zf); assert not z.exists(), f"{z} exists: choose a new name (existing ZIPs are never replaced)"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix in (".py", ".pt", ".md", ".npz"): f.write(p, p.name)
    print(f"zip {z} ({z.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "apply": print("patched", apply(sys.argv[2]))
    elif cmd == "revert": revert(sys.argv[2]); print("reverted", sys.argv[2])
    elif cmd == "copy":
        src, dst = Path(sys.argv[2]), Path(sys.argv[3]); assert src.is_dir() and not dst.exists(), "dst must not exist"
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__")); print("patched copy", apply(dst))
    elif cmd == "zip": zip_package(sys.argv[2], sys.argv[3])
    else: raise SystemExit(__doc__)
