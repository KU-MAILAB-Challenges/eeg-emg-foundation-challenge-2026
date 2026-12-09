"""RawHead v2 (prereg S_1118 §11): the zero-phase Butterworth filters of rb_ops.raw_features as fixed linear maps for a 480-sample window
(sosfiltfilt is linear in x for a fixed length: y = x @ M, row t of M = the filtered unit impulse e_t) -> lcm_rh2_maps.npz {Mc (4-40 Hz),
Mb0..Mb3 (4-8, 8-13, 13-30, 30-45 Hz), Ms (< 4 Hz low-pass followed by the 8 bin means, 480 x 8)}. Checks the features against
rb_ops.raw_features on real windows.   python scripts/d1v2_maps.py [--out work/legacy/track2_local/d1v2/lcm_rh2_maps.npz]"""
import sys
sys.dont_write_bytecode = True
import argparse, hashlib
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from track2_lcm.rb_ops import raw_features                                  # noqa: E402
from track2_lcm import pkg_lcm_rh2 as RH                                    # noqa: E402
XW = Path(__import__("os").environ["JM"]) / "results/analysis/windows_X.npy" if "JM" in __import__("os").environ else Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/data/jm_results/analysis/windows_X.npy'))


def op(lo, hi, T=480):
    sos = butter(4, hi, btype="low", fs=120, output="sos") if lo is None else butter(4, [lo, hi], btype="band", fs=120, output="sos")
    return sosfiltfilt(sos, np.eye(T), axis=-1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/d1v2/lcm_rh2_maps.npz')); a = ap.parse_args()
    T = 480; Bin = np.zeros((T, 8)); Bin[np.arange(T), np.arange(T) // 60] = 1 / 60
    M = dict(Mc=op(4, 40), Ms=op(None, 4) @ Bin, **{f"Mb{b}": op(lo, hi) for b, (lo, hi) in enumerate(((4, 8), (8, 13), (13, 30), (30, 45)))})
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); np.savez(out, **M)
    X = np.load(XW, mmap_mode="r"); rows = np.linspace(0, len(X) - 1, 40).astype(int); Mm = RH.load_maps(out); dc = df = 0.0
    for r in rows:
        x = np.asarray(X[r], np.float64); C0, F0 = raw_features(x[None]); C1, F1 = RH.features(x, Mm)
        dc = max(dc, float(np.abs(C0[0] - C1).max() / np.abs(C0[0]).max())); df = max(df, float(np.abs(F0[0] - F1).max()))
    print(f"saved {out} sha256 {hashlib.sha256(out.read_bytes()).hexdigest()} | 40 windows: max rel |dC| {dc:.1e}, max |dF| {df:.1e}", flush=True)
    assert dc < 1e-9 and df < 1e-8


if __name__ == "__main__":
    main()
