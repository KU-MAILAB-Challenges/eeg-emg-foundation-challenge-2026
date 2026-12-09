"""Assemble the submission folder and ZIP from the outputs of the base pipeline and of the extension parts, in one step.

It performs the net effect of the builder chain of configs/packaging/PACKAGING_CHAIN.md without the fixed package root:
  1. copies the files of the base package (step 6 of ../../../configs/commands.sh) that are shipped unchanged;
  2. final_members.pt: the base members with the pipeline of the R4 package (personal heads read the support tables);
  3. final_lib.py: the two loader lines of the R4 package (the loader reads the support tables);
  4. final_route.pt: the base route file plus the five support-table keys computed in part 6;
  5. adds the outputs of parts 1 to 5, the personal classifiers (step 7 of the base pipeline) and the static files of the package.

  python assemble_final.py --base <.../submission/final_v4a_p1a_r5a2_fast> --r4 <.../submission/final_v4a_p1a_r4> \
      --seedtab <W/seedtab/final_route.pt> --ext <W> --pm <.../results/xform/next/g4/pm_final.pt> --out <folder> [--zip <file.zip>]
"""
import argparse, copy, hashlib, shutil, zipfile
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent; EXT = HERE.parents[1]; BUNDLE = EXT.parent
BASE_FILES = ["a1_feats.py", "c1_feats.py", "e1_feats.py", "final_bufmode.pt", "fx_tslr.py", "ident_tables.npz", "m_feats.py", "sp_feats.py",
              "tta_core.py", "tta_ops.py", "tta_ops3.py", "tta_ops_ra.py", "xr_ident_stream.py", "zoo.py"]
SEED_KEYS = ("seed_F", "seed_Y", "seed_subj", "seed_rows", "seed_names")
LIB_SEED = '''    Y = np.asarray(rt["seed_Y"], np.float64); subj = np.asarray(rt["seed_subj"]).astype(str)
    seed = _Shared({int(i): dict(F=T.normalize(np.asarray(F, np.float64)), Y=Y, subj=subj) for i, F in rt["seed_F"].items()})
'''
LIB_NOSEED = '''    assert not any(k.startswith("seed") for k in rt), "R4n: final_route.pt must not hold training examples"
    seed = _Shared({})                                                  # R4n (final_pack8.py): no stored training windows / labels; personal heads = plain PHead
'''
STATIC = {  # file of the package -> source inside the bundle
    "submission.py": BUNDLE / "src/inference/submission.py", "pm_mix.py": BUNDLE / "src/inference/pm_mix.py", "xt3_ops.py": BUNDLE / "src/inference/xt3_ops.py",
    "lcm_sg.py": EXT / "src/part2_sg/src/track2_lcm/pkg_lcm_sg_fast.py", "lcm_gate.py": EXT / "src/part4_gate/src/track2_lcm/pkg_lcm_gate.py",
    "lcm_rlg_gpu.py": EXT / "src/part4_gate/src/track2_lcm/pkg_lcm_rlg_gpu.py", "lcm_wgk.py": EXT / "src/part5_wgk/src/track2_lcm/pkg_lcm_wgk.py",
    "lcm_lf.py": EXT / "configs/zip/lcm_lf.py", "lcm_t1.py": EXT / "configs/zip/lcm_t1.py", "README.md": EXT / "configs/zip/README_package.md",
    "lcm_gate_config.json": EXT / "configs/zip/lcm_gate_config.json", "lcm_lf_config.json": EXT / "configs/zip/lcm_lf_config.json",
    "lcm_rh2_config.json": EXT / "configs/zip/lcm_rh2_config.json", "lcm_wgk_config.json": EXT / "configs/zip/lcm_wgk_config.json",
    "RECEIPT_lcm_lf6.json": EXT / "configs/zip/RECEIPT_lcm_lf6.json"}


def ld(p): return torch.load(p, map_location="cpu", weights_only=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("base", "r4", "seedtab", "ext", "pm", "out"): ap.add_argument("--" + k, required=True)
    ap.add_argument("--zip", default=None); a = ap.parse_args()
    base, r4, W, out = Path(a.base), Path(a.r4), Path(a.ext), Path(a.out); assert not out.exists(), f"{out} exists"; out.mkdir(parents=True)
    for f in BASE_FILES: shutil.copy(base / f, out / f)
    # final_members.pt: base members, R4 pipeline
    ck, ck4 = ld(base / "final_members.pt"), ld(r4 / "final_members.pt"); assert ck["design"]["route"].get("seed") is False
    new = dict(ck); new["pipeline"] = copy.deepcopy(ck4["pipeline"])
    new["design"] = dict(ck["design"], name=ck["design"]["name"] + "+seed", pipeline=copy.deepcopy(ck4["pipeline"]), route=dict(ck["design"]["route"], seed=True))
    torch.save(new, out / "final_members.pt")
    # final_lib.py: loader lines of the R4 package
    text = (base / "final_lib.py").read_text(); assert text.count(LIB_NOSEED) == 1 and (r4 / "final_lib.py").read_text().count(LIB_SEED) == 1, "final_lib.py loader lines"
    (out / "final_lib.py").write_text(text.replace(LIB_NOSEED, LIB_SEED))
    # final_route.pt: base route + support tables
    rt, src = ld(base / "final_route.pt"), ld(a.seedtab); assert set(SEED_KEYS) <= set(src) and not set(SEED_KEYS) & set(rt)
    rt_new = dict(rt); rt_new.update({k: src[k] for k in SEED_KEYS}); torch.save(rt_new, out / "final_route.pt")
    # extension outputs, personal classifiers, static files
    for i in range(6): shutil.copy(W / f"lcm_lf_{i}.pt", out / f"lcm_lf_{i}.pt")
    for i in range(4): shutil.copy(W / "sg_fit" / f"lcm_sg_{i}.npz", out / f"lcm_sg_{i}.npz")
    shutil.copy(W / "sg_fit" / "lcm_sg_prior.npz", out / "lcm_sg_prior.npz"); shutil.copy(W / "lcm_sg_config.json", out / "lcm_sg_config.json")
    shutil.copy(W / "lcm_rh2_maps.npz", out / "lcm_rh2_maps.npz"); shutil.copy(W / "lcm_rh2.py", out / "lcm_rh2.py")
    shutil.copy(a.pm, out / "final_pm.pt")
    for f, s in STATIC.items(): shutil.copy(s, out / f)
    files = sorted(p.name for p in out.iterdir()); assert len(files) == 47, len(files)
    for f in files: print(hashlib.sha256((out / f).read_bytes()).hexdigest(), f)
    if a.zip:
        with zipfile.ZipFile(a.zip, "w", zipfile.ZIP_DEFLATED) as z:
            for f in files: z.write(out / f, f)
        print("zip", a.zip, Path(a.zip).stat().st_size)


if __name__ == "__main__": main()
