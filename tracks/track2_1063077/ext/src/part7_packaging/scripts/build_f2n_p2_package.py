"""F2n + P2 package (user 11/17 ~18:20: P2 GPU relabel adopted, mandatory in every later package): work/legacy/track2_local/packages/r5a2_lf6_rlg_p2/
{r5a2_lf6_rlg_p2/, PROTEUS_r5a2_lf6_rlg_p2.zip, check/}. Built from the F2n ZIP (PROTEUS_r5a2_lf6_rlg_r2.zip, sha256 1dad4aa5…5018; its folder is asserted
equal to the ZIP). No existing package is edited; nothing is written under track2_jm.

Changes vs F2n (every other file byte-identical, asserted):
  lcm_rlg_gpu.py      NEW: PHead2G = jm's xt3_ops.PHead2 with the head fits batched in float64 on the GPU (src/track2_lcm/pkg_lcm_rlg_gpu.py; = xt3_gpu route v2
                      of results/tables/rlg_gpu_identity.md), load-time self-test vs numpy (> 1e-9 -> CPU PHead2), per-call CPU fallback (3 failures -> off)
  lcm_lf.py           F2n's file + the P2 block (src/track2_lcm/pkg_lcm_lf_p2_block.py): new use_relabel_gate (PHead2G, relabel_rounds; accepts PHeadR for a
                      later seed build), bundle vote factor, seed guard
  lcm_lf_config.json  + relabel_gpu true, relabel_rounds 3, bundle_vote_factor 1.0, bundle_idx {E1, SP, A1, C1} (indices checked against final_members.pt
                      names), seed false; relabel = {beta 0.5, cproto_lam 3.0} (rounds moved to relabel_rounds)
  submission.py       Solver name FXv4-p1a-R5a2+LF6+RLG-P2
  README.md           F2n's README + section "B2. GPU form of the relabel operator"
  RECEIPT_lcm_lf6.json  updated record
check/ (symlink folders, not shipped): route_off (final_route.pt with p_fire = p_hold = p_against: F2n's check/src/final_route_route_off.pt),
  route_off_r2 (+ relabel_rounds 2), route_off_cpu (+ relabel_gpu false), bvf15 (bundle_vote_factor 1.5, routing as shipped).
Manifest: results/tables/f2n_p2_package.md (section "Manifest").     python scripts/build_f2n_p2_package.py"""
import sys
sys.dont_write_bytecode = True
import hashlib, json, re, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; PK = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages')); SRC = PK / "r5a2_lf6_rlg_r2"; SPK = SRC / "r5a2_lf6_rlg_r2"
SZIP = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_lcm/submissions/_FINAL_GenkiDama/PROTEUS_r5a2_lf6_rlg_r2.zip'))   # the uploaded F2n ZIP (moved there; sha asserted)
SZIP_SHA = "1dad4aa553b4a6f8d627a649e387216f5a3ead36d7f1d0dbebe5151dc71c5018"
OUT = PK / "r5a2_lf6_rlg_p2"; PKG = OUT / "r5a2_lf6_rlg_p2"; ZIP = OUT / "PROTEUS_r5a2_lf6_rlg_p2.zip"; NAME = "FXv4-p1a-R5a2+LF6+RLG-P2"
GPU_SRC = ROOT / "src/track2_lcm/pkg_lcm_rlg_gpu.py"; BLOCK = ROOT / "src/track2_lcm/pkg_lcm_lf_p2_block.py"
BUNDLES = {"E1": "e1:", "SP": "sp:", "A1": "s2a:", "C1": "s2c:"}          # jm's bundle prefixes in final_members.pt names (design extra_votes SP .25, E1 .5, A1 .5, C1 1.0)
CHANGED = ("lcm_lf.py", "lcm_lf_config.json", "submission.py", "README.md", "RECEIPT_lcm_lf6.json")

README_B2 = """## B2. GPU form of the relabel operator (`lcm_rlg_gpu.py`; key `relabel_gpu` in `lcm_lf_config.json`)
- The relabel operator of section B runs with the same arithmetic in float64 on the GPU: the kernel-ridge fits of all personal heads of one fit
  step (same windows, same targets and weights; only the kernel differs per head) are solved together in one batched `torch.linalg` call
  (`lcm_rlg_gpu.PHead2G`, a subclass of `xt3_ops.PHead2`; the operator's own code — rounds, targets, weights, prediction — is unchanged).
  Only the computation changes, not the method: offline on the 14 public sessions (9 cross-validation jobs x 3 delivery orders, 37,611 windows)
  it gives the same decision as the CPU operator on every window (largest posterior difference 1.2e-15).
- Safety: at load a self-test compares the GPU fit with the numpy fit on a small synthetic system; the GPU form is used only if they agree to
  1e-9, otherwise the CPU operator `xt3_ops.PHead2` is used. Any error in a GPU fit (CUDA, cuSOLVER, out of memory) makes that fit run on the
  CPU with the original numpy code; after three such errors the CPU operator is used for the rest of the run.
- Settings of this ZIP (`lcm_lf_config.json`): `relabel_gpu` true, `relabel_rounds` 3, `bundle_vote_factor` 1.0 (votes of the ensemble's member
  groups unchanged) — the behaviour described in section B.

"""


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def link_copy(src, dst, skip):
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.is_file() and p.name not in skip and p.suffix != ".pyc": (dst / p.name).symlink_to(p)


def bundle_idx():
    import torch
    ck = torch.load(SPK / "final_members.pt", map_location="cpu", weights_only=False); names = [str(n) for n in ck["names"]]; w = [float(x) for x in ck["w"]]
    ev = ck["design"]["extra_votes"]; out = {}
    for g, pre in BUNDLES.items():
        ix = [i for i, n in enumerate(names) if n.startswith(pre)]; assert ix and abs(sum(w[i] for i in ix) - float(ev[g])) < 1e-9, (g, ix, ev)
        out[g] = ix
    assert not set(out["E1"]) & set(out["C1"]) and len({i for v in out.values() for i in v}) == sum(len(v) for v in out.values())
    return out, {g: [names[i] for i in ix] for g, ix in out.items()}, {g: float(ev[g]) for g in BUNDLES}


def main():
    assert digest(SZIP) == SZIP_SHA, "not the F2n ZIP"; assert not OUT.exists(), f"{OUT} exists: choose a new folder"
    with zipfile.ZipFile(SZIP) as z:
        names = sorted(z.namelist())
        for n in names: assert z.read(n) == (SPK / n).read_bytes(), f"F2n folder differs from its ZIP: {n}"
    PKG.mkdir(parents=True)
    with zipfile.ZipFile(SZIP) as z:
        for n in names: (PKG / n).write_bytes(z.read(n))
    # ---- code
    lib = (PKG / "lcm_lf.py").read_text(); assert lib.count("def use_relabel_gate(model, cfg):") == 1 and "_P2_KEYS" not in lib
    (PKG / "lcm_lf.py").write_text(lib + BLOCK.read_text()); (PKG / "lcm_rlg_gpu.py").write_text(GPU_SRC.read_text())
    cfg = json.loads((PKG / "lcm_lf_config.json").read_text()); assert cfg["relabel_gate"] == "unrouted" and cfg["relabel"] == dict(beta=0.5, rounds=3, cproto_lam=3.0), cfg
    bi, bn, bv = bundle_idx()
    cfg = {**cfg, "relabel": dict(beta=0.5, cproto_lam=3.0), "relabel_rounds": 3, "relabel_gpu": True, "bundle_vote_factor": 1.0, "bundle_idx": bi, "seed": False}
    (PKG / "lcm_lf_config.json").write_text(json.dumps(cfg, indent=1))
    t = (PKG / "submission.py").read_text(); a = 'name = "FXv4-p1a-R5a2+LF6+RLG"'; assert t.count(a) == 1; (PKG / "submission.py").write_text(t.replace(a, f'name = "{NAME}"'))
    rd = (PKG / "README.md").read_text(); key = "## C. Data and method declaration"; assert rd.count(key) == 1; (PKG / "README.md").write_text(rd.replace(key, README_B2 + key))
    rec = json.loads((PKG / "RECEIPT_lcm_lf6.json").read_text())
    rec.update(built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder="scripts/build_f2n_p2_package.py (from the F2n ZIP PROTEUS_r5a2_lf6_rlg_r2.zip)", f2n_zip_sha256=SZIP_SHA,
               changed_jm_files={"submission.py": f"loader wrapped by lcm_lf.wrap; Solver name {NAME}"}, added_files=sorted(set(rec["added_files"]) | {"lcm_rlg_gpu.py"}),
               p2=dict(operator="lcm_rlg_gpu.PHead2G (GPU float64 batched form of xt3_ops.PHead2; self-test 1e-9; per-call CPU fallback)", relabel_rounds=3, relabel_gpu=True,
                       bundle_vote_factor=1.0, bundle_members=bn, bundle_votes=bv, seed=False,
                       identity="offline: 0 differing decisions of 37,611 windows, max |dp| 1.2e-15 (results/tables/rlg_gpu_identity.md)"),
               relabel_gate=dict(rec["relabel_gate"], operator="PHead2G (GPU) / PHead2 (CPU fallback)"))
    (PKG / "RECEIPT_lcm_lf6.json").write_text(json.dumps(rec, indent=1))
    for p in sorted(PKG.iterdir()):
        if p.name not in CHANGED and p.name != "lcm_rlg_gpu.py": assert p.read_bytes() == (SPK / p.name).read_bytes(), p.name
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(PKG.iterdir()):
            if p.is_file(): z.write(p, p.name)
    # ---- check folders (symlinks; not shipped)
    C = OUT / "check"; ro = SRC / "check/src/final_route_route_off.pt"; assert digest(ro) == "9abca92d3f4d8bffd4caa1ff87eca591ea8fdc807dd559a15135aaa9c9a4a2fd"
    assert (PKG / "final_route.pt").read_bytes() == (SPK / "final_route.pt").read_bytes()
    var = {"route_off": ({}, True), "route_off_r2": ({"relabel_rounds": 2}, True), "route_off_cpu": ({"relabel_gpu": False}, True), "bvf15": ({"bundle_vote_factor": 1.5}, False)}
    for tag, (upd, off) in var.items():
        d = C / tag; link_copy(PKG, d, {"lcm_lf_config.json"} | ({"final_route.pt"} if off else set()))
        if off: (d / "final_route.pt").symlink_to(ro)
        (d / "lcm_lf_config.json").write_text(json.dumps({**cfg, **upd}, indent=1))
    # ---- manifest
    rows = [(p.name, p.stat().st_size, digest(p), "changed" if p.name in CHANGED else "new (lcm)" if p.name == "lcm_rlg_gpu.py" else "= F2n") for p in sorted(PKG.iterdir()) if p.is_file()]
    M = ["## Manifest (written by scripts/build_f2n_p2_package.py)", "", f"- Package folder: `{PKG}`", f"- ZIP: `{ZIP}` — {ZIP.stat().st_size:,} bytes, sha256 `{digest(ZIP)}`",
         f"- Built from the F2n ZIP `{SZIP}` (sha256 `{SZIP_SHA}`), Solver `{NAME}`", f"- Bundle members (vote factor 1.0 in the ZIP): " + "; ".join(f"{g} {bi[g]} (vote {bv[g]})" for g in BUNDLES),
         f"- Check folders (symlinks, not shipped): `{C}` — " + ", ".join(f"`{k}`" for k in var), "", "| file | bytes | sha256 | vs F2n |", "|---|---|---|---|"] + \
        [f"| `{n}` | {s:,} | `{h}` | {o} |" for n, s, h, o in rows]
    tab = ROOT / "results/tables/f2n_p2_package.md"; old = tab.read_text() if tab.exists() else "# F2n + P2 package (r5a2_lf6_rlg_p2)\n"
    head = old[:old.index(M[0])].rstrip("\n") if M[0] in old else old.rstrip("\n"); tab.write_text(head + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M[:7]))


if __name__ == "__main__":
    main()
