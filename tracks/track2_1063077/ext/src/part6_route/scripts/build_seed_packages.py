"""Sealed-candidate packages WITH jm's routing seed (user 11/17; build + check only, nothing uploaded or registered). Nothing is written under track2_jm.

  --which r5as_lf6       P-seed  jm R5a2 (buffer auth16) + seed + LF6 (vote 0.375)                          = board R5as + LF6
          r5ms_lf6_rlg   P-G1    jm R5m2 (buffer b16)    + seed + LF6 + relabel gate                         = board G1 (R5sbrt+LF0.375+RLG)
          r5as_lf6_rlg   P-G1a   jm R5a2 (buffer auth16) + seed + LF6 + relabel gate
  every package carries the WinPrior2 option (default OFF: config "winprior2": false; check/wp2_on switches it on).

"seed" = jm's known-participant seeding of the personal heads (tta_ops_ra.PHeadR; routing spec RpostsX10): once a session is identified as a training
participant, <= 200 class-balanced stored training windows of that participant (head features + true labels) enter the kernel-ridge history of the
session's personal heads. jm shipped it in R2 / R3 / R4 and removed it in R4n (backbone/final_pack8.py `derive`: R4 -> R4n) from which R5 was built.
This builder applies the EXACT INVERSE of that derivation to the R5 ZIP — no new implementation:
  1. final_lib.py      the two loader lines final_pack8 wrote (LIB_NEW) -> the two lines of jm's R4 / R2 ZIP (LIB_OLD). Nothing else.
  2. final_route.pt    jm's R4 file, byte-identical (PROTEUS_final_v4a_p1a_r4_fast.zip). Asserted: every key the R5 file has is equal leaf by leaf, the
                       only additional keys are the seed tables (seed_F 32 heads, seed_Y, seed_subj, seed_rows, seed_names).
  3. final_members.pt  the R5 file re-saved with `pipeline` = the R4 ZIP's pipeline (PHead -> PHeadR + T0 10, hi 0.5, c_seed 1.0, every_seed 5,
                       vote "post", stagger True = final_pack5.route_spec) and the design record (name + "+seed", pipeline, route.seed True).
                       Asserted: every other leaf (79 member specs / weights, votes, priors, ...) equals jm's file; the first 71 members equal the R4
                       ZIP's 71 members leaf by leaf (the networks the seed features were computed with), the seed heads' names match.
  everything else of jm's ZIP stays byte-identical (asserted). tta_ops_ra.py (the seed stream code) is the same file in the R2, R4 and R5 ZIPs.
Ours: lcm_lf.py = the S1 package's LF library [+ the relabel gate of scripts/build_r5a2_lf6_rlg_package.py = the third package's lcm_lf.py, with the
operator-name assertion widened to PHeadR (two statements)] + WinPrior2 (scripts/build_wp2_package.py, text unchanged); lcm_lf_0..5.pt + lcm_lf_config.json
from the S1 package (r5a2_lf6); submission.py = jm's with the loader wrapped and the Solver name; RECEIPT_lcm_seed.json; gate packages: xt3_ops.py (jm,
unchanged). README.md = a note at the top + jm's R5 README (text unchanged) + the declaration addendum (LF6, relabel gate, data; --addendum) + section D (seed).

Output (LOCAL disk) work/legacy/track2_local/packages/<name>/{<name>/, PROTEUS_<name>.zip, src/ (jm ZIP copies), check/...}:
  ONE component off each (the package's code; only the named file differs):
  check/seed_off        final_route.pt with EMPTY seed tables (seed_F = {})  -> gate packages: must equal the third package r5a2_lf6_rlg; r5as_lf6: the S1 package
  check/gate_off        (gate packages) config relabel_gate false, seed on          check/lf_off  config n_members 0 (no LF members)
  check/route_off       FORCED: final_route.pt with p_fire = p_hold = p_against (0.1) -> no session is ever identified: no seed, no experts, the relabel
                        pipeline's output on every session from window 10 on (gate packages)
  check/wp2_on          WinPrior2 W 36, gamma 0.5              check/wp2_g0  wrapper installed with gamma 0 (must equal the shipped package)
  check/rlg_fast        (gate packages, timing / decision table only, NOT shipped) relabel with 1 round, refit every 5 windows (config relabel.every)
  check/ref_base_lf6    (b16 only) jm's R5m2 unchanged + LF6, the S1 recipe on the R5m2 ZIP (reference of seed_off)
  check/round_k0_p1*    ROUND-LEVEL form (training = round p1 of seed set 0): the package's code files + jm's round weights (submission/verify9r5{a2,m2}_p1k0_fast,
                        seed tables of submission/verify7r4_p1k0_fast, same inverse derivation) + the stored round-level LF6 weights -> comparable with the
                        offline replay tables (jm results/xform/brd/pred, ours results/u_p1a/preds). _lf0 = LF vote 0, _noseed_lf0 = seed off (control).
Manifest: results/tables/seed_packages.md (one section per package, rewritten by this script).   python scripts/build_seed_packages.py --which r5as_lf6"""
import sys
sys.dont_write_bytecode = True
import argparse, copy, difflib, hashlib, importlib.util, json, shutil, time, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; MAIN = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_lcm')); JM = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_jm'))
PK = Path(__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), 'track2_local/packages')); S1 = PK / "r5a2_lf6"; RLG = PK / "r5a2_lf6_rlg"; S1_ZIP_SHA = "c86bb529efb016299d501a6dea46a7f951a70a84ad8c20ef31ed0bd4bacba9f9"
JMZ = {"r5a2": ("PROTEUS_final_v4a_p1a_r5a2_fast.zip", "f84b60c955c99abb230c8f066f8761f7a563a90ea49fa0b54a89ef53bdc03dad", "aa703bda4b810d80a9a66cc75df1fd2d"),   # md5 = jm docs/R5_PACKAGE_1115.md section 7
       "r5m2": ("PROTEUS_final_v4a_p1a_r5m2_fast.zip", "e8dbe606c6f761f8bf213d55d33c850a9fe8986194f70bd38940f4a33e16bb72", "3a037659496e0bac16207894993faa51"),   # md5 = jm docs/R5_PACKAGE_1115.md section 7
       "r4": ("PROTEUS_final_v4a_p1a_r4_fast.zip", "095e5aa35049ffbd997f02957492e8103c40ff14bbe59d4cd9a39a709882a86b", "22506e204ced9455fff8f334e18c889b")}     # sha256 / md5 as found on 2026-11-17 (not in jm's docs)
WHICH = {"r5as_lf6": dict(base="r5a2", gate=False, solver="FXv4-p1a-R5a2s+LF6", bufmode="auth16", round_src="verify9r5a2_p1k0_fast"),
         "r5ms_lf6_rlg": dict(base="r5m2", gate=True, solver="FXv4-p1a-R5m2s+LF6+RLG", bufmode="b16", round_src="verify9r5m2_p1k0_fast"),
         "r5as_lf6_rlg": dict(base="r5a2", gate=True, solver="FXv4-p1a-R5a2s+LF6+RLG", bufmode="auth16", round_src="verify9r5a2_p1k0_fast")}
ROUND_R4 = "verify7r4_p1k0_fast"; ROUND_LF = MAIN / "results/recipe_local/proteus/lcm_team16_lf3c3_pb/screen_k0/p1"; RK, RR = 0, "p1"
RELABEL = dict(beta=0.5, rounds=3, cproto_lam=3.0); WP2 = dict(W=36, gamma=0.5); RLG_FAST = dict(beta=0.5, rounds=1, cproto_lam=3.0, every=5)   # RLG_FAST: check variant only (offline "+RLGf": 1 round, refit every 5 windows)
SEED_KEYS = ("seed_F", "seed_Y", "seed_subj", "seed_rows", "seed_names"); ROUTE_KW = dict(T0=10, hi=0.5, c_seed=1.0, every_seed=5, vote="post", stagger=True)   # final_pack5.route_spec / final_pack8.ROUTE_KW
OPS_BASE = ["T3A", "CProto", "PHead", "Ens", "SoftPrior", "ExpertMix"]; OPS_SEED = ["T3A", "CProto", "PHeadR", "Ens", "SoftPrior", "ExpertMix"]

# the two loader lines of final_lib.py (text of jm's backbone/final_pack8.py LIB_OLD / LIB_NEW; LIB_OLD is asserted to stand in the R4 ZIP's final_lib.py)
LIB_OLD = '''    Y = np.asarray(rt["seed_Y"], np.float64); subj = np.asarray(rt["seed_subj"]).astype(str)
    seed = _Shared({int(i): dict(F=T.normalize(np.asarray(F, np.float64)), Y=Y, subj=subj) for i, F in rt["seed_F"].items()})
'''
LIB_NEW = '''    assert not any(k.startswith("seed") for k in rt), "R4n: final_route.pt must not hold training examples"
    seed = _Shared({})                                                  # R4n (final_pack8.py): no stored training windows / labels; personal heads = plain PHead
'''

# relabel gate: the text of scripts/build_r5a2_lf6_rlg_package.py GATE_CODE with the two statements below replaced (PHeadR is accepted as jm's personal head
# and its six routing keywords are dropped before the relabel pipeline's PHead2 is built, so that the relabel pipeline is exactly the rlg package's)
GATE_OLD1 = '''assert [n for n, _ in spec] == ["T3A", "CProto", "PHead", "Ens", "SoftPrior", "ExpertMix"], spec'''
GATE_NEW1 = '''assert [n for n, _ in spec] in (["T3A", "CProto", "PHead", "Ens", "SoftPrior", "ExpertMix"], ["T3A", "CProto", "PHeadR", "Ens", "SoftPrior", "ExpertMix"]), spec'''
GATE_OLD2 = '''    rl[2] = ("PHead2", {**rl[2][1], "relabel": dict(beta=float(cfg["relabel"]["beta"]), rounds=int(cfg["relabel"]["rounds"]))})'''
GATE_NEW2 = '''    ph = {a: b for a, b in rl[2][1].items() if a not in ("T0", "hi", "c_seed", "every_seed", "vote", "stagger")}   # PHeadR -> the p1a PHead settings (jm final_pack8.ROUTE_KW)
    p1a = dict(dict((n, kw) for n, kw in T.PIPELINES["p1a"])["PHead"]); assert {a: (tuple(b) if isinstance(b, list) else b) for a, b in ph.items()} == p1a, (ph, p1a)
    if "every" in cfg["relabel"]: ph["every"] = int(cfg["relabel"]["every"])   # refit cadence of the relabel heads: check variant rlg_fast only; the shipped config has no such key (p1a: every window)
    rl[2] = ("PHead2", {**ph, "relabel": dict(beta=float(cfg["relabel"]["beta"]), rounds=int(cfg["relabel"]["rounds"]))})'''


def digest(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def link_copy(src, dst, replace):
    """dst = folder of symlinks to the files of src, except the names in `replace` (written by the caller)."""
    dst.mkdir(parents=True)
    for p in sorted(src.iterdir()):
        if p.is_file() and p.name not in replace: (dst / p.name).symlink_to(p)


def diff_leaves(a, b, path="", out=None):
    """leaves of two nested objects (dict / list / tuple / tensor / array / scalar / object with __dict__) that differ -> [path]."""
    import numpy as np, torch
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b): out.append(path + " (keys)"); return out
        for k in a: diff_leaves(a[k], b[k], f"{path}[{k!r}]", out)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b): out.append(path + " (length)"); return out
        for i, (x, y) in enumerate(zip(a, b)): diff_leaves(x, y, f"{path}[{i}]", out)
    elif isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)): out.append(path)
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)): out.append(path)
    elif type(a).__module__.startswith("pandas") or type(b).__module__.startswith("pandas"):                 # string arrays (seed_subj: pandas ArrowStringArray)
        if not (type(a) is type(b) and len(a) == len(b) and [str(x) for x in a] == [str(x) for x in b]): out.append(path)
    elif hasattr(a, "__dict__") and type(a) is type(b) and not isinstance(a, type): diff_leaves(vars(a), vars(b), path + ".__dict__", out)
    else:
        try: same = bool(a == b)
        except Exception: same = False                                    # noqa: BLE001
        if not same:
            try: same = len(a) == len(b) and all(str(x) == str(y) for x, y in zip(a, b))   # string arrays (pandas ArrowStringArray)
            except Exception: same = False                                # noqa: BLE001
        if not same: out.append(path)
    return out


def _norm(spec): return [[n, {a: (tuple(b) if isinstance(b, list) else b) for a, b in dict(kw).items()}] for n, kw in spec]


def seeded_members(ck, ck4):
    """the R5 member file with the R4 pipeline (inverse of final_pack8.noseed_pipeline). Returns (new object, record)."""
    old, new = _norm(ck["pipeline"]), _norm(ck4["pipeline"]); assert [n for n, _ in old] == OPS_BASE and [n for n, _ in new] == OPS_SEED, (old, new)
    for q in (0, 1, 3, 4, 5): assert old[q] == new[q], (q, old[q], new[q])                                    # every operator but the personal head: unchanged
    kw = new[2][1]; assert {a: b for a, b in kw.items() if a not in ROUTE_KW} == old[2][1] and {a: kw[a] for a in ROUTE_KW} == ROUTE_KW, kw   # PHeadR = PHead settings + the six routing keywords
    n4 = len(ck4["members"]); assert list(ck["names"][:n4]) == list(ck4["names"]) and len(ck["members"]) == n4 + 8, (n4, len(ck["members"]))
    d = diff_leaves(list(ck4["members"]), list(ck["members"][:n4]), "members"); assert not d, d[:5]            # the networks the R4 seed features were computed with
    for k in ("kinds", "grp", "mask", "w", "aligns"): assert not diff_leaves(list(ck4[k]), list(ck[k])[:n4], k), k
    for k in ("R0", "L0", "lam", "n0", "chunk", "n_chans", "n_times", "round", "k", "ch_names"): assert not diff_leaves(ck4[k], ck[k], k), k
    assert ck["design"]["route"].get("seed") is False and "seed" not in ck4["design"]["route"]
    out = dict(ck); out["pipeline"] = copy.deepcopy(ck4["pipeline"])
    out["design"] = dict(ck["design"], name=ck["design"]["name"] + "+seed", pipeline=copy.deepcopy(ck4["pipeline"]), route=dict(ck["design"]["route"], seed=True))
    return out, dict(pipeline_old=old, pipeline_new=new, design_name=out["design"]["name"], members=len(ck["members"]), members_equal_to_r4=n4)


def count_arrays(o):
    """(number of tensors / arrays, number of values) reachable from o."""
    import numpy as np, torch
    if isinstance(o, (torch.Tensor, np.ndarray)): return 1, int(o.numel() if isinstance(o, torch.Tensor) else o.size)
    if isinstance(o, dict): o = list(o.values())
    elif hasattr(o, "__dict__") and not isinstance(o, type) and not type(o).__module__.startswith("pandas"): o = list(vars(o).values())
    if isinstance(o, (list, tuple)):
        r = [count_arrays(x) for x in o]; return sum(a for a, _ in r), sum(b for _, b in r)
    return 0, 0


def check_members(path, ck):
    """the re-saved member file read back: only pipeline and design.{name, pipeline, route} differ from jm's object ck."""
    import torch
    new = torch.load(path, map_location="cpu", weights_only=False); assert list(new) == list(ck)
    d = [x for k in ck if k not in ("pipeline", "design") for x in diff_leaves(ck[k], new[k], k)]; assert not d, d[:5]
    d = [x for k in ck["design"] if k not in ("name", "pipeline", "route") for x in diff_leaves(ck["design"][k], new["design"][k], f"design[{k!r}]")]; assert not d and list(new["design"]) == list(ck["design"]), d[:5]
    assert [n for n, _ in new["pipeline"]] == OPS_SEED and new["design"]["route"]["seed"] is True; return new


def check_route(rt, rt4, ck):
    """R4 route file = R5 route file + the seed tables; the seed heads are members of the R5 member file under the same index and name."""
    import numpy as np
    assert set(rt4) - set(rt) == set(SEED_KEYS) and set(rt) <= set(rt4), (sorted(rt), sorted(rt4))
    d = [x for k in rt for x in diff_leaves(rt[k], rt4[k], k)]; assert not d, d[:5]
    ids = sorted(int(i) for i in rt4["seed_F"]); assert list(rt4["seed_names"]) == [ck["names"][i] for i in ids], "seed heads are not the R5 members of the same index"
    assert set(int(i) for i in rt4["fid_ids"]) <= set(ids); subj = np.asarray(rt4["seed_subj"]).astype(str); Y = np.asarray(rt4["seed_Y"]); n = len(subj)
    assert Y.shape == (n, 3) and (Y.sum(1) == 1).all() and all(np.asarray(F).shape[0] == n for F in rt4["seed_F"].values()) and sorted(set(subj)) == sorted(str(s) for s in rt4["subjects"])
    return dict(seed_heads=len(ids), seed_head_ids=ids, seed_head_names=list(rt4["seed_names"]), seed_rows=int(n), seed_rows_per_participant={s: int((subj == s).sum()) for s in sorted(set(subj))},
                seed_rows_per_class=[int(v) for v in Y.sum(0)], feature_dims=sorted({int(np.asarray(F).shape[1]) for F in rt4["seed_F"].values()}), dtype=str(np.asarray(next(iter(rt4["seed_F"].values()))).dtype),
                identity_heads=len(rt4["fid_ids"]), heads_seeded_but_not_in_identity=[ck["names"][i] for i in ids if i not in set(int(j) for j in rt4["fid_ids"])])


def patch_lib(text, r4_text):
    assert text.count(LIB_NEW) == 1 and text.count(LIB_OLD) == 0 and r4_text.count(LIB_OLD) == 1, "final_lib.py loader lines"
    new = text.replace(LIB_NEW, LIB_OLD); a, b = text.splitlines(), new.splitlines(); assert len(a) == len(b)
    ch = [(i + 1, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]; assert len(ch) == 2 and ch[1][0] == ch[0][0] + 1, ch
    ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != "equal"]; assert len(ops) == 1 and ops[0][0] == "replace", ops
    return new, [dict(line=i, jm_r5=x, here=y) for i, x, y in ch]


JM_SEED_SENT = """   - *seeded personal heads*: up to 200 class-balanced training windows of that participant (head features with their
     true labels, stored in `final_route.pt`) are added to the kernel-ridge history of the personal heads of step 5,
     which then use the adapted ensemble output after the personal heads as pseudo-labels;"""       # jm's wording (R2 / R4 ZIP README, step 6)
JM_FILES_SENT = """`final_route.pt` (training participants' mean
head features, seed windows' head features and labels, weights of the 40 personal experts)."""      # jm's wording (R2 / R4 ZIP README, Files)


def build_readme(jm_text, add, r4_readme, sr, gate):
    """README.md = note at the top + jm's R5 README (unchanged) + the declaration addendum (sentences adapted to the seed) + section D."""
    assert JM_SEED_SENT in r4_readme and JM_FILES_SENT in r4_readme, "jm's seed wording is not in the R4 ZIP README"
    assert "No training window, training feature or training label is stored" in jm_text and "`tta_ops_ra.PHeadR` is not part of the pipeline" in jm_text and "no stored training examples" in jm_text.splitlines()[0]
    pts = "three points: LF6 vote members, relabel gate, seeded personal heads" if gate else "two points: LF6 vote members, seeded personal heads"
    note = (f"> **This ZIP differs from the R5a2 description below in {pts} — see the end of this file (sections A–D).** Where the text below says that no\n"
            "> training window, training feature or training label is stored in the package or used at evaluation time (title, step 6, \"This build (R4n)\",\n"
            "> Files), or that `tta_ops_ra.PHeadR` is not part of the pipeline, section D at the end takes precedence for this ZIP: labelled head features of\n"
            "> public training windows ARE stored in `final_route.pt` and ARE used for sessions identified as a public participant.\n\n")

    def rep(a, b):
        nonlocal add
        assert add.count(a) == 1, a[:70]; add = add.replace(a, b)
    rep("# Additions to the R5a2 package in this ZIP (LF6 vote members, relabel gate) — declaration",
        "# Additions to the R5a2 package in this ZIP (LF6 vote members, relabel gate, seeded personal heads) — declaration" if gate else "# Additions to the R5a2 package in this ZIP (LF6 vote members, seeded personal heads) — declaration")
    rep("""Everything above this line is the description of the R5a2 package, which this ZIP contains unchanged (all of its files except `submission.py` are
byte-identical). The sections below""", """Everything above this line (below the note at the top) is the description of the R5a2 package. This ZIP contains its files byte-identical except
`submission.py` (loader line, name), `final_lib.py` (two loader lines), `final_members.pt` (the pipeline entry: personal head operator `PHead` ->
`PHeadR`), `final_route.pt` (seed tables added) and this file, see section D. The sections below""")
    rep("With the LF\n  vote set to 0 the package returns the R5a2 decisions exactly", "With the LF\n  vote set to 0 the R5a2 + LF6 package (without relabel gate and seed) returns the R5a2 decisions exactly")
    rep("""- Evaluation-time adaptation: causal, from the delivered windows of the current session only (alignment, AdaBN, T3A, personal heads, relabel gate);
  no true label of an evaluation window is ever available or used; everything is reset per session; nothing crosses sessions.""",
        """- Evaluation-time adaptation: causal (alignment, AdaBN, T3A, personal heads""" + (", relabel gate" if gate else "") + """), from the delivered windows of the current session, with one
  addition: for sessions identified as a public participant, up to 200 class-balanced PUBLIC training windows of that participant (head features with
  their true labels, stored in the package) are added to the kernel-ridge history of the personal heads (section D). No label of any evaluation
  window is used; all session state is reset per session; no evaluation data crosses sessions.""")
    rep("a routed session adds 4\n  participant-specific networks trained offline on public data (weight 0.1).", "a routed session adds 4\n  participant-specific networks trained offline on public data (weight 0.1) and seeds the personal heads (section D).")
    if not gate:
        i, j = add.index("## B. Relabel gate"), add.index("## C. Data and method declaration"); add = add[:i] + add[j:]
    pp = ", ".join(f"{s} {n}" for s, n in sr["seed_rows_per_participant"].items()); cl = " / ".join(str(v) for v in sr["seed_rows_per_class"])
    D = f"""
## D. Seeded personal heads (`tta_ops_ra.PHeadR`; seed tables in `final_route.pt`)
- This ZIP re-enables the seeding step of the earlier builds R2–R4, which the R5a2 description above (step 6, "This build (R4n)") says was removed.
  The description of that step in those builds applies here: for a routed session,
{JM_SEED_SENT}
- What is stored (`final_route.pt`, in addition to the per-participant mean head features and the 40 personal experts): head features of PUBLIC
  training windows with their TRUE LABELS — `seed_F` (L2-normalised head-input features, {sr['dtype']}, of {sr['seed_heads']} members with a linear head: the {sr['identity_heads']} members
  of the model-feature identity and {', '.join('`' + n + '`' for n in sr['heads_seeded_but_not_in_identity'])}; computed for the R4 build by streaming the public
  training sessions through its members — the first 71 members of this package, identical weights — with the batch-norm buffer of that build, the
  last 15 windows), `seed_Y` (one-hot true class), `seed_subj` (participant), `seed_rows` (window index), `seed_names`:
  {sr['seed_rows']:,} windows = at most 200 class-balanced windows per public participant ({pp}; per class {cl}).
  The file list of those builds described this state as: {JM_FILES_SENT.replace(chr(10), ' ')}
- When it is used: only in a session that the known-participant routing identifies as one of the 10 public participants, and only from the first
  window at which it does (window index ≥ 10 and posterior of the top public participant ≥ 0.5). At that window the stored windows of that
  participant enter the kernel-ridge history of the session's personal heads (weight 1, refit staggered over 5 windows); from then on the pseudo-labels
  of the session's windows are the adapted ensemble output after the personal heads. Before that window, and in every session that is never
  identified, the seed tables are not used{' (such a session runs the relabel pipeline of section B from window 10 on)' if gate else ''}.
- No label of an evaluation window is used. The stored labels are those of public training windows of the public participants.
- Files that differ from the R5a2 package for this step: `final_lib.py` (two loader lines of `load5`, as in the R2–R4 builds), `final_members.pt`
  (pipeline entry `PHead` -> `PHeadR` with T0 10, hi 0.5, c_seed 1.0, every_seed 5, vote "post", stagger; all member weights unchanged),
  `final_route.pt` (the R4 build's file = the R5a2 file + the seed tables). `tta_ops_ra.py` is unchanged; `PHeadR` in it IS part of this pipeline.
"""
    out = note + jm_text + ("" if jm_text.endswith("\n") else "\n") + "\n" + add.rstrip("\n") + "\n" + D; assert out.count(jm_text) == 1; return out


def lcm_lib(gate):
    lib = (S1 / "r5a2_lf6" / "lcm_lf.py").read_text(); assert "\ndef wrap(fs, d, meta):" in lib and "_GateAdapter" not in lib and "_WP2Adapter" not in lib
    g = _mod(ROOT / "scripts/build_r5a2_lf6_rlg_package.py", "b_rlg").GATE_CODE; w = _mod(ROOT / "scripts/build_wp2_package.py", "b_wp2").WP2_CODE
    assert g.count(GATE_OLD1) == 1 and g.count(GATE_OLD2) == 1; g2 = g.replace(GATE_OLD1, GATE_NEW1).replace(GATE_OLD2, GATE_NEW2).replace("(scripts/build_r5a2_lf6_rlg_package.py)", "(scripts/build_r5a2_lf6_rlg_package.py; PHeadR accepted: scripts/build_seed_packages.py)")
    if gate: assert lib + g == (RLG / "r5a2_lf6_rlg" / "lcm_lf.py").read_text(), "the third package's lcm_lf.py is not S1's library + GATE_CODE"
    return lib + (g2 if gate else "") + w


def round_variants(out, pk, cfg, W, lf_names):
    """check/round_k0_p1*: symlink folders = the package's code files + the round weights of out/src/round_k0_p1 + the stored round-level LF6 weights.
    Folders that exist are left as they are (so that --add-round-variants can add new ones to a finished build)."""
    import torch
    rsrc = out / "src" / "round_k0_p1"; C = out / "check"; lfc = torch.load(ROUND_LF / "weights.pt", map_location="cpu", weights_only=False); ch = json.loads((JM / "results/analysis/ch_names.json").read_text())
    rcfg = dict(n_members=6, lf_idx=[int(i) for i in lfc["lf_idx"]], lf_kw=dict(lfc["lf_kw"]), k_bn=16, w_lf=cfg["w_lf"])
    man = json.loads((MAIN / "data/windows/official_v1/manifest.json").read_text())["channel_names"]   # the round members were trained on the same 16 frontal channels in index order (as scripts/b1_recipe_check.py), the final ones in name order
    assert lfc["n_members"] == 6 and rcfg["lf_kw"] == cfg["lf_kw"] and ch == man and rcfg["lf_idx"] == sorted(cfg["lf_idx"]), "round LF channels"
    round_files = {"final_members.pt": rsrc / "seeded_final_members.pt", "final_route.pt": rsrc / "r4_final_route.pt", "ident_tables.npz": rsrc / "ident_tables.npz", "final_bufmode.pt": rsrc / "final_bufmode.pt"}
    for f in list(round_files.values()) + [rsrc / "r4_final_route_seed_off.pt"]: assert f.is_file(), f
    rvar = {"round_k0_p1": dict(), "round_k0_p1_lf0": dict(w_lf=0.0), "round_k0_p1_noseed_lf0": dict(w_lf=0.0)}                       # offline: R5srt+LF0.375 | auth16+M_s | auth16+M_n
    if W["gate"]: rvar = {"round_k0_p1": dict(), "round_k0_p1_gate_off_lf0": dict(w_lf=0.0, relabel_gate=False),                     # offline: R5s[b]rt+LF0.375+RLG | <buf>+M_s
                          "round_k0_p1_noseed": dict(), "round_k0_p1_gate_off": dict(relabel_gate=False), "round_k0_p1_lf_off": dict(n_members=0),
                          "round_k0_p1_rlg_fast": dict(relabel=RLG_FAST), "round_k0_p1_noseed_gate_off": dict(relabel_gate=False)}                 # timing: cheap relabel | the S1 form (R5n[b]rt+LF0.375)   # R5n[b]rt+LF0.375+RLG | R5s[b]rt+LF0.375 | timing
    for tag, kw in rvar.items():
        d = C / tag
        if d.exists(): continue
        link_copy(pk, d, set(round_files) | {"lcm_lf_config.json", "README.md", "RECEIPT_lcm_seed.json"} | set(lf_names))
        for f, q in round_files.items(): (d / f).symlink_to(rsrc / "r4_final_route_seed_off.pt" if f == "final_route.pt" and "noseed" in tag else q)
        for i in range(6): (d / f"lcm_lf_{i}.pt").symlink_to(ROUND_LF / f"weights_{i}.pt")
        (d / "lcm_lf_config.json").write_text(json.dumps({**cfg, **rcfg, "source": str(ROUND_LF), "lf_receipt": None, **kw}, indent=1))
    return rvar


def main():
    import numpy as np, torch
    ap = argparse.ArgumentParser(); ap.add_argument("--which", required=True, choices=list(WHICH))
    ap.add_argument("--addendum", default=__import__("os").path.join(__import__("os").environ.get("KU_LEGACY_ROOT", "work/legacy"), '.claude/jobs/ca1ca7d2/tmp/README_addendum_common.md'), help="declaration addendum (sections A LF6, B relabel gate, C data / method) written by the main session")
    ap.add_argument("--add-round-variants", action="store_true", help="finished build: only add the check/round_k0_p1* folders that do not exist yet (the package and its ZIP are not touched)"); a = ap.parse_args()
    if a.add_round_variants:
        out = PK / a.which; pk = out / a.which; cfg = json.loads((pk / "lcm_lf_config.json").read_text()); before = sorted(q.name for q in (out / "check").iterdir())
        rv = round_variants(out, pk, cfg, WHICH[a.which], [f"lcm_lf_{i}.pt" for i in range(6)]); print("added:", sorted(set(q.name for q in (out / "check").iterdir()) - set(before)), "| all round variants:", sorted(rv)); return
    name = a.which; W = WHICH[name]; out = PK / name
    assert not out.exists(), f"{out} exists: choose a new folder"; assert digest(S1 / "PROTEUS_r5a2_lf6.zip") == S1_ZIP_SHA, "the S1 package is not the recorded build"
    (out / "src").mkdir(parents=True); src = {}
    for k in (W["base"], "r4"):
        fn, sha, md5 = JMZ[k]; src[k] = out / "src" / fn; shutil.copy(JM / "deliverables" / fn, src[k]); assert digest(src[k]) == sha and digest(src[k], "md5") == md5, f"{fn}: not the recorded build"
    jm = out / f"jm_{W['base']}"; pk = out / name; r4d = out / "src" / "r4_files"
    with zipfile.ZipFile(src[W["base"]]) as z:
        names = z.namelist(); assert all("/" not in n for n in names); z.extractall(jm); z.extractall(pk)
    with zipfile.ZipFile(src["r4"]) as z: z.extract("final_route.pt", r4d); z.extract("final_members.pt", r4d); z.extract("final_lib.py", r4d); z.extract("tta_ops_ra.py", r4d)
    ld = lambda p: torch.load(p, map_location="cpu", weights_only=False)
    assert (r4d / "tta_ops_ra.py").read_bytes() == (jm / "tta_ops_ra.py").read_bytes(), "the seed stream code of the R4 ZIP differs from the R5 ZIP's"
    bm = str(ld(jm / "final_bufmode.pt")["bufmode"]); assert bm == W["bufmode"], bm
    # ---- 1. final_lib.py: two loader lines
    lib, lib_changes = patch_lib((jm / "final_lib.py").read_text(), (r4d / "final_lib.py").read_text()); (pk / "final_lib.py").write_text(lib)
    # ---- 2. final_route.pt: jm's R4 file
    ck = ld(jm / "final_members.pt"); ck4 = ld(r4d / "final_members.pt"); rt = ld(jm / "final_route.pt"); rt4 = ld(r4d / "final_route.pt")
    seed_rec = check_route(rt, rt4, ck); shutil.copy(r4d / "final_route.pt", pk / "final_route.pt"); assert digest(pk / "final_route.pt") == digest(r4d / "final_route.pt")
    # ---- 3. final_members.pt: R4 pipeline
    new, mem_rec = seeded_members(ck, ck4); torch.save(new, pk / "final_members.pt"); back = check_members(pk / "final_members.pt", ck); na, nv = count_arrays({k: v for k, v in back.items() if k not in ("pipeline", "design")})
    assert (na, nv) == count_arrays({k: v for k, v in ck.items() if k not in ("pipeline", "design")}); mem_rec.update(resave_check=dict(tensors_and_arrays_compared=na, values_compared=nv, differing=0, not_compared=["pipeline", "design.name", "design.pipeline", "design.route"]))
    changed = {"final_lib.py", "final_route.pt", "final_members.pt", "submission.py", "README.md"}
    for n in names:
        if n not in changed: assert (pk / n).read_bytes() == (jm / n).read_bytes(), n
    # ---- ours: LF6 as in S1, [gate], WinPrior2 option
    (pk / "lcm_lf.py").write_text(lcm_lib(W["gate"])); cfg = json.loads((S1 / "r5a2_lf6" / "lcm_lf_config.json").read_text()); assert cfg["n_members"] == 6 and cfg["w_lf"] == 0.375
    for i in range(6): shutil.copy(S1 / "r5a2_lf6" / f"lcm_lf_{i}.pt", pk / f"lcm_lf_{i}.pt")
    if W["gate"]:
        cfg.update(relabel_gate="unrouted", relabel=RELABEL); x3 = RLG / "r5a2_lf6_rlg" / "xt3_ops.py"; assert digest(x3) == digest(JM / "backbone/xt3_ops.py"), "xt3_ops.py changed in jm's backbone"; shutil.copy(x3, pk / "xt3_ops.py")
    cfg["winprior2"] = False; (pk / "lcm_lf_config.json").write_text(json.dumps(cfg, indent=1))
    t = (pk / "submission.py").read_text(); a1 = "        import final_lib\n"; a2 = "        return final_lib.fast(final_lib.load5(d, meta), meta)\n"; a3 = f'name = "FXv4-p1a-R5{W["base"][2:]}"'
    assert t.count(a1) == 1 and t.count(a2) == 1 and t.count(a3) == 1, t
    sub = t.replace(a1, "        import final_lib, lcm_lf\n").replace(a2, "        return lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta)   # + lcm LF6 as vote-only members, options of lcm_lf_config.json (lcm_lf.py)\n").replace(a3, f'name = "{W["solver"]}"')
    (pk / "submission.py").write_text(sub)
    with zipfile.ZipFile(src["r4"]) as z: r4_readme = z.read("README.md").decode()
    add = Path(a.addendum); shutil.copy(add, out / "src" / add.name); readme = build_readme((jm / "README.md").read_text(), add.read_text(), r4_readme, seed_rec, W["gate"]); (pk / "README.md").write_text(readme)
    lfsha = {f"lcm_lf_{i}.pt": digest(pk / f"lcm_lf_{i}.pt") for i in range(6)}
    rec = dict(built=time.strftime("%Y-%m-%d %H:%M:%S %z"), builder=f"scripts/build_seed_packages.py --which {name}", status="build + check only; not uploaded, not registered",
               jm_base_zip=dict(file=JMZ[W["base"]][0], sha256=JMZ[W["base"]][1], md5=JMZ[W["base"]][2]), jm_seed_source_zip=dict(file=JMZ["r4"][0], sha256=JMZ["r4"][1], md5=JMZ["r4"][2], taken=["final_route.pt (whole file)", "the pipeline entry of final_members.pt", "two loader lines of final_lib.py"]),
               unchanged_jm_files=sorted(n for n in names if n not in changed),
               changed_jm_files={"final_lib.py": dict(what="the two loader lines of load5 are those of jm's R4 / R2 ZIP again (inverse of backbone/final_pack8.py derive)", lines=lib_changes),
                                 "final_route.pt": dict(what="jm's R4 file, byte-identical; = the R5 file + the seed tables (every common key equal leaf by leaf)", sha256=digest(pk / "final_route.pt"), **seed_rec),
                                 "final_members.pt": dict(what="jm's R5 file re-saved with the R4 pipeline (PHead -> PHeadR + routing keywords) and the design record; every other leaf equal", sha256=digest(pk / "final_members.pt"), sha256_jm=digest(jm / "final_members.pt"), **mem_rec),
                                 "submission.py": f"loader wrapped by lcm_lf.wrap; Solver name '{W['solver']}'",
                                 "README.md": dict(what="a note at the top + jm's R5 README (text unchanged, asserted) + the declaration addendum (sections A LF6, B relabel gate, C data and method; sentences adapted to the seed) + section D (seeded personal heads)",
                                                   addendum=str(add), addendum_sha256=digest(add), sha256=digest(pk / "README.md"))},
               added_files=sorted(["lcm_lf.py", "lcm_lf_config.json", "RECEIPT_lcm_seed.json"] + list(lfsha) + (["xt3_ops.py"] if W["gate"] else [])), lf_weights_sha256=lfsha, lf_vote_total=cfg["w_lf"], lf_from=f"S1 package r5a2_lf6 (ZIP sha256 {S1_ZIP_SHA})",
               seed=dict(on=True, rule="tta_ops_ra.PHeadR: at the first window (index >= 10) where the identity routing fires (posterior of the top training participant >= 0.5), <= 200 class-balanced stored training windows of "
                                       "that participant (L2-normalised head features + true labels) are put into the kernel-ridge history of the session's personal heads; c_seed 1, refit staggered over 5 windows, pseudo-label vote 'post'",
                         offline_name="RpostsX10 (xra_route.NAMED) = board R5as (auth16) / the seeded b16+M rows"),
               relabel_gate=(dict(mode="unrouted", **RELABEL, rule="as r5a2_lf6_rlg: jm's pipeline for sessions identified by the routing (sticky from the first routed window), relabel pipeline (CProto lam 3.0, PHead2 relabel) for the others from window 10 on",
                                  xt3_ops_sha256=digest(pk / "xt3_ops.py")) if W["gate"] else None),
               winprior2=dict(shipped="off (config winprior2 false; the wrapper is not installed)", option=WP2),
               readme_note="README.md keeps jm's R5 text (which describes the build WITHOUT seeding, its step 6) and overrides it by a note at the top and sections A - D at the end.")
    (pk / "RECEIPT_lcm_seed.json").write_text(json.dumps(rec, indent=1, default=str))
    zf = out / f"PROTEUS_{name}.zip"
    with zipfile.ZipFile(zf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(pk.iterdir()):
            if p.is_file(): z.write(p, p.name)
    # ---- check variants (symlink folders, not shipped)
    C = out / "check"; var = lambda tag, **kw: (link_copy(pk, C / tag, {"lcm_lf_config.json"}), (C / tag / "lcm_lf_config.json").write_text(json.dumps({**cfg, **kw}, indent=1)))
    var("wp2_on", winprior2=WP2); var("wp2_g0", winprior2=dict(WP2, gamma=0.0)); var("lf_off", n_members=0)
    if W["gate"]: var("gate_off", relabel_gate=False); var("rlg_fast", relabel=RLG_FAST)
    vd = out / "src" / "variants"; vd.mkdir(); pa = float(rt4["cfg"]["p_against"]); assert pa < float(rt4["cfg"]["hi"]) <= float(rt4["cfg"]["p_fire"])
    torch.save(dict(rt4, seed_F={}), vd / "final_route_seed_off.pt"); torch.save(dict(rt4, cfg=dict(rt4["cfg"], p_fire=pa, p_hold=pa)), vd / "final_route_route_off.pt")
    for tag, f in (("seed_off", "final_route_seed_off.pt"), ("route_off", "final_route_route_off.pt")):                # ONE file differs: the route tables
        x = ld(vd / f); d = [q for k in rt4 if k != ("seed_F" if tag == "seed_off" else "cfg") for q in diff_leaves(rt4[k], x[k], k)]; assert not d and list(x) == list(rt4), d[:5]
        link_copy(pk, C / tag, {"final_route.pt"}); (C / tag / "final_route.pt").symlink_to(vd / f)
    if W["bufmode"] == "b16":                                                                    # reference of seed_off: jm's R5m2 unchanged + LF6 (the S1 recipe)
        d = C / "ref_base_lf6"; link_copy(jm, d, {"submission.py"})
        for f in ["lcm_lf.py", "lcm_lf_config.json"] + list(lfsha): (d / f).symlink_to(S1 / "r5a2_lf6" / f)
        (d / "submission.py").write_text(t.replace(a1, "        import final_lib, lcm_lf\n").replace(a2, "        return lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta)   # + lcm LF6 as vote-only members (lcm_lf.py)\n").replace(a3, f'name = "FXv4-p1a-R5{W["base"][2:]}+LF6"'))
    # ---- round-level form (k0 p1): the package's code + jm's round weights with the same inverse derivation + stored round LF6
    rs = JM / "submission" / W["round_src"]; r4s = JM / "submission" / ROUND_R4; rsrc = out / "src" / "round_k0_p1"; rsrc.mkdir()
    for f in ("final_members.pt", "final_route.pt", "ident_tables.npz", "final_bufmode.pt"): shutil.copy(rs / f, rsrc / f)
    shutil.copy(r4s / "final_route.pt", rsrc / "r4_final_route.pt"); shutil.copy(r4s / "final_members.pt", rsrc / "r4_final_members.pt")
    assert str(ld(rsrc / "final_bufmode.pt")["bufmode"]) == W["bufmode"]
    for f in sorted(p.name for p in rs.iterdir() if p.suffix == ".py" and p.name not in ("final_lib.py", "submission.py")): assert (rs / f).read_bytes() == (jm / f).read_bytes(), f"round package {f} differs from the final ZIP"
    assert (r4s / "ident_tables.npz").read_bytes() == (rs / "ident_tables.npz").read_bytes()
    rck = ld(rsrc / "final_members.pt"); rck4 = ld(rsrc / "r4_final_members.pt"); rrt = ld(rsrc / "final_route.pt"); rrt4 = ld(rsrc / "r4_final_route.pt"); assert (rck["round"], rck["k"], rrt4["round"], rrt4["k"]) == (RR, RK, RR, RK)
    assert not diff_leaves(_norm(rck["pipeline"]), _norm(ck["pipeline"])) and not diff_leaves(_norm(rck4["pipeline"]), _norm(ck4["pipeline"])), "round pipelines differ from the final ones"
    rseed = check_route(rrt, rrt4, rck); rnew, _ = seeded_members(rck, rck4); torch.save(rnew, rsrc / "seeded_final_members.pt"); check_members(rsrc / "seeded_final_members.pt", rck)
    torch.save(dict(rrt4, seed_F={}), rsrc / "r4_final_route_seed_off.pt"); x = ld(rsrc / "r4_final_route_seed_off.pt"); assert not [q for k in rrt4 if k != "seed_F" for q in diff_leaves(rrt4[k], x[k], k)] and x["seed_F"] == {}
    rvar = round_variants(out, pk, cfg, W, sorted(lfsha))
    (out / "check" / "ROUND_SOURCES.json").write_text(json.dumps(dict(round=RR, k=RK, jm_round_package=str(rs), jm_round_r4_package=str(r4s), seed_tables=rseed,
        sha256={**{f"{W['round_src']}/{f}": digest(rsrc / f) for f in ("final_members.pt", "final_route.pt", "ident_tables.npz", "final_bufmode.pt")}, f"{ROUND_R4}/final_route.pt": digest(rsrc / "r4_final_route.pt"),
                f"{ROUND_R4}/final_members.pt": digest(rsrc / "r4_final_members.pt"), "seeded_final_members.pt (ours)": digest(rsrc / "seeded_final_members.pt"), **{f"round LF weights_{i}.pt": digest(ROUND_LF / f"weights_{i}.pt") for i in range(6)}},
        variants={k: v for k, v in rvar.items()}), indent=1))
    # ---- manifest
    org = lambda n: ("jm R5 ZIP (unchanged)" if n in names and n not in changed else "jm R5 README (text unchanged) + note at the top + declaration sections A - D" if n == "README.md" else "jm R4 ZIP `final_route.pt` (unchanged; replaces the R5 file)" if n == "final_route.pt" else "jm R5 file, pipeline entry + design record changed (re-saved)" if n == "final_members.pt"
                     else "jm R5 file, 2 loader lines = jm R4 ZIP" if n == "final_lib.py" else "jm R5 file, loader line + Solver name" if n == "submission.py" else "jm backbone/xt3_ops.py (unchanged copy)" if n == "xt3_ops.py" else "lcm (= S1 package)" if n in lfsha else "lcm")
    rows = [(p.name, p.stat().st_size, digest(p), org(p.name)) for p in sorted(pk.iterdir()) if p.is_file()]; key = f"## {name} — manifest (written by scripts/build_seed_packages.py --which {name})"
    M = [key, "", f"- Package folder: `{pk}`; Solver name `{W['solver']}`; buffer mode `{bm}`; seed ON; relabel gate {'ON (unrouted)' if W['gate'] else 'not in this package'}; WinPrior2 OFF (option)",
         f"- ZIP: `{zf}` — {zf.stat().st_size:,} bytes, sha256 `{digest(zf)}`",
         f"- jm base ZIP: `{JMZ[W['base']][0]}` — {src[W['base']].stat().st_size:,} bytes, sha256 `{JMZ[W['base']][1]}`, md5 `{JMZ[W['base']][2]}`",
         f"- jm seed source ZIP: `{JMZ['r4'][0]}` — {src['r4'].stat().st_size:,} bytes, sha256 `{JMZ['r4'][1]}`, md5 `{JMZ['r4'][2]}` (taken: `final_route.pt`, the pipeline entry of `final_members.pt`, two loader lines of `final_lib.py`)",
         f"- Seed tables: {seed_rec['seed_rows']} stored training windows ({', '.join(f'{s} {n}' for s, n in seed_rec['seed_rows_per_participant'].items())}), {seed_rec['seed_heads']} heads, {seed_rec['dtype']}; per class {seed_rec['seed_rows_per_class']}",
         f"- Changed lines of `final_lib.py`: " + "; ".join(f"line {c['line']}: `{c['jm_r5'].strip()[:70]}…` → `{c['here'].strip()[:70]}…`" for c in lib_changes),
         f"- Check variants (symlink folders, not shipped): `{C}` ({', '.join(sorted(p.name for p in C.iterdir() if p.is_dir()))}); round-level sources `{C / 'ROUND_SOURCES.json'}`", "",
         "| file | bytes | sha256 | origin |", "|---|---|---|---|"] + [f"| `{n}` | {s:,} | `{h}` | {o} |" for n, s, h, o in rows]
    tab = ROOT / "results/tables/seed_packages.md"; old_t = tab.read_text() if tab.exists() else "# Seed packages (R5 + jm's routing seed + LF6 [+ relabel gate]) — prepared 2026-11-17; nothing uploaded, nothing registered\n"
    if key in old_t:
        i = old_t.index(key); j = old_t.find("\n## ", i + 1); old_t = old_t[:i].rstrip("\n") + ("\n\n" + old_t[j + 1:] if j > 0 else "")
    tab.write_text(old_t.rstrip("\n") + "\n\n" + "\n".join(M) + "\n"); print("\n".join(M[:9])); print(f"{len(rows)} files; total {sum(r[1] for r in rows):,} bytes")


if __name__ == "__main__":
    main()
