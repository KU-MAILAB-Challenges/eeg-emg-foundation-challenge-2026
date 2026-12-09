# `final_members.pt` and `final_lib.py`: submitted ZIP vs the base R5a2 deliverable

Both files were produced by the seed step (`scripts/build_seed_packages.py` @362b90b6, called by `scripts/build_f2n_plus_package.py` @4bcfe781 for package
`r5a2_lf6_seed_p2_b15`, 2026-11-17 19:05 KST) and copied unchanged by every later builder (`PACKAGING_CHAIN.md`). Re-run in this audit (`pkg_seed_b15`):
both files byte-identical to the ZIP.

## final_members.pt — 3c15e7ba… (103,994,681 B) vs base R5a2 8dd5ca1b… (103,994,105 B), +576 B
All 2,790 tensors (24,713,540 values) and 166 numpy arrays are equal (dtype, shape, values); the 19 top-level keys and their order are equal.
Exactly 6 non-tensor leaves differ:

| path | submitted | base R5a2 |
|---|---|---|
| `pipeline[2][0]` | `'PHeadR'` | `'PHead'` |
| `pipeline[2][1]` | 6 extra keys `T0: 10, hi: 0.5, c_seed: 1.0, every_seed: 5, vote: 'post', stagger: True` (11 common keys equal) | — |
| `design['name']` | `'v4a_p1a_r5a2+seed'` | `'v4a_p1a_r5a2'` |
| `design['pipeline'][2][0]` | `'PHeadR'` | `'PHead'` |
| `design['pipeline'][2][1]` | the same 6 extra keys | — |
| `design['route']['seed']` | `True` | `False` |

The submitted `pipeline` equals base R4's `final_members.pt` pipeline. Code: `build_seed_packages.py` `seeded_members()` L123-135, in particular L133-134
`out["pipeline"] = deepcopy(ck4["pipeline"])` and `out["design"] = dict(ck["design"], name=…+"+seed", pipeline=deepcopy(ck4["pipeline"]), route=dict(…, seed=True))`
(`ck` = base R5a2 members, `ck4` = base R4 members, both read from the ZIPs; R4 ZIP sha256 095e5aa3… asserted).

## final_lib.py — c58c8fd4… (80,324 B) vs base R5a2 6e5f7ed1… (80,375 B)
Exactly two lines (514–515) of the loader differ (`final_lib_R5a2_vs_shipped.diff`):
```
-    assert not any(k.startswith("seed") for k in rt), "R4n: final_route.pt must not hold training examples"
-    seed = _Shared({})                                                  # R4n (final_pack8.py): no stored training windows / labels; personal heads = plain PHead
+    Y = np.asarray(rt["seed_Y"], np.float64); subj = np.asarray(rt["seed_subj"]).astype(str)
+    seed = _Shared({int(i): dict(F=T.normalize(np.asarray(F, np.float64)), Y=Y, subj=subj) for i, F in rt["seed_F"].items()})
```
The new lines are byte-identical to lines 514–515 of base R4's `final_lib.py` (3414c807…). Code: `build_seed_packages.py` `patch_lib()` L171-176 with `LIB_OLD` / `LIB_NEW` L57-62
(text asserted against both ZIPs). Effect: the loader reads the support tables of `final_route.pt` for the personal heads (`PHeadR`), as in the base R4 package.
