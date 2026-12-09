# Packaging

The packers import the training modules by plain module name, so they are kept next to them in `../train/backbone/`:

| Script | Role |
|---|---|
| `final_pack.py`, `final_pack4.py` (+ README templates `final_README.md`, `final_README4.md`) | EA ensemble and two-alignment (v4) package: members, numpy logistic-regression exports, `final_lib.py` cut from the sources |
| `final_pack5.py` | identification, routing/support tables, experts (stages `pack`, `tables`, `zip`) |
| `final_pack6.py`, `final_pack7.py` | member groups SP / E1 and A1 / C1 (stage `train`), package R3 / R4 |
| `final_pack8.py`, `final_pack9.py` | derived builds R4n, R5m / R5a / R5a2 (member group M, buffer mode, speed) |
| `final_fast.py`, `final_fast_block.py` | speed patch with self-test |
| `final_experts.py` | personal experts |
| `xg4_pack.py` | personal classifiers (`final_pm.pt`, `pm_mix.py`) |
| `final_fastcheck.py`, `final_verify9.py`, `xg4_order.py` | verification |

`chains/` holds the shell chains of the original builds, unchanged (absolute paths of the build server).
