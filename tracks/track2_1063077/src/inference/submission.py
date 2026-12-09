"""Track 02 final submission: v4 ensemble (EA + Riemannian-aligned members) with causal, label-free per-session adaptation and known-participant routing (see README.md).
Inference only; all members were trained offline (backbone/final_train.py) on all public PROTEUS sessions."""
import sys
from pathlib import Path
from benchmark_utils.base_solver import CompetSolver


class Solver(CompetSolver):

    name = "FXv4-p1a-R5a2s+LF6+B1.5+SG4@0.75+WP2+RH2+WGKH1S+RLG+T1dbp+WP2W144"
    requirements = ["pip::braindecode"]

    def load_model(self, meta):
        d = Path(meta["submission_dir"])
        if str(d) not in sys.path: sys.path.insert(0, str(d))
        import final_lib, lcm_lf, lcm_sg, lcm_rh2, lcm_wgk, lcm_t1, lcm_gate
        return lcm_wgk.apply_pmo(lcm_lf.apply_winprior2(lcm_gate.apply(lcm_rh2.wrap(lcm_t1.prep(lcm_wgk.add_sgw43(lcm_sg.wrap(lcm_lf.wrap(final_lib.fast(final_lib.load5(d, meta), meta), d, meta), d, meta), d, meta), d, meta), d, meta), d, meta), d), d, meta)   # + LF6 (lcm_lf.py) + path-signature vote members (lcm_sg.py) + RawHead v2 vote member (lcm_rh2.py; band-power variant lcm_t1.py) + relabel gate on the full member table (lcm_gate.py) + WinPrior2 last (lcm_lf.py; W 144 in lcm_lf_config.json)
