"""Stage 0 (pretraining on public PSG) for the four encoders other than EEGNeX; a thin wrapper around train.py.

    python arch_pretrain.py --arch sparcnet --fold -1 --name archsparcnetp --psg pre --aug 1 --guard 1 --view 12 --front 1 --rstart 0.5 --epochs 10 --gpu 0

It re-creates how these four runs were started originally: the default network (EEGNeX and output layer) is created first and its encoder is
then replaced by the requested one, so that the initial weights are drawn from the random generator in the same order.  The original runs built the encoders with the braindecode
1.8.1 classes; the re-implementations in submission.py used here start from bit-identical weights.
Everything else is train.py.  Later stages start from these checkpoints with `train.py --arch <name> --init ...`."""
import argparse
import sys

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--arch", required=True)
A, rest = ap.parse_known_args()
import submission  # noqa: E402
import train  # noqa: E402


class ArchNet(submission.Net):
    def __init__(self, *a, **k):
        k.pop("arch", None)
        super().__init__(*a, **k)                                   # default network first (see above)
        self.body = submission.ARCHS[A.arch](submission.EMB, 640 * self.cfg["view"])
        self.cfg["arch"] = A.arch
        print(f"  encoder {A.arch} · {sum(p.numel() for p in self.body.parameters()) / 1e6:.3f} M parameters", flush=True)


train.Net = ArchNet
sys.argv = ["train.py", *rest]
train.main()
