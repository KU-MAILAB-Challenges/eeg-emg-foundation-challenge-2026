"""Exports the EEG pathway of the GSSC 0.0.9 signal network (Hanna and Floel 2023, AGPL-3.0) to plain tensors.

    python gssc_port.py        -> work/gssc_eeg.pt

The pathway is stored as a list of standard PyTorch layers plus their tensors, so that the zip can rebuild it without the gssc package
(submission.py has the same build function).  The script prints the largest difference between the outputs of the original and the rebuilt network."""
import collections
import os
import sys

import numpy as np
import torch
import torch.nn as nn

GSSC_DIR = os.environ.get("T3_GSSC") or os.environ["T3_ROOT"] + "/ext/gssc"   # unpacked gssc-0.0.9 wheel


def load_gssc():
    sys.path.insert(0, GSSC_DIR)
    import gssc.networks as GN
    sc = getattr(getattr(np, "_core", np.core), "multiarray").scalar
    torch.serialization.add_safe_globals([
        GN.ResSleep, GN.ResSignal, GN.ResBlock, GN.ResBottleneck, GN.ResMixer, GN.ResDecision, GN.SleepGRU,
        nn.Sequential, nn.Conv1d, nn.LeakyReLU, nn.Linear, nn.ModuleDict, nn.ModuleList, nn.GroupNorm, nn.AvgPool1d,
        nn.Identity, nn.LogSoftmax, nn.GRU, nn.Dropout, collections.OrderedDict, set,
        (sc, "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("int64")), type(np.dtype("float64"))])
    return torch.load(GSSC_DIR + "/gssc/nets/sig_net_v1.pt", map_location="cpu", weights_only=True).eval(), GN


def export(m, GN):
    """Module -> nested list that describes its layers (as in eval mode: Dropout becomes Identity)."""
    if isinstance(m, nn.Sequential):
        return ["seq", [[str(name), export(c, GN)] for name, c in m.named_children()]]
    if isinstance(m, GN.ResBlock):
        return ["res", export(m.net, GN), export(m.shortcut, GN)]
    if isinstance(m, GN.ResBottleneck):
        return ["bott", export(m.net, GN)]
    if isinstance(m, nn.Conv1d):
        return ["conv", int(m.in_channels), int(m.out_channels), int(m.kernel_size[0]), int(m.stride[0]), int(m.padding[0]), bool(m.bias is not None)]
    if isinstance(m, nn.GroupNorm):
        return ["gn", int(m.num_groups), int(m.num_channels), float(m.eps)]
    if isinstance(m, nn.LeakyReLU):
        return ["lrelu", float(m.negative_slope)]
    if isinstance(m, nn.AvgPool1d):
        return ["avg", int(m.kernel_size[0]), int(m.stride[0]), int(m.padding[0]), bool(m.ceil_mode), bool(m.count_include_pad)]
    if isinstance(m, (nn.Identity, nn.Dropout)):
        return ["id"]
    if isinstance(m, nn.LogSoftmax):
        return ["lsm", int(m.dim)]
    raise TypeError(type(m))


class _Res(nn.Module):
    def __init__(self, net, shortcut):
        super().__init__()
        self.net, self.shortcut = net, shortcut

    def forward(self, x):
        return self.shortcut(x) + self.net(x)


class _Bott(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)


def build(s):
    t = s[0]
    if t == "seq":
        q = nn.Sequential()
        for name, c in s[1]:
            q.add_module(name, build(c))
        return q
    if t == "res":
        return _Res(build(s[1]), build(s[2]))
    if t == "bott":
        return _Bott(build(s[1]))
    if t == "conv":
        return nn.Conv1d(s[1], s[2], s[3], stride=s[4], padding=s[5], bias=s[6])
    if t == "gn":
        return nn.GroupNorm(s[1], s[2], eps=s[3])
    if t == "lrelu":
        return nn.LeakyReLU(s[1])
    if t == "avg":
        return nn.AvgPool1d(s[1], stride=s[2], padding=s[3], ceil_mode=s[4], count_include_pad=s[5])
    if t == "id":
        return nn.Identity()
    if t == "lsm":
        return nn.LogSoftmax(dim=s[1])
    raise ValueError(t)


class GsscEEG(nn.Module):
    """Same computation as forward({'eeg': x}) of GSSC's ResSleep: sig_net.eeg -> (B, -1, 1) -> mix_net.eeg -> dec_net -> log probabilities (B, 5)."""

    def __init__(self, spec):
        super().__init__()
        self.sig, self.mix, self.dec = build(spec["sig"]), build(spec["mix"]), build(spec["dec"])

    def forward(self, x):
        r = self.sig(x)
        r = r.reshape(len(r), -1, 1)
        return self.dec(self.mix(r))[:, :, 0]


if __name__ == "__main__":
    net, GN = load_gssc()
    spec = {"sig": export(net.sig_net["eeg"].net, GN), "mix": export(net.mix_net["eeg"].net, GN), "dec": export(net.dec_net.net, GN)}
    g = GsscEEG(spec).eval()
    sd = {}
    for k, v in net.state_dict().items():
        for pre, new in (("sig_net.eeg.net.", "sig."), ("mix_net.eeg.net.", "mix."), ("dec_net.net.", "dec.")):
            if k.startswith(pre):
                sd[new + k[len(pre):]] = v
    missing = g.load_state_dict(sd, strict=True)
    torch.manual_seed(0)
    x = torch.randn(7, 1, 2560)
    with torch.no_grad():
        a = net({"eeg": x})[:, :, 0]
        b = g(x)
    print("tensors", len(sd), "· parameters", sum(p.numel() for p in g.parameters()), "· largest difference from the original network", float((a - b).abs().max()))
    torch.save({"spec": spec, "state": {k: v.clone() for k, v in g.state_dict().items()}}, os.environ["T3_ROOT"] + "/work/gssc_eeg.pt")
    print("saved work/gssc_eeg.pt")
