"""DeepENF (Tsingalis et al., Pattern Recognition Letters 2025): the authors' own network, trained by us on the development days.

The authors' code is not copied here. Point DEEPENF_SRC at a clone of their repository (the folder that holds Code/modules.py).
Input: real and imaginary parts of 64 baseband samples (16 s, +-0.2 Hz around 100 Hz). Training settings are ours.
"""
import contextlib
import importlib.util
import io
import os
import time

import numpy as np
import scipy.fft as sf
import torch

FB = 4


def network():
    path = os.path.join(os.environ["DEEPENF_SRC"], "Code", "modules.py")
    spec = importlib.util.spec_from_file_location("deepenf_modules", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    with contextlib.redirect_stdout(io.StringIO()):
        return m.ENFEstimationModule(signal_dim=128, n_filters=[16], inner_dim=500, n_layers_linear=5, n_layers_cnn=5, kernel_sizes=[3],
                                     freq_band_size=.1, window_size=1, n_harmonics=1)


def narrow(z):
    f = np.abs(sf.fftfreq(len(z), 1 / FB))
    return sf.ifft(sf.fft(z) * np.clip((.3 - f) / .1, 0, 1))


def features(F):
    F = F * np.hanning(66)[1:-1]
    F = F / np.sqrt((np.abs(F) ** 2).mean(1, keepdims=True) + 1e-30)
    return torch.tensor(np.concatenate([F.real, F.imag], 1).astype(np.float32))


def cut(z):
    return np.stack([z[s: s + 64] for s in range(0, len(z) - 63, FB)])


def train(items, path, epochs=250, seed=76, minutes=25):
    """items: list of (baseband of harmonic 2, true frequency deviation per second, day). The last four days are for early stopping."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(100)
    days = list(dict.fromkeys(d for _, _, d in items))
    held = set(days[-4:])
    X, Y = {0: [], 1: []}, {0: [], 1: []}
    for z, f, d in items:
        c = cut(narrow(z))
        n = min(len(c), len(f))
        X[d in held].append(c[:n]); Y[d in held].append(f[:n] + 50)
    X = {k: np.concatenate(v) for k, v in X.items()}
    Y = {k: torch.tensor(np.concatenate(v).astype(np.float32))[:, None] for k, v in Y.items()}
    start = time.time()
    net = network()
    opt = torch.optim.Adam(net.parameters(), lr=5e-4)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=8, factor=.5)
    loss = torch.nn.L1Loss()
    sig, xv, best = np.sqrt((np.abs(X[0]) ** 2).mean(1, keepdims=True)), features(X[1]), (9, None)
    for ep in range(epochs):
        net.train()
        o = rng.permutation(len(X[0]))
        snr = 10 ** (-rng.uniform(-2, 2, (len(o), 1)) / 20)
        N = (rng.normal(size=X[0].shape) + 1j * rng.normal(size=X[0].shape)) / np.sqrt(2)
        xt = features(X[0] * np.exp(2j * np.pi * rng.random((len(o), 1))) + N * sig * snr)
        for b in range(0, len(o) - 255, 256):
            q = o[b: b + 256]
            opt.zero_grad()
            loss(net(xt[q])[0] / 2, Y[0][q]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = loss(net(xv)[0] / 2, Y[1]).item()
        sch.step(v)
        if v < best[0]:
            best = (v, {a: b.clone() for a, b in net.state_dict().items()})
        if time.time() - start > 60 * minutes:
            break
    torch.save(best[1], path)
    return best[0]


class DeepENF:
    def __init__(self, path):
        torch.set_num_threads(1)
        self.net = network()
        self.net.load_state_dict(torch.load(path, weights_only=True))
        self.net.eval()

    def __call__(self, z2):
        with torch.no_grad():
            return self.net(features(cut(narrow(z2))))[0].numpy()[:, 0] / 2 - 50
