"""Reading sound files and moving mains harmonics to baseband."""
import numpy as np
import scipy.fft as sf
from scipy.io import wavfile

FB = 4  # baseband rate, Hz
HARMONICS = np.arange(1, 31)


def read_wav(path):
    rate, x = wavfile.read(path)
    x = x.astype(np.float32)
    return rate, x if x.ndim == 1 else x[:, 0]


def baseband(x, rate, centres, half=1.6):
    """Complex baseband (FB samples per second) around each centre frequency, by FFT band selection."""
    unit = rate // FB if rate % FB == 0 else rate
    n = int(len(x) // unit * unit)
    X = sf.rfft(x[:n] - np.mean(x[:n]))
    m = n * FB // rate
    fr = np.fft.fftfreq(m, 1 / FB)
    out = np.zeros((len(centres), m), np.complex64)
    for a, fc in enumerate(centres):
        c = int(round(fc * n / rate))
        ix = c + np.round(fr * n / rate).astype(int)
        ok = (ix >= 0) & (ix < len(X)) & (np.abs(fr) < half)
        Y = np.zeros(m, complex)
        Y[ok] = X[ix[ok]]
        out[a] = np.fft.ifft(Y) * m / n * np.exp(2j * np.pi * (c * rate / n - fc) * np.arange(m) / FB)
    return out
