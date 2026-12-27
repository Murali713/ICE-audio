"""Reading sound files and moving mains harmonics to baseband."""
import numpy as np
import scipy.fft as sf
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d

FB = 4  # baseband rate, Hz
HARMONICS = np.arange(1, 31)
BANDS = ((200, 1000), (1000, 2000), (2000, 3000), (3000, 6000), (6000, 12000), (12000, 18000), (18000, 23900))   # Hz, for beats
BEATS = (2, 4, 6, 8, 10)                                                                                          # multiples of 50 Hz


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


def beats(x, rate, bands=BANDS, multiples=BEATS, half=1.6):
    """How the loudness of broadband sound follows the mains: complex baseband of each band's envelope around 50 h Hz.
    Fans, motors, lamps and power supplies get louder and quieter in step with the mains even where no tone can be seen.
    The envelope is divided by its own half-second average and clipped at four times that level, so that single loud sounds
    cannot dominate. Bands that the recording does not reach are left out. Returns the array and the multiple h of every row."""
    sec = len(x) // rate
    X = sf.rfft(np.asarray(x[: sec * rate], np.float32))
    fr, rows, h = np.fft.fftfreq(sec * FB, 1 / FB), [], []
    for lo, hi in bands:
        hi = min(hi, int(0.498 * rate))
        if hi - lo < 500:
            continue
        w = max(int(hi - lo), 2000)                                  # rate of the envelope, Hz
        Y = np.zeros(w * sec, np.complex64)
        q = X[lo * sec: hi * sec]
        Y[: len(q)] = q
        a = np.abs(sf.ifft(Y))
        a = np.minimum(a / (uniform_filter1d(a, w // 2) + 1e-9), 4.0)
        E = sf.rfft(a - a.mean())
        for m in multiples:
            ix = 50 * m * sec + np.round(fr * sec).astype(int)
            ok = (np.abs(fr) < half) & (ix < len(E))
            Z = np.zeros(sec * FB, complex)
            Z[ok] = E[ix[ok]]
            rows.append(np.fft.ifft(Z) * FB / w)
            h.append(m)
    return np.array(rows, np.complex64).reshape(-1, sec * FB), np.array(h, int)
