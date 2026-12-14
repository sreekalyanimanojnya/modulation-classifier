"""Automatic modulation classification using higher-order cumulants + Random Forest."""
import numpy as np

MODS = ["BPSK", "QPSK", "8PSK", "16QAM", "64QAM"]

def constellation(m):
    if m == "BPSK":
        c = np.array([-1, 1], complex)
    elif m in ("QPSK", "8PSK"):
        k = 4 if m == "QPSK" else 8
        c = np.exp(1j * (2 * np.pi * np.arange(k) / k + (np.pi / 4 if k == 4 else 0)))
    else:
        a = np.arange(-(int(np.sqrt(16 if m == "16QAM" else 64)) - 1), int(np.sqrt(16 if m == "16QAM" else 64)), 2)
        c = (a[:, None] + 1j * a[None, :]).ravel()
    return c / np.sqrt(np.mean(np.abs(c) ** 2))  # unit average power

def frame(m, snr_db, n=1024, rng=None):
    """n symbols of modulation m through an AWGN channel with a random carrier phase."""
    rng = rng or np.random.default_rng()
    c = constellation(m)
    x = c[rng.integers(len(c), size=n)] * np.exp(1j * rng.uniform(0, 2 * np.pi))
    s = np.sqrt(10 ** (-snr_db / 10) / 2)  # noise std per I/Q component (signal power = 1)
    return x + s * (rng.normal(size=n) + 1j * rng.normal(size=n))

def cumulants(x):
    """Normalised 2nd/4th-order moments and cumulants (zero-mean complex signal)."""
    x = x - x.mean()
    m20, c21 = np.mean(x ** 2), np.mean(np.abs(x) ** 2)
    m40, m41, m42 = np.mean(x ** 4), np.mean(x ** 3 * np.conj(x)), np.mean(np.abs(x) ** 4)
    c40 = m40 - 3 * m20 ** 2
    c41 = m41 - 3 * m20 * c21
    c42 = m42 - np.abs(m20) ** 2 - 2 * c21 ** 2
    return abs(m20) / c21, abs(c40) / c21 ** 2, abs(c41) / c21 ** 2, c42.real / c21 ** 2

def features(x):
    """Phase-invariant feature vector: |C20|, |C40|, |C41|, C42, kurtosis, amplitude spread."""
    a = np.abs(x)
    c = cumulants(x)
    return np.array([*c, np.mean(a ** 4) / np.mean(a ** 2) ** 2, a.std() / a.mean()])

def dataset(snrs, per, seed):
    rng = np.random.default_rng(seed)
    X, y, s = [], [], []
    for snr in snrs:
        for k, m in enumerate(MODS):
            for _ in range(per):
                X.append(features(frame(m, snr, rng=rng))); y.append(k); s.append(snr)
    return np.array(X), np.array(y), np.array(s)
