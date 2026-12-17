"""Twist angle of a bilayer from one image, two independent ways:
 (A) lattice: the {100} reflections of the two layers (|g| = 0.4694 1/A) - their angular separation is theta;
 (B) moire: the moire reflections |G| = 2|g| sin(theta/2) -> theta = 2 asin(|G| / (2|g|)).
Peaks are refined to sub-pixel accuracy by maximising the Fourier amplitude of the windowed image."""
import numpy as np
from scipy import ndimage
G100 = 2 / (np.sqrt(3) * 2.46)
def amp(s, k, x, y): return abs((s * np.exp(-2j * np.pi * (k[0] * x + k[1] * y))).sum())
def refine(s, k0, x, y, st=2e-3, bound=None):
    k = np.array(k0, float); k00 = k.copy()
    while st > 2e-6:
        best, ba = k, amp(s, k, x, y)
        for d in ((st, 0), (-st, 0), (0, st), (0, -st)):
            kk = k + np.array(d)
            if bound is not None and np.hypot(*(kk - k00)) > bound: continue
            a = amp(s, kk, x, y)
            if a > ba: best, ba = kk, a
        if best is k: st /= 2
        k = best
    return k
def candidates(img, pix, kmin, kmax, n, excl=0.004):
    H, W = img.shape; s = (img - img.mean()) * np.outer(np.hanning(H), np.hanning(W))
    F = np.abs(np.fft.fftshift(np.fft.fft2(s, (2 * H, 2 * W)))); kx = (np.arange(2 * W) - W) / (2 * W * pix); ky = (np.arange(2 * H) - H) / (2 * H * pix)
    KX, KY = np.meshgrid(kx, ky); K = np.hypot(KX, KY)
    G = np.where((K > kmin) & (K < kmax) & (np.abs(KX) > excl) & (np.abs(KY) > excl) & (KY >= 0), ndimage.gaussian_filter(F, 1), 0)
    out = []
    for _ in range(n):
        j = np.unravel_index(np.argmax(G), G.shape)
        if G[j] <= 0: break
        out.append((KX[j], KY[j])); r = max(3, int(0.006 * 2 * W * pix))
        G[max(0, j[0] - r):j[0] + r + 1, max(0, j[1] - r):j[1] + r + 1] = 0
    return s, out
def twist(img, pix):
    H, W = img.shape; y, x = np.mgrid[:H, :W] * pix
    s, c = candidates(img, pix, 0.42, 0.52, 6)
    ks = np.array([refine(s, k, x, y) for k in c]); ang = np.degrees(np.arctan2(ks[:, 1], ks[:, 0]))
    # split the six reflections into the two layers: each layer has three reflections 60 deg apart (upper half-plane)
    a60 = ang % 60; ref = a60[0]; dif = (a60 - ref + 30) % 60 - 30
    L1 = np.abs(dif) < np.abs(dif).max() / 2 if np.ptp(dif) > 0.05 else np.ones(len(dif), bool)
    if L1.all() or (~L1).all(): return dict(theta_lattice=0.0, theta_moire=float('nan'), note='only one lattice found')
    m1 = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(6 * a60[L1]))))) / 6; m2 = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(6 * a60[~L1]))))) / 6
    theta_lat = float(abs((m2 - m1 + 5) % 10 - 5)) if False else float(abs(((m2 - m1) + 30) % 60 - 30))
    lp = ndimage.gaussian_filter(img, 2.0 / pix); sm = (lp - lp.mean()) * np.outer(np.hanning(H), np.hanning(W))   # atomic lattice removed
    # moire reflections predicted at g(layer2) - g(layer1) for matching pairs, refined there
    km = []
    for k1, a1 in zip(ks[L1], ang[L1]):
        j = np.argmin([abs((a2 - a1 + 180) % 360 - 180) for a2 in ang[~L1]]); G0 = ks[~L1][j] - k1
        km.append(refine(sm, G0, x, y, st=2e-4, bound=0.25 * np.hypot(*G0)))
    Gm = np.median([np.hypot(*k) for k in km]); g = np.median(np.hypot(ks[:, 0], ks[:, 1]))
    return dict(theta_lattice=theta_lat, theta_moire=float(np.degrees(2 * np.arcsin(Gm / (2 * g)))), moire_period_A=float(2 / (np.sqrt(3) * Gm)), g_lattice=float(g))
