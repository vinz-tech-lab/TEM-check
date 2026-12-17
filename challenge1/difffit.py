"""Projector calibration (camLCal, ellip, ellipAng) from a spotty Au diffraction pattern.
Model (TEM-view js/sim.js resampleDiff): pixel radius = k·camLCal/k_px_nominal, stretched by (1+e/2) along
ellipAng and squeezed by (1-e/2) across it; angles in image coordinates (x right, y down)."""
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
AU = 4.0782
HKL_N = [3, 4, 8, 11, 12, 16, 19, 20]          # h²+k²+l² of the fcc rings

def find_spots(pat, rmin=35, nmax=60, cmin=5.0):
    """Bragg spots: local maxima of the smoothed pattern that stand cmin times above the median at their radius
    (the amorphous-carbon speckle is only ~2x; gold reflections are 6-150x)."""
    raw = np.clip(np.asarray(pat, float), 0, None)
    H, W = raw.shape
    s = ndimage.gaussian_filter(raw, 1.5)
    y, x = np.indices(s.shape); r = np.hypot(x - (W - 1) / 2, y - (H - 1) / 2).astype(int)
    med = ndimage.median(s, labels=r + 1, index=np.arange(1, r.max() + 2))
    c = s / np.maximum(np.asarray(med)[r], 1e-6)
    mx = ndimage.maximum_filter(c, size=9)
    ys, xs = np.nonzero((c == mx) & (c > cmin) & (r > rmin))
    keep = sorted([(c[j, i], i, j) for j, i in zip(ys, xs) if 5 <= i < W - 5 and 5 <= j < H - 5], reverse=True)
    yy, xx = np.mgrid[-4:5, -4:5]
    spots = []
    for cc, i, j in keep[:nmax]:      # Gaussian-weighted centroid of the background-subtracted counts, iterated
        cx, cy = float(i), float(j)
        for _ in range(4):
            ix, iy = int(round(cx)), int(round(cy))
            if not (5 <= ix < W - 5 and 5 <= iy < H - 5): break
            b = np.asarray(med)[r[iy, ix]]
            w = np.clip(s[iy - 4:iy + 5, ix - 4:ix + 5] - b, 0, None) * np.exp(-((xx + ix - cx) ** 2 + (yy + iy - cy) ** 2) / 8)
            if w.sum() <= 0: break
            cx, cy = ix + (w * xx).sum() / w.sum(), iy + (w * yy).sum() / w.sum()
        spots.append((cx, cy, cc))
    return np.array(spots)

def _k_of(p, X, Y, kpx):
    cal, e, ang, cx, cy = p
    dx, dy = X - cx, Y - cy; rr = np.hypot(dx, dy); phi = np.arctan2(dy, dx)
    return rr * kpx / cal * np.sqrt((np.cos(phi - ang) / (1 + e / 2)) ** 2 + (np.sin(phi - ang) / (1 - e / 2)) ** 2), rr

def fit_diffraction(pat, kpx=0.00685323):
    H, W = np.asarray(pat).shape
    sp = find_spots(pat); X, Y = sp[:, 0], sp[:, 1]
    kring = np.sqrt(HKL_N) / AU
    c0, best = 1.0, -1
    for c in np.arange(0.88, 1.12, 0.0005):          # scale that puts most spots on a ring
        k, _ = _k_of([c, 0, 0, W / 2, H / 2], X, Y, kpx)
        n = np.sum(np.min(np.abs(k[:, None] - kring[None]), 1) / k < 0.025)
        if n > best: best, c0 = n, c
    k, _ = _k_of([c0, 0, 0, W / 2, H / 2], X, Y, kpx)
    j = np.argmin(np.abs(k[:, None] - kring[None]), 1); ok = np.abs(k - kring[j]) / k < 0.035
    X, Y, kt = X[ok], Y[ok], kring[j[ok]]
    def res(p):
        kk, rr = _k_of(p, X, Y, kpx); return (kk - kt) / kt * rr      # ≈ radial error in pixels
    sol = None
    for a0 in np.radians([-60, 0, 60]):
        s = least_squares(res, [c0, 0.01, a0, W / 2, H / 2], loss="soft_l1", f_scale=0.5)
        if sol is None or s.cost < sol.cost: sol = s
    cal, e, ang, cx, cy = sol.x
    if e < 0: e, ang = -e, ang + np.pi / 2
    r = sol.fun; cov = np.linalg.pinv(sol.jac.T @ sol.jac) * np.sum(r ** 2) / max(len(r) - 5, 1); err = np.sqrt(np.diag(cov))
    return {"camLCal": float(cal), "ellip": float(e), "ellipAng": float((np.degrees(ang) + 90) % 180 - 90),
            "err_camLCal": float(err[0]), "err_ellip": float(err[1]), "err_ellipAng_deg": float(np.degrees(err[2])),
            "center": (float(cx), float(cy)), "n_spots": int(len(r)), "rms_px": float(np.sqrt(np.mean(r ** 2)))}


def validate(tem, n=5, seed=0, counts_mean=200.0):
    """Self-test on the twin: random known camLCal/ellip/ellipAng, Poisson noise like the mystery data,
    then fit and compare. Restores the original profile afterwards."""
    base = tem.profile(); rng = np.random.default_rng(seed); rows = []
    try:
        for _ in range(n):
            t = dict(camLCal=round(rng.uniform(0.9, 1.1), 4), ellip=round(rng.uniform(0, 0.04), 4), ellipAng=round(rng.uniform(-90, 90), 1))
            tem.set_profile({**base, **t}); tem.set(mode="diff", specimen="au", kV=200)
            p = np.asarray(tem.acquire().arrays["pattern"], float)
            f = fit_diffraction(rng.poisson(p / p.mean() * counts_mean).astype(float))
            da = (f["ellipAng"] - t["ellipAng"] + 90) % 180 - 90
            rows.append((f["camLCal"] - t["camLCal"], f["ellip"] - t["ellip"], da))
            print(f"true camLCal {t['camLCal']:.4f} ellip {t['ellip']:.4f} ang {t['ellipAng']:6.1f}  |  "
                  f"fit {f['camLCal']:.4f} {f['ellip']:.4f} {f['ellipAng']:6.1f}  ({f['n_spots']} spots)")
    finally:
        tem.set_profile(base)
    e = np.abs(np.array(rows))
    print(f"max |error|: camLCal {e[:,0].max():.4f} (tol 0.005)   ellip {e[:,1].max():.4f} (tol 0.003)   ellipAng {e[:,2].max():.1f} deg (tol 5)")
