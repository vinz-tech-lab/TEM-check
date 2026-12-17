"""Challenge 3 part B: specimen (au, si, sto) and cubic lattice parameter from a calibrated diffraction pattern."""
import itertools, math, numpy as np
from scipy import ndimage
from scipy.optimize import least_squares

def allowed_N(kind, nmax=40):
    out = set()
    for h, k, l in itertools.product(range(0, 7), repeat=3):
        N = h * h + k * k + l * l
        if N == 0 or N > nmax: continue
        par = {h % 2, k % 2, l % 2}
        if kind == "sto": out.add(N)
        elif kind == "au" and len(par) == 1: out.add(N)
        elif kind == "si" and len(par) == 1 and (h % 2 == 1 or (h + k + l) % 4 == 0): out.add(N)
    return np.array(sorted(out))

NOMINAL = {"au": 4.078, "si": 5.431, "sto": 3.905}
RINGS = {k: allowed_N(k) for k in NOMINAL}

def find_spots(pat, nmax=60, rmin=6, size=11, zmin=6.0):
    """Bragg spots ranked by their height above a local median background (absolute, not a ratio: the pattern's
    outer radius has almost no background and a ratio blows up there). Kept if the height also stands zmin
    robust standard deviations above the local background's own scatter."""
    raw = np.clip(np.asarray(pat, float), 0, None); H, W = raw.shape
    s = ndimage.gaussian_filter(raw, 1.0)
    bg = ndimage.median_filter(s, size=size)
    h = s - bg
    mad = ndimage.median_filter(np.abs(h), size=31) * 1.4826 + 1e-9 * s.max()
    mx = ndimage.maximum_filter(h, size=5)
    y, x = np.indices(s.shape); r = np.hypot(x - (W - 1) / 2, y - (H - 1) / 2)
    ys, xs = np.nonzero((h == mx) & (h > zmin * mad) & (r > rmin))
    keep = sorted([(h[j, i], i, j) for j, i in zip(ys, xs) if 3 <= i < W - 3 and 3 <= j < H - 3], reverse=True)[:nmax]
    yy, xx = np.mgrid[-2:3, -2:3]; out = []
    for hh, i, j in keep:
        w = np.clip(h[j - 2:j + 3, i - 2:i + 3], 0, None)
        if w.sum() <= 0: continue
        out.append((i + (w * xx).sum() / w.sum(), j + (w * yy).sum() / w.sum(), hh))
    return np.array(out)

def center_of(pat):
    """central beam: centroid of the brightest blob near the middle"""
    s = ndimage.gaussian_filter(np.asarray(pat, float), 1.0); H, W = s.shape
    j, i = np.unravel_index(np.argmax(s[H//2-8:H//2+8, W//2-8:W//2+8]), (16, 16)); j += H//2-8; i += W//2-8
    yy, xx = np.mgrid[-3:4, -3:4]; w = s[j-3:j+4, i-3:i+4]; w = w - w.min()
    return i + (w * xx).sum() / w.sum(), j + (w * yy).sum() / w.sum()

def fit_hypothesis(g, wts, kind, tol=0.02):
    """g: spot |k| (1/A). Fit a so that (g a)^2 matches allowed N; returns a, explained weight fraction, rms"""
    Ns = RINGS[kind]; best = None
    for a0 in np.linspace(NOMINAL[kind] * 0.95, NOMINAL[kind] * 1.05, 201):
        Nest = (g * a0) ** 2; j = np.argmin(np.abs(np.sqrt(Nest)[:, None] - np.sqrt(Ns)[None]), 1)
        rel = np.abs(g * a0 - np.sqrt(Ns[j])) / np.sqrt(Ns[j]); ok = rel < tol
        f = wts[ok].sum() / wts.sum()
        if best is None or f > best[0] + 1e-9: best = (f, a0)
    a0 = best[1]; j = np.argmin(np.abs((g * a0)[:, None] - np.sqrt(Ns)[None]), 1)
    ok = np.abs(g * a0 - np.sqrt(Ns[j])) / np.sqrt(Ns[j]) < tol
    if ok.sum() == 0: return dict(a=a0, frac=0.0, rms=1.0, n=0)
    a = float(np.sum(wts[ok] * g[ok] * np.sqrt(Ns[j[ok]])) / np.sum(wts[ok] * g[ok] ** 2))   # weighted LS of sqrt(N) = a g
    rel = (g[ok] * a - np.sqrt(Ns[j[ok]])) / np.sqrt(Ns[j[ok]])
    return dict(a=a, frac=float(wts[ok].sum() / wts.sum()), rms=float(np.sqrt(np.mean(rel ** 2))), n=int(ok.sum()), Nused=sorted(set(Ns[j[ok]].tolist())))


FIRST = {"au": [3, 4], "si": [3, 8], "sto": [2, 4]}     # the strong low-order rings that identify each specimen

def measure(pat, k_per_px, kmin=0.15, rel_min=0.08, tol=0.012):
    """Identify the specimen and fit a. Spots: strong (height >= rel_min of the strongest beyond kmin).
    For each specimen, a is fitted to all spots that index onto an allowed ring within tol (relative); the
    specimen chosen is the one whose indexed spots carry the most spot height, which with well separated
    first rings (Si 0.319, SrTiO3 0.362, Au 0.425 1/A) is unambiguous."""
    sp = find_spots(pat); cx, cy = center_of(pat)
    g = np.hypot(sp[:, 0] - cx, sp[:, 1] - cy) * k_per_px; h = sp[:, 2]
    keep = g > kmin; g, h = g[keep], h[keep]
    keep = h >= rel_min * h.max(); g, h = g[keep], h[keep]
    res = {}
    for kind, a0 in NOMINAL.items():
        Ns = RINGS[kind]; a = a0
        for _ in range(4):
            j = np.argmin(np.abs((g * a)[:, None] - np.sqrt(Ns)[None]), 1)
            rel = (g * a - np.sqrt(Ns[j])) / np.sqrt(Ns[j]); ok = np.abs(rel) < tol
            if ok.sum() < 2: break
            a = float(np.sum(h[ok] * g[ok] * np.sqrt(Ns[j[ok]])) / np.sum(h[ok] * g[ok] ** 2))
        j = np.argmin(np.abs((g * a)[:, None] - np.sqrt(Ns)[None]), 1)
        rel = (g * a - np.sqrt(Ns[j])) / np.sqrt(Ns[j]); ok = np.abs(rel) < tol
        res[kind] = dict(a=a, score=float(h[ok].sum() / h.sum()), n=int(ok.sum()),
                         rms=float(np.sqrt(np.mean(rel[ok] ** 2))) if ok.any() else 1.0,
                         rings=sorted(set(Ns[j[ok]].tolist())))
    kind = max(res, key=lambda k: (res[k]["score"], -res[k]["rms"]))
    return dict(specimen=kind, a_A=res[kind]["a"], detail=res, n_spots=int(len(g)))


import json as _json, os as _os
_CAL = None

def _cal():
    global _CAL
    if _CAL is None:
        f = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "partB_calibration.json")
        _CAL = _json.load(open(f)) if _os.path.exists(f) else {}
    return _CAL

def measure_calibrated(pat, k_per_px, camera_length_mm):
    """measure(), then remove the method's own systematic error for this specimen and camera length, calibrated on
    simulated room-temperature standards of known a (nearest calibrated camera length)."""
    r = measure(pat, k_per_px)
    keys = [k for k in _cal() if k.startswith(r["specimen"] + ":")]
    if keys:
        L = min(keys, key=lambda k: abs(float(k.split(":")[1]) - camera_length_mm))
        r["a_raw"] = r["a_A"]; r["a_A"] = r["a_A"] / (1 + _cal()[L]); r["calibration"] = L
    return r
