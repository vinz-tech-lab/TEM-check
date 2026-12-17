"""STEM scan calibration (magCal, scanAspect, scanShear) from a HAADF image of SrTiO3 [001].
TEM-view model (js/sim.js scanDistort): image pixel (x, y) shows the specimen at (x + y·tanγ, a·y) times the true
pixel size, which is the nominal size times magCal. In [001] projection the bright Sr and Ti-O columns together
(and the weak O columns) all sit on a square grid of spacing a/2, so the column positions fix the affine map."""
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
A_STO = 3.905

def find_columns(img, sigma=1.0, mind=5):
    im = np.asarray(img, float); H, W = im.shape
    s = ndimage.gaussian_filter(im, sigma)
    mx = ndimage.maximum_filter(s, size=2 * mind + 1)
    ys, xs = np.nonzero((s == mx) & (s > np.percentile(s, 70)))
    yy, xx = np.mgrid[-3:4, -3:4].astype(float)
    pts = []
    for y, x in zip(ys, xs):
        if not (4 <= x < W - 4 and 4 <= y < H - 4): continue
        win = s[y - 3:y + 4, x - 3:x + 4]
        def g(p):  # 2D Gaussian + offset
            a, x0, y0, w, b = p
            return (a * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * w * w)) + b - win).ravel()
        r = least_squares(g, [win.max() - win.min(), 0, 0, 1.8, win.min()], bounds=([0, -2, -2, 0.5, -np.inf], [np.inf, 2, 2, 5, np.inf]))
        pts.append((x + r.x[1], y + r.x[2], r.x[0], r.x[3]))
    return np.array(pts)

def _basis_from_points(P, pix_nom, a):
    """Lattice vectors of the detected column set from the histogram of column-to-column vectors (a point
    Patterson): its strongest short peaks are lattice vectors. Returns (u, v, spacing_A): the grid is a/2 when
    the weak O columns are among the detected ones, a/sqrt(2) when only Sr and Ti-O are."""
    from scipy.spatial import cKDTree
    t = cKDTree(P); pairs = t.query_pairs(26.0, output_type="ndarray")
    D = P[pairs[:, 1]] - P[pairs[:, 0]]; D = np.vstack([D, -D])
    h, xe, ye = np.histogram2d(D[:, 0], D[:, 1], bins=104, range=[[-26, 26], [-26, 26]])
    h = ndimage.gaussian_filter(h, 1.0)
    mx = ndimage.maximum_filter(h, size=5)
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    R = np.hypot(*np.meshgrid((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, indexing='ij'))
    ii, jj = np.nonzero((h == mx) & (h > 0.3 * h[R > 5].max()))
    cand = [(np.hypot(xc[i], yc[j]), np.array([xc[i], yc[j]])) for i, j in zip(ii, jj) if np.hypot(xc[i], yc[j]) > 5]
    cand.sort(key=lambda c: c[0])
    d1 = cand[0][1]
    def ang(p, q): return np.degrees(np.arccos(np.clip(abs(p @ q) / (np.hypot(*p) * np.hypot(*q)), 0, 1)))
    d2 = next(c[1] for c in cand[1:] if ang(c[1], d1) > 60)
    # refine each by the mean of the raw difference vectors near it
    def ref(d):
        m = np.hypot(*(D - d).T) < 1.5
        return D[m].mean(0) if m.sum() else d
    d1, d2 = ref(d1), ref(d2)
    L = (np.hypot(*d1) + np.hypot(*d2)) / 2 * pix_nom          # Å at magCal = 1
    spacing = a / 2 if abs(L - a / 2) < abs(L - a / np.sqrt(2)) else a / np.sqrt(2)
    return d1, d2, spacing

def fit_stem(img, pix_nom=0.22321428571428573, a=A_STO):
    C = find_columns(img); P = C[:, :2]
    u, v, spacing = _basis_from_points(P, pix_nom, a)
    p0 = P[np.argmax(C[:, 2])]                             # brightest column as origin
    for it in range(4):  # assign grid indices, then least squares for p0, u, v
        B = np.column_stack([u, v]); F = np.linalg.solve(B, (P - p0).T).T; N = np.round(F)
        ok = np.hypot(*((F - N) @ B.T).T) < (1.5 if it < 2 else 0.8)
        X = np.column_stack([np.ones(ok.sum()), N[ok]])
        cx, *_ = np.linalg.lstsq(X, P[ok, 0], rcond=None); cy, *_ = np.linalg.lstsq(X, P[ok, 1], rcond=None)
        p0, u, v = np.array([cx[0], cy[0]]), np.array([cx[1], cy[1]]), np.array([cx[2], cy[2]])
    res = np.column_stack([X @ cx - P[ok, 0], X @ cy - P[ok, 1]]); n = ok.sum()
    s2 = np.sum(res ** 2) / max(2 * n - 6, 1); cov = np.linalg.inv(X.T @ X) * s2   # same for x and y rows
    def solve(u, v):
        def eq(p):
            t, asp = p
            Qu = np.array([u[0] + t * u[1], asp * u[1]]); Qv = np.array([v[0] + t * v[1], asp * v[1]])
            return [Qu @ Qv / (np.hypot(*Qu) * np.hypot(*Qv)), (np.hypot(*Qu) - np.hypot(*Qv)) / np.hypot(*Qu)]
        t, asp = least_squares(eq, [0.0, 1.0]).x
        Qu = np.array([u[0] + t * u[1], asp * u[1]]); Qv = np.array([v[0] + t * v[1], asp * v[1]])
        dx = spacing / ((np.hypot(*Qu) + np.hypot(*Qv)) / 2)
        return dx / pix_nom, asp, np.degrees(np.arctan(t))
    mag, asp, sh = solve(u, v)
    # uncertainty: propagate the covariance of u, v by Monte Carlo
    rng = np.random.default_rng(0); sd = np.sqrt(np.diag(cov))[1:]; S = []
    for _ in range(200):
        uu = u + rng.normal(0, sd[0], 2); vv = v + rng.normal(0, sd[1], 2); S.append(solve(uu, vv))
    S = np.std(S, 0)
    return {"magCal": float(mag), "scanAspect": float(asp), "scanShear": float(sh),
            "err_magCal": float(S[0]), "err_scanAspect": float(S[1]), "err_scanShear_deg": float(S[2]),
            "n_columns": int(n), "grid_spacing_A": float(spacing), "rms_px": float(np.sqrt(np.mean(res ** 2))), "u": u.tolist(), "v": v.tolist()}


def column_width(img):
    """median Gaussian sigma (pixels) of the brightest half of the columns: a measure of probe + source blur"""
    C = find_columns(img); b = C[:, 2] > np.median(C[:, 2])
    return float(np.median(C[b, 3]))

def simulate_stem(tem, profile, counts_mean=200.0, rng=None):
    tem.set_profile(profile)
    tem.set(mode="stem", specimen="sto", kV=200, fov_nm=5, convergence_mrad=22, detector="haadf", corrector=True)
    im = np.asarray(tem.acquire().arrays["image"], float)
    rng = rng or np.random.default_rng()
    return rng.poisson(np.clip(im, 0, None) / im.mean() * counts_mean).astype(float)

def fit_source_size(tem, data, profile, sizes=(0.4, 0.6, 0.8, 1.0, 1.2, 1.5), repeats=2, seed=0):
    """Simulate the HAADF image with the fitted scan calibration at several source sizes, measure the column
    width the same way as on the data, and interpolate the data's width on that calibration curve."""
    base = tem.profile(); rng = np.random.default_rng(seed); w_data = column_width(data); curve = []
    try:
        for s in sizes:
            ws = [column_width(simulate_stem(tem, {**profile, "sourceSize": s}, rng=rng)) for _ in range(repeats)]
            curve.append((s, float(np.mean(ws)), float(np.std(ws))))
            print(f"sourceSize {s:.2f} A -> column sigma {np.mean(ws):.4f} px")
    finally:
        tem.set_profile(base)
    S, Wd = np.array([c[0] for c in curve]), np.array([c[1] for c in curve])
    o = np.argsort(Wd)
    est = float(np.interp(w_data, Wd[o], S[o]))
    slope = np.gradient(Wd, S); noise = np.mean([c[2] for c in curve]) / max(np.mean(np.abs(slope)), 1e-6)
    print(f"data column sigma {w_data:.4f} px -> sourceSize {est:.3f} A (about +/- {noise:.3f} A from simulation noise)")
    return est
