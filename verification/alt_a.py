"""Independent estimators for Track A diffraction and STEM (different from difffit/stemfit):
 - diffraction: azimuthal ring tracing (ring radius per 10-degree sector from the summed radial profile), fitted
   with the same ellipse model as TEM-view's resampleDiff, plus a first harmonic for the centre offset;
 - STEM: Fourier lattice (sub-pixel refinement of the (100) and (010) reflections), no column finding."""
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
AU = 4.0782; KPX = 0.00685323; A = 3.905; PIXS = 0.22321428571428573

def diff_alt(pat, rings=(3, 4, 8, 11)):
    p = np.clip(np.asarray(pat, float), 0, None); H, W = p.shape
    s = ndimage.gaussian_filter(p, 2)
    cy, cx = np.unravel_index(np.argmax(s[H//2-20:H//2+20, W//2-20:W//2+20]), (40, 40)); cx += W//2-20; cy += H//2-20
    y, x = np.indices(p.shape); dx, dy = x - cx, y - cy; r = np.hypot(dx, dy); phi = np.arctan2(dy, dx)
    nsec = 36; secs = ((phi + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
    pts = []
    for hkl in rings:
        r0 = np.sqrt(hkl) / AU / KPX
        for sct in range(nsec):
            m = (secs == sct) & (np.abs(r - r0) < 0.09 * r0)
            if m.sum() < 20: continue
            rb = np.round(r[m] * 2) / 2; v = p[m]
            u, inv = np.unique(rb, return_inverse=True); prof = np.bincount(inv, v) / np.bincount(inv)
            prof = ndimage.uniform_filter1d(prof, 3); bg = np.linspace(prof[:3].mean(), prof[-3:].mean(), len(prof))
            q = prof - bg; j = np.argmax(q)
            if q[j] <= 3 * np.std(q[:5].tolist() + q[-5:].tolist()) or j in (0, len(q) - 1): continue
            sub = 0.5 * (q[j - 1] - q[j + 1]) / (q[j - 1] - 2 * q[j] + q[j + 1]) * (u[1] - u[0])
            ph = (sct + 0.5) / nsec * 2 * np.pi - np.pi
            pts.append((hkl, ph, u[j] + sub, q[j]))
    P = np.array(pts); kt = np.sqrt(P[:, 0]) / AU
    def model(q):
        cal, e, ang, ox, oy = q
        rad = kt * cal / KPX / np.sqrt((np.cos(P[:, 1] - ang) / (1 + e / 2)) ** 2 + (np.sin(P[:, 1] - ang) / (1 - e / 2)) ** 2)
        return rad + ox * np.cos(P[:, 1]) + oy * np.sin(P[:, 1])
    best = None
    for a0 in np.radians([-60, 0, 60]):
        sol = least_squares(lambda q: model(q) - P[:, 2], [1.0, 0.01, a0, 0, 0], loss='soft_l1', f_scale=0.5)
        if best is None or sol.cost < best.cost: best = sol
    cal, e, ang = best.x[:3]
    if e < 0: e, ang = -e, ang + np.pi / 2
    return dict(camLCal=float(cal), ellip=float(e), ellipAng=float((np.degrees(ang) + 90) % 180 - 90), n=len(P))

def _refine(img, k0):
    h, w = img.shape; y, x = np.mgrid[:h, :w]; s = (img - img.mean()) * np.outer(np.hanning(h), np.hanning(w))
    amp = lambda k: abs((s * np.exp(-2j * np.pi * (k[0] * x + k[1] * y))).sum())
    k = np.array(k0, float); st = 2e-3
    while st > 1e-7:
        best, ba = k, amp(k)
        for d in ((st, 0), (-st, 0), (0, st), (0, -st)):
            a = amp(k + np.array(d))
            if a > ba: best, ba = k + np.array(d), a
        if best is k: st /= 2
        k = best
    return k

def stem_alt(img):
    im = np.asarray(img, float); n = im.shape[0]
    F = np.abs(np.fft.fftshift(np.fft.fft2((im - im.mean()) * np.outer(np.hanning(n), np.hanning(n)))))
    c = n // 2; kn = PIXS / A  # nominal |g100| in 1/px
    yy, xx = np.indices(F.shape) - c; R = np.hypot(xx, yy) / n
    ring = (np.abs(R - kn) < 0.12 * kn) & (yy >= 0)
    G = np.where(ring, F, 0); j = np.unravel_index(np.argmax(G), G.shape); g1 = np.array([j[1] - c, j[0] - c]) / n
    rot = np.array([-g1[1], g1[0]]); g2 = rot
    g1 = _refine(im, g1); g2 = _refine(im, g2)
    B = np.linalg.inv(np.array([g1, g2]))  # columns = real-space basis (px)
    u, v = B[:, 0], B[:, 1]
    def eq(p):
        t, asp = p; Qu = np.array([u[0] + t * u[1], asp * u[1]]); Qv = np.array([v[0] + t * v[1], asp * v[1]])
        return [Qu @ Qv / (np.hypot(*Qu) * np.hypot(*Qv)), (np.hypot(*Qu) - np.hypot(*Qv)) / np.hypot(*Qu)]
    t, asp = least_squares(eq, [0.0, 1.0]).x
    Qu = np.array([u[0] + t * u[1], asp * u[1]]); Qv = np.array([v[0] + t * v[1], asp * v[1]])
    return dict(magCal=float(A / ((np.hypot(*Qu) + np.hypot(*Qv)) / 2) / PIXS), scanAspect=float(asp), scanShear=float(np.degrees(np.arctan(t))))
