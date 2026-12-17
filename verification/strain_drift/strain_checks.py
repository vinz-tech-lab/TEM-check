"""Heterostrain and relaxation in the twin's specimens, measured on its own images:
 (a) graphene bilayer: lattice constant of each layer (heterostrain = difference) from the 5 deg region;
 (b) SrTiO3 Sigma5 boundary: column displacements from each grain's ideal lattice versus distance from the boundary;
 (c) He bubbles in Si: local lattice parameter around bubbles versus far away;
 (d) thermal expansion (heating holder, 900 K) for Si and Au: the uniform strain the twin does model."""
import sys, json, numpy as np
from scipy import ndimage
sys.path.insert(0, '/home/claude/repo/TEM-view-hackathon-2026/kit'); sys.path.insert(0, '/home/claude/work'); sys.path.insert(0, '/home/claude/tbg'); sys.path.insert(0, '/home/claude/c3')
import temview_kit as tk, stemfit, measure_twist as M, diffid
out = {}
# (a) graphene bilayer layers
im = np.load('/home/claude/tbg/builtin_stem.npy')[:, 60:]; pix = 80 / 224; H, W = im.shape; y, x = np.mgrid[:H, :W] * pix
s, c = M.candidates(im, pix, 0.42, 0.52, 6); ks = np.array([M.refine(s, k, x, y) for k in c]); ang = np.degrees(np.arctan2(ks[:, 1], ks[:, 0])) % 60
g = np.hypot(ks[:, 0], ks[:, 1]); L1 = np.abs(((ang - ang.min()) + 30) % 60 - 30) < 2.5
a1, a2 = 2 / (np.sqrt(3) * g[L1].mean()), 2 / (np.sqrt(3) * g[~L1].mean())
out['graphene_bilayer'] = dict(a_layer1=a1, a_layer2=a2, heterostrain_pct=100 * (a2 / a1 - 1), scatter_pct=100 * np.std(g) / g.mean())
print(f'(a) graphene bilayer: a(layer 1) {a1:.4f} A, a(layer 2) {a2:.4f} A -> heterostrain {100*(a2/a1-1):+.3f} % (scatter of single reflections {100*np.std(g)/g.mean():.3f} %)', flush=True)
# (b) SrTiO3 boundary
tem = tk.connect(); tem.set(mode='stem', specimen='sto', kV=200, fov_nm=6, convergence_mrad=22, detector='haadf', corrector=True)
im = np.asarray(tem.acquire().arrays['image'], float); pix = 60 / im.shape[0]; C = stemfit.find_columns(im, sigma=1.0, mind=4); P = C[:, :2]
xb = im.shape[1] / 2      # boundary at specimen x = 0 = image centre column
rows = []
for side, m in (('A (left)', P[:, 0] < xb - 2), ('B (right)', P[:, 0] > xb + 2)):
    Q = P[m]; u, v, _ = stemfit._basis_from_points(Q, pix, 3.905)
    p0 = Q[np.argmin(np.hypot(*(Q - Q.mean(0)).T))]
    for _ in range(3):
        B = np.column_stack([u, v]); F = np.linalg.solve(B, (Q - p0).T).T; N = np.round(F); ok = np.hypot(*((F - N) @ B.T).T) < 1.2
        X = np.column_stack([np.ones(ok.sum()), N[ok]]); cx, *_ = np.linalg.lstsq(X, Q[ok, 0], rcond=None); cy, *_ = np.linalg.lstsq(X, Q[ok, 1], rcond=None)
        p0, u, v = np.array([cx[0], cy[0]]), np.array([cx[1], cy[1]]), np.array([cx[2], cy[2]])
    R = np.hypot(Q[ok, 0] - X @ cx, Q[ok, 1] - X @ cy) * pix * 100; d = np.abs(Q[ok, 0] - xb) * pix
    for lo, hi in ((0, 4), (4, 8), (8, 15), (15, 30)):
        mm = (d >= lo) & (d < hi)
        if mm.sum() > 3: rows.append((side, lo, hi, int(mm.sum()), float(np.sqrt(np.mean(R[mm] ** 2)))))
out['sto_boundary'] = rows
print('(b) SrTiO3 Sigma5: rms column displacement from the ideal grain lattice (pm) by distance from the boundary:')
for r in rows: print(f'     grain {r[0]:9s} {r[1]:2d}-{r[2]:2d} A: n={r[3]:3d}  {r[4]:.1f} pm')
# (c) He bubbles in Si: local [110] lattice spacing in windows (Fourier refine) vs local mean intensity (a bubble = darker, thinner)
tem.set(mode='stem', specimen='hesi', kV=200, fov_nm=10, convergence_mrad=22, detector='haadf', corrector=True)
im = np.asarray(tem.acquire().arrays['image'], float); pix = 100 / im.shape[0]
g0 = np.array([pix / (5.431 / 2 ** .5 / 1), 0.0]) * 0  # placeholder
Fq = np.abs(np.fft.fftshift(np.fft.fft2(im - im.mean()))); n = im.shape[0]; yy, xx = np.indices(Fq.shape) - n // 2; kk = np.hypot(xx, yy) / (n * pix)
mask = (np.abs(kk - 1 / 3.135) < 0.03); j = np.unravel_index(np.argmax(np.where(mask, Fq, 0)), Fq.shape); gk = np.array([(j[1] - n // 2) / n, (j[0] - n // 2) / n])
yv, xv = np.mgrid[:48, :48]
def loc(sub, k):
    s = (sub - sub.mean()) * np.outer(np.hanning(48), np.hanning(48)); best = None
    for f in np.linspace(0.985, 1.015, 61):
        a = abs((s * np.exp(-2j * np.pi * (k[0] * f * xv + k[1] * f * yv))).sum())
        if best is None or a > best[0]: best = (a, f)
    return best[1]
vals = []
for y0 in range(0, n - 48, 16):
    for x0 in range(0, n - 48, 16):
        sub = im[y0:y0 + 48, x0:x0 + 48]; vals.append((sub.mean(), loc(sub, gk)))
vals = np.array(vals); q = np.quantile(vals[:, 0], [0.2, 0.8])
dark, bright = vals[vals[:, 0] < q[0], 1], vals[vals[:, 0] > q[1], 1]
out['hesi'] = dict(strain_near_bubbles_pct=float(100 * (1 / dark.mean() - 1 / bright.mean()) * bright.mean()), sd_pct=float(100 * vals[:, 1].std()))
print(f'(c) He bubbles in Si: {{111}} spacing in bubble-rich windows vs matrix: {100*(bright.mean()/dark.mean()-1):+.3f} % (window scatter {100*vals[:,1].std():.3f} %)', flush=True)
# (d) thermal expansion, heating holder
alpha = {'si': 2.6e-6, 'au': 1.42e-5}
for spec in ('si', 'au'):
    a = {}
    for T in (293, 900):
        tem.set(mode='diff', specimen=spec, kV=200, camera_length_mm=1000, holder='heat'); tem.set(temperature_K=T); tem.step(400)
        p = np.asarray(tem.acquire().arrays['pattern'], float); a[T] = diffid.measure(p, 2 * 22 / (1000 * 0.0250793) / 256)['a_A']
    exp_ = alpha[spec] * 607 * 100; meas = 100 * (a[900] / a[293] - 1)
    out[f'thermal_{spec}'] = dict(measured_pct=meas, expected_pct=exp_)
    print(f'(d) {spec}: lattice 293 K {a[293]:.4f} A -> 900 K {a[900]:.4f} A = {meas:+.3f} % (alpha*dT = {exp_:+.3f} %)', flush=True)
json.dump(out, open('strain_checks.json', 'w'), indent=1, default=float)
