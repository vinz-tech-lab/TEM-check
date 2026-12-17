"""Scan-line jitter correction for a single STEM frame: the x-residual of each column, after the smooth distortion is
removed, is shared by columns recorded at nearly the same time (same rows). Estimate a row-by-row x-shift s(y) from the
other columns (leave-one-out, Gaussian kernel along y), subtract it, and see how the uncertainty of the slab strains
changes. A shift that is constant along a row cannot change exx (a slope along x), only the scatter."""
import json, numpy as np
from scipy.spatial import cKDTree
z = np.load('trackb_cols.npz'); P, R = z['B_P'].copy(), z['B_R'].copy()
keep = np.ones(len(P), bool); t = cKDTree(P); d, i = t.query(P, k=2); keep[(d[:, 1] < 8) & (np.arange(len(P)) > i[:, 1])] = False  # drop duplicate detections
P, R = P[keep], R[keep]
X = np.column_stack([np.ones(len(P)), P[:, 0], P[:, 1], P[:, 0] ** 2, P[:, 0] * P[:, 1], P[:, 1] ** 2, P[:, 0] ** 3, P[:, 0] ** 4])
Rs = R - X @ np.linalg.lstsq(X, R, rcond=None)[0]
def loo_line(y, v, s):
    W = np.exp(-0.5 * ((y[:, None] - y[None, :]) / s) ** 2); np.fill_diagonal(W, 0); return (W @ v) / W.sum(1)
print(f'columns {len(P)}; residual rms after smooth trends: x {Rs[:,0].std():.3f} px, y {Rs[:,1].std():.3f} px')
best = None
for s in (1, 2, 3, 4, 6, 8, 12):
    cx = loo_line(P[:, 1], Rs[:, 0], s); cy = loo_line(P[:, 1], Rs[:, 1], s)
    rx, ry = (Rs[:, 0] - cx).std(), (Rs[:, 1] - cy).std()
    print(f'  kernel {s:2d} rows: x residual {rx:.3f} px, y residual {ry:.3f} px')
    if best is None or rx < best[0]: best = (rx, s)
s = best[1]; corr_x = loo_line(P[:, 1], Rs[:, 0], s); print('best kernel', s, 'rows')
# slab strains with and without the line correction (bootstrap errors, as in trackb.py)
N = z['B_P']  # placeholder to keep shapes; lattice indices are refit below
G1G2 = np.linalg.lstsq(np.column_stack([np.ones(len(P)), P]), np.column_stack([P[:, 0], P[:, 1]]), rcond=None)
# lattice indices: from the global affine of trackb (u, v basis) recovered by least squares on integer grid
u = np.array([-15.68, -27.14]); v = np.array([19.27, -10.96]); B = np.column_stack([u, v]); p0 = P[np.argmin(np.hypot(*(P - P.mean(0)).T))]
Nidx = np.round(np.linalg.solve(B, (P - p0).T).T)
def slabs(Px, rng, nb=300):
    out = []
    M0 = None
    def aff(idx):
        Xa = np.column_stack([np.ones(len(idx)), Nidx[idx]]); cx, *_ = np.linalg.lstsq(Xa, Px[idx], rcond=None); cy, *_ = np.linalg.lstsq(Xa, P[idx, 1], rcond=None)
        return np.array([[cx[1], cx[2]], [cy[1], cy[2]]])
    M0 = aff(np.arange(len(P)))
    exx = lambda M: (M @ np.linalg.inv(M0) - np.eye(2))[0, 0]
    for x0 in range(0, 760, 100):
        idx = np.nonzero((P[:, 0] >= x0) & (P[:, 0] < x0 + 100))[0]
        if len(idx) < 30: continue
        e = exx(aff(idx)); b = np.std([exx(aff(rng.choice(idx, len(idx)))) for _ in range(nb)]); out.append((x0 + 50, 100 * e, 100 * b))
    return np.array(out)
a = slabs(P[:, 0], np.random.default_rng(0)); b = slabs(P[:, 0] - corr_x, np.random.default_rng(0))
print('slab  exx before (err)      exx after line correction (err)   [%]')
for r0, r1 in zip(a, b): print(f'{r0[0]:5.0f}  {r0[1]:+.2f} (±{r0[2]:.2f})        {r1[1]:+.2f} (±{r1[2]:.2f})')
print(f'mean slab error: before ±{a[:,2].mean():.3f} %, after ±{b[:,2].mean():.3f} %  (x{a[:,2].mean()/b[:,2].mean():.1f} better)')
json.dump(dict(kernel_rows=s, before=a.tolist(), after=b.tolist()), open('linejitter.json', 'w'), indent=1)
